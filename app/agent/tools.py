"""Tools for the ACOT reasoning agent: each one wraps an existing data function and returns facts, never prose.

The agent (LLM) chooses which tool to call and with what arguments; code runs it and hands back compact JSON-able
facts. Every number the final answer may use comes from one of these results (or from the calculation tool).

Rules kept in code here, whatever the LLM asks for:
  * agents: only 5-star (top band) agents with a BRN; never the agency name; never the word "broker" in output keys
  * records: the DLD query engine's whitelisted spec only (no free SQL), 12-month default window
  * names: a name with no exact match is mapped to its stored label by pgvector, checked by spelling
  * public search: allowed only after a database tool came back empty or partial (enforced by the agent loop,
    which passes `ctx["database_gap"]`)
"""

from __future__ import annotations

import asyncio
import logging
import datetime as _dt
import decimal
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

log = logging.getLogger("acot.agent")

ROW_CAP = 25  # rows any tool hands back to the LLM


def _plain(value):
    """Database values as JSON-able values (Decimal -> float, dates -> ISO text)."""
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.date().isoformat() if isinstance(value, _dt.datetime) else value.isoformat()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _today() -> _dt.date:
    from app.answers.turn_resolve import market_today

    return market_today()


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, dict], Awaitable[dict]]

    def spec(self) -> dict:
        """The tool as an OpenAI-style function definition."""
        return {"type": "function", "name": self.name, "description": self.description, "parameters": self.parameters}


# --- records_query: the DLD query engine, spec filled in by the agent ------------------------------------------

def _records_parameters() -> dict:
    from app.retrieval.dld_query import spec_schema

    schema = spec_schema()
    return schema.get("schema", schema) if isinstance(schema, dict) else schema


_STATUS_VALUES = {"ready": "Existing", "existing": "Existing", "completed": "Existing", "secondary": "Existing",
                  "resale": "Existing", "off-plan": "Off-Plan", "offplan": "Off-Plan", "off plan": "Off-Plan",
                  "primary": "Off-Plan", "new launch": "Off-Plan"}


def _stored_status(item: dict) -> dict:
    """DLD stores sale status as 'Existing' / 'Off-Plan'; the agent may say ready, completed, off plan..."""
    if not isinstance(item, dict) or item.get("field") != "status":
        return item
    values = [v.strip() for v in str(item.get("value") or "").split(",")]
    mapped = [_STATUS_VALUES.get(v.lower(), v) for v in values if v]
    return {**item, "value": ",".join(mapped)}


_OFFPLAN_STATUS = {"off-plan", "offplan", "off plan", "primary", "new launch"}
_READY_STATUS = {"ready", "existing", "completed", "secondary", "resale"}


def _fit_recorded_fields(spec: dict) -> str | None:
    """Drop fields the chosen table does not record. Rents have no ready/off-plan status.

    Returns a note for the agent, or 'offplan_rents' when the query asked only for off-plan rents.
    """
    from app.retrieval.dld_query import TABLES

    table = spec.get("table")
    fields = (TABLES.get(table) or {}).get("fields") or {}
    if not fields:
        return None
    notes = []
    kept = []
    offplan_only = False
    for item in spec.get("filters") or []:
        if not isinstance(item, dict):
            continue
        field = item.get("field")
        if field in fields:
            kept.append(item)
            continue
        if table == "rents" and field == "status":
            values = {v.strip().lower() for v in str(item.get("value") or "").split(",") if v.strip()}
            if values & _OFFPLAN_STATUS and not (values & _READY_STATUS):
                offplan_only = True
            notes.append("Rent contracts have no ready/off-plan status. Registered rents are for completed homes.")
            continue
        notes.append(f"{field} is not recorded for {table}; that filter was left out.")
    spec["filters"] = kept
    groups = []
    for group in spec.get("group_by") or []:
        if group in fields or group in {"month", "quarter", "year", "place"}:
            groups.append(group)
        elif table == "rents" and group == "status":
            notes.append("Rent contracts have no ready/off-plan status, so they were not grouped by status.")
        else:
            notes.append(f"{group} is not recorded for {table}; that grouping was left out.")
    spec["group_by"] = groups
    metrics = []
    for metric in spec.get("metrics") or []:
        field = metric.get("field") if isinstance(metric, dict) else None
        if field in {None, "none"} or field in fields:
            metrics.append(metric)
        else:
            notes.append(f"{field} is not recorded for {table}; that figure was left out.")
    if spec.get("metrics") is not None:
        spec["metrics"] = metrics or [{"fn": "count", "field": "none"}]
    if offplan_only:
        return "offplan_rents"
    return " ".join(dict.fromkeys(notes)) or None


def _flag_outliers(rows: list[dict]) -> None:
    """In a list of sales, a price per sq ft far from the list's median is flagged (one unusual deal)."""
    keys = [k for k in (rows[0] if rows else {}) if "sqft" in k and ("price" in k or "aed" in k)]
    if not keys or len(rows) < 5:
        return
    key = keys[0]
    values = sorted(v for v in (r.get(key) for r in rows) if isinstance(v, (int, float)) and v > 0)
    if len(values) < 5:
        return
    median = values[len(values) // 2]
    for row in rows:
        v = row.get(key)
        if isinstance(v, (int, float)) and v > 0 and (v > median * 1.25 or v < median * 0.75):
            row["flag"] = f"price per sq ft {round(v)} vs list median {round(median)}: unusual deal"


def _market_summary(engine, fetch, spec: dict, today) -> dict:
    """For a list of sales or rents: the whole period summarised by bedrooms, with the change against the 12 months
    before (computed here, so the answer gets structure, not only raw rows)."""
    import datetime as _dt

    rents = spec.get("table") == "rents"
    value, per_sqft = ("annual_rent", "rent_per_sqft") if rents else ("price", "price_per_sqft")
    metrics = [{"fn": "count", "field": "none"}, {"fn": "median", "field": value}, {"fn": "p10", "field": value},
               {"fn": "p90", "field": value}, {"fn": "median", "field": per_sqft}]
    base = {k: v for k, v in spec.items() if k not in {"order_by", "limit", "group_by", "metrics", "mode", "direction"}}

    def run(group, date_from, date_to):
        part = {**base, "mode": "aggregate", "group_by": group, "metrics": metrics,
                "date_from": date_from, "date_to": date_to}
        sql, params = engine.compile_spec(part, today)
        out = []
        for row in fetch(sql, params):
            out.append({"bedrooms": row.get("bedrooms", "all"), "records": int(row["metric_1_count_none"] or 0),
                        f"median_{value}": row["metric_2_median_" + value],
                        f"typical_low_{value}": row["metric_3_p10_" + value],
                        f"typical_high_{value}": row["metric_4_p90_" + value],
                        f"median_{per_sqft}": row["metric_5_median_" + per_sqft]})
        return out

    date_from, date_to = spec.get("date_from"), spec.get("date_to") or today.isoformat()
    if not date_from:
        return {}
    start, end = _dt.date.fromisoformat(date_from[:10]), _dt.date.fromisoformat(date_to[:10])
    before_from, before_to = (start - (end - start)).isoformat(), (start - _dt.timedelta(days=1)).isoformat()
    from concurrent.futures import ThreadPoolExecutor

    # The four summary queries are independent: two at a time, and only two summaries at once across the
    # server, so parallel tools never use up the database connection pool (10 connections).
    with _SUMMARY_SLOTS, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, group, a, b) for group, a, b in (
            ([], date_from, date_to), (["bedrooms"], date_from, date_to),
            ([], before_from, before_to), (["bedrooms"], before_from, before_to))]
        now_all, now_beds, before_all, before_beds = [job.result() for job in jobs]
    earlier = {r["bedrooms"]: r for r in before_beds}
    if before_all:
        earlier["all"] = before_all[0]
    key = f"median_{value}"
    for row in now_all + now_beds:
        old = earlier.get(row["bedrooms"])
        if row["records"] < 5:
            row["few_records"] = True  # the median is real; it is only based on few records
        if old and old.get(key) and row.get(key) and old["records"] >= 5 and row["records"] >= 5:
            row[f"previous_period_{key}"] = old[key]
            row["change_vs_previous_period_pct"] = round((row[key] - old[key]) / old[key] * 100, 1)
    return {"period": f"{date_from} to {date_to}", "compared_with": f"{before_from} to {before_to}",
            "overall": [_plain(r) for r in now_all], "by_bedrooms": [_plain(r) for r in now_beds],
            "note": "typical_low / typical_high: the middle 80% of records (10th to 90th percentile), so one-off "
                    "extremes are left out; call it the typical range. Medians, ranges and per-sq-ft medians over every record in the period (not only the rows "
                    "listed). Show every median; few_records marks a median from under 5 records (say 'based on N "
                    "records'). change_vs_previous_period_pct is given only where both periods have 5+ records."}


_SUMMARY_SLOTS = __import__("threading").BoundedSemaphore(2)
_REPORT_SLOT: dict = {}


def _report_slot() -> asyncio.Semaphore:
    """One report-mode query at a time per event loop."""
    loop = asyncio.get_running_loop()
    if loop not in _REPORT_SLOT:
        _REPORT_SLOT.clear()
        _REPORT_SLOT[loop] = asyncio.Semaphore(1)
    return _REPORT_SLOT[loop]


def _summary_task(engine, fetch, spec: dict, today, ctx: dict):
    """The market summary, started at once (alongside the main query) and shared by repeat queries of this turn."""
    import json as _json

    mode = spec.get("mode")
    if mode not in {"rows", "aggregate", "report"} or not (spec.get("places") or spec.get("filters")) \
            or set(spec.get("group_by") or []) & {"month", "quarter", "year"}:
        return None
    # Keyed on everything the summary depends on (the same fields _market_summary keeps), so a different
    # period, bedroom filter or place never reuses another query's summary.
    key = _json.dumps({k: v for k, v in spec.items()
                       if k not in {"order_by", "limit", "group_by", "metrics", "mode", "direction"}},
                      sort_keys=True, default=str)
    tasks = ctx.setdefault("summary_tasks", {})
    if key not in tasks:
        tasks[key] = asyncio.ensure_future(asyncio.to_thread(_market_summary, engine, fetch, spec, today))
    return tasks[key]


async def _summary_result(task) -> dict | None:
    if task is None:
        return None
    try:
        return await asyncio.shield(task)
    except Exception as exc:  # the rows still answer
        log.info("market summary skipped: %s", exc)
        return None


# A bedroom count describes a home. DLD records offices, shops and warehouses with 0 bedrooms, so a "studio" without
# a property type counted them too (Business Bay studio rent: 1,176 offices and 227 shops among 6,154 contracts).
HOME_TYPES = "Apartment,Villa,Hotel Apartment,Stacked Townhouse"


def _homes_only(spec: dict) -> bool:
    """A query about bedrooms with no property type counts homes only. True when the filter was added."""
    filters = spec.setdefault("filters", [])
    fields = {f.get("field") for f in filters if isinstance(f, dict)}
    if "property_type" in fields or not ("bedrooms" in fields or "bedrooms" in (spec.get("group_by") or [])):
        return False
    filters.append({"field": "property_type", "op": "in", "value": HOME_TYPES})
    return True


_ASK_ABOUT_NAME = ("This name is not in our records. The closest stored name may be a different place: ask the user "
                   "whether they mean it, and give no figures for either name until they confirm.")


async def _check_name(name: str) -> tuple[str | None, str | None]:
    """(stored name to use, None) for an exact or near-certain match; (None, closest name) when the closest stored
    name is too different to use without asking; (None, None) when nothing is close."""
    from app.retrieval.name_resolver import _display, is_sure, resolve

    found = await asyncio.to_thread(resolve, name)
    if not found:
        return None, None
    if is_sure(found):
        return found["name"], None
    return None, _display(found["name"])


async def _records_query(args: dict, ctx: dict) -> dict:
    from app.retrieval import dld_query as engine
    from app.database.postgres import fetch

    spec, today = dict(args), _today()
    spec["filters"] = [_stored_status(f) for f in spec.get("filters") or []]
    if spec.get("answerable") is False:
        return {"ok": False, "reason": "not a DLD records question"}
    spec["answerable"] = True
    places, matched, unsure = [], [], []
    for raw in spec.get("places") or []:
        stored, closest = await _check_name(str(raw))
        if closest:
            unsure.append({"asked": raw, "closest_in_records": closest})
        places.append(stored or raw)
        if stored and stored != raw:
            matched.append({"asked": raw, "stored": stored})
    if unsure:
        return {"ok": True, "empty": True, "did_you_mean": unsure, "note": _ASK_ABOUT_NAME}
    if spec.get("places"):
        spec["places"] = places
    homes_only = _homes_only(spec)
    dropped = _fit_recorded_fields(spec)
    if dropped == "offplan_rents":
        return {"ok": True, "empty": True, "rows": [], "row_count": 0,
                "note": "Off-plan homes have no registered rent contracts yet. Use sales grouped by status "
                        "for ready vs off-plan, and rents only for completed homes."}
    if not spec.get("date_from") and not spec.get("period"):
        spec["date_from"] = (today.replace(year=today.year - 1) if not (today.month == 2 and today.day == 29)
                             else today.replace(year=today.year - 1, day=28)).isoformat()
        spec["date_to"] = spec.get("date_to") or today.isoformat()
    mode, total = spec.get("mode"), None
    summary = _summary_task(engine, fetch, spec, today, ctx)
    if mode == "report":
        # A report runs six queries at once; one report at a time keeps the connection pool (10) free.
        async with _report_slot():
            sections = await asyncio.to_thread(engine._report_sections, spec, today)
        rows = {name: [_plain(r) for r in part[:ROW_CAP]] for name, part in sections.items()}
        result = {"ok": True, "scope": engine.describe(spec, today), "spec": spec, "sections": rows}
        if (found := await _summary_result(summary)):
            result["market_summary"] = found
            result["note"] = ("Where a section says 'not published', use market_summary's median and say it is based "
                              "on N records.")
        if dropped:
            result["note"] = ((result.get("note") + " ") if result.get("note") else "") + dropped
        return result
    try:
        if mode == "yield":
            rows, _ = await asyncio.to_thread(engine._yield_rows, spec, today)
            if not rows and spec.get("places"):
                rows, _ = await asyncio.to_thread(engine._yield_rows, spec, today, 3)
            if summary is not None:
                summary.cancel()
                summary = None
        else:
            # Compiling matches place names against the database: never on the event loop, which would stall
            # every other request and every time limit.
            sql, params = await asyncio.to_thread(engine.compile_spec, spec, today)
            counting = None
            if mode == "rows":  # the total count runs alongside the rows
                count_sql, count_params = await asyncio.to_thread(engine.compile_spec, {
                    **spec, "mode": "aggregate", "group_by": [], "metrics": [{"fn": "count", "field": "none"}]}, today)
                counting = asyncio.ensure_future(asyncio.to_thread(fetch, count_sql, count_params))
            rows = await asyncio.to_thread(fetch, sql, params)
            if mode == "aggregate":
                rows, _ = await asyncio.to_thread(engine._with_other_table, spec, today, rows, sql)
            if counting is not None:
                total = int((await counting)[0]["metric_1_count_none"])
    except Exception:
        if summary is not None:
            summary.cancel()
            try:
                await summary
            except (Exception, asyncio.CancelledError):
                pass
        raise
    plain_rows = [_plain(r) for r in (rows or [])[:ROW_CAP]]
    if matched:
        ctx.setdefault("name_matches", []).extend(matched)
    _flag_outliers(plain_rows)
    _note_names(ctx, plain_rows)
    result = {"ok": True, "scope": engine.describe(spec, today), "spec": spec,
              "rows": plain_rows, "row_count": len(rows or [])}
    if total is not None:
        result["total_matching"] = total
    if matched:
        result["name_matched"] = matched
    if homes_only:
        result["homes_only"] = "Homes only (apartments, villas, hotel apartments, townhouses); offices and shops left out."
    if dropped:
        result["note"] = ((result.get("note") + " ") if result.get("note") else "") + dropped
    if mode == "yield":
        result["note"] = ((result.get("note") + " ") if result.get("note") else "") + (
            "gross_yield_pct is median rent per sq ft divided by median price per sq ft, ready homes only, "
            "part-share sales left out. Quote that percentage. Do not divide typical_annual_rent by typical_price.")
    if rows and (found := await _summary_result(summary)):
        result["market_summary"] = found
    if not rows:
        result["empty"] = True
    return result


def _add_cards(ctx: dict, rows: list[dict]) -> None:
    """Every catalog project a tool returned can become a property card if the answer names it."""
    cards = ctx.setdefault("card_rows", {})
    for row in rows:
        if row.get("name") and row.get("key"):
            cards.setdefault(str(row["name"]).casefold(), row)


def _note_names(ctx: dict, rows: list[dict]) -> None:
    """Project or building names seen in records; looked up as cards only if the answer names them."""
    names = ctx.setdefault("record_names", [])
    for row in rows:
        for field in ("project", "building", "name"):
            if isinstance(row.get(field), str) and row[field] not in names:
                names.append(row[field])


# --- search_projects: the project catalog with recorded sale facts ----------------------------------------------

_PROJECT_FIELDS = ("name", "community", "sub_community", "developer_name", "price", "price_kind", "sales_count",
                   "last_sold_on", "median_rent_aed", "rent_contracts", "gross_yield_pct", "bedroom_min",
                   "bedroom_max", "size_min", "size_max", "property_types", "project_status", "handover_time",
                   "handover_basis", "percent_completed", "progress_checked_on", "key")

_SEARCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "place": {"type": "string", "description": "Community or area name as the user said it; empty for all Dubai"},
        "bedrooms": {"type": "integer", "description": "0 for studio"},
        "min_price": {"type": "number"}, "max_price": {"type": "number"},
        "property_type": {"type": "string", "enum": ["apartment", "villa", "townhouse", "penthouse", "duplex"]},
        "status": {"type": "string", "enum": ["ready", "off-plan", "any"],
                   "description": "Default 'any' (ready and off-plan) when the user did not say"},
        "developer": {"type": "string"},
        "handover_year": {"type": "integer"},
        "sort_by": {"type": "string", "enum": ["relevance", "price_low", "price_high", "yield_high", "sales_high",
                                               "handover_soon", "handover_latest"],
                    "description": "Code sorts ALL matches; ranking sorts (price, yield, sales) only rank projects with "
                                   "at least 8 sales (and 8 rent contracts for yield); the rest come back as limited_data"},
        "limit": {"type": "integer", "description": "Rows to show, at most 25; default 10"},
    },
    "additionalProperties": False,
}

_ALL_MATCHES = 400  # every match is fetched and sorted in code, so a ranking never covers only a first page


def fresh_handover(status_group, completion_date, estimated_completion, end_date) -> tuple[str | None, str | None]:
    """The freshest handover date and what it is. Completed: the actual completion date. Under construction: DLD's
    latest estimated completion (updated from site progress), never the original planned date when a newer one
    exists. Returns (YYYY-MM-DD, basis)."""
    def day(value):
        text = str(value or "").strip()[:10]
        try:
            return _dt.date.fromisoformat(text).isoformat()
        except ValueError:
            return None

    status = str(status_group or "").lower()
    if status.startswith("completed"):
        if (d := day(completion_date) or day(end_date)):
            return d, "completed on"
        return None, None
    if (d := day(estimated_completion)):
        return d, "latest DLD estimated completion"
    if (d := day(end_date)):
        return d, "planned completion (no newer estimate)"
    return None, None


def _fill_developers(rows: list[dict]) -> None:
    """Search rows often lack developer_name; the project table has it (developer or developer group)."""
    from app.database.postgres import fetch

    # Also replaces each row's handover with the freshest one (fresh_handover) and adds build progress.
    keys = [r["key"] for r in rows if r.get("key")]
    if not keys:
        return
    found = {row["location_key"]: row for row in fetch(
        "select location_key, coalesce(nullif(btrim(developer), ''), developer_group) as developer, status_group, "
        "completion_date, estimated_completion, end_date, percent_completed, last_inspection_date "
        "from propai_projects where location_key = any(%s)", (keys,))}
    for row in rows:
        fresh = found.get(row.get("key"))
        if not fresh:
            continue
        if not row.get("developer_name") and fresh.get("developer"):
            row["developer_name"] = fresh["developer"]
        date, basis = fresh_handover(fresh.get("status_group"), fresh.get("completion_date"),
                                     fresh.get("estimated_completion"), fresh.get("end_date"))
        row["handover_time"], row["handover_basis"] = date, basis
        if fresh.get("status_group"):
            row["project_status"] = fresh["status_group"]
        if fresh.get("percent_completed") is not None and not str(fresh.get("status_group") or "").lower().startswith("completed"):
            row["percent_completed"] = float(fresh["percent_completed"])
            row["progress_checked_on"] = str(fresh.get("last_inspection_date") or "")[:10] or None


def _missing_details(row: dict, status: str) -> list[str]:
    """What a project lacks to be recommended. Recommended projects always carry every key detail; a project
    whose freshest handover date has already passed while still under construction is out of date.
    A completed project also needs recent rents and a yield; an off-plan one cannot have rents yet."""
    from app.agent.calculate import MIN_RENTS, MIN_SALES

    if status not in {"ready", "off-plan"}:
        status = "ready" if str(row.get("project_status") or "").lower().startswith("completed") else "off-plan"

    missing = [label for label, field in (("developer", "developer_name"), ("handover date", "handover_time"),
                                          ("price", "price")) if not row.get(field)]
    if (row.get("sales_count") or 0) < MIN_SALES:
        missing.append(f"fewer than {MIN_SALES} recent sales")
    if status == "ready" and ((row.get("rent_contracts") or 0) < MIN_RENTS or row.get("gross_yield_pct") is None):
        missing.append(f"fewer than {MIN_RENTS} recent rents")
    handover = str(row.get("handover_time") or "")[:10]
    if handover and not str(row.get("project_status") or "").lower().startswith("completed") \
            and handover < _today().isoformat():
        missing.append("handover date out of date")
    return missing


def _flags(row: dict) -> list[str]:
    """Data that looks wrong is labelled, never silently shown as a normal figure."""
    flags = []
    handover = str(row.get("handover_time") or "")[:10]
    status = str(row.get("project_status") or row.get("status") or "").lower()
    if handover and "off" in status and handover < _today().isoformat():
        flags.append(f"handover date {handover} has passed but the project is still off-plan: overdue")
    y = row.get("gross_yield_pct")
    if isinstance(y, (int, float)) and (y < 3 or y > 12):
        flags.append(f"unusual yield {y}% (rent and sale records may not match like for like)")
    if row.get("sales_count") is not None and row["sales_count"] < 8:
        flags.append(f"only {row['sales_count']} sales: limited data")
    return flags


_SORTS = {
    "price_low": ("price", False, False), "price_high": ("price", True, False),
    "yield_high": ("gross_yield_pct", True, True), "sales_high": ("sales_count", True, False),
}


async def _search_projects(args: dict, ctx: dict) -> dict:
    from app.agent.calculate import MIN_RENTS, MIN_SALES
    from app.retrieval.name_resolver import resolve
    from app.retrieval.propai_catalog import agent_projects

    filters: dict[str, Any] = {}
    place = str(args.get("place") or "").strip()
    if place and place.lower() != "dubai":
        fixed, closest = await _check_name(place)
        if closest:
            return {"ok": True, "empty": True, "did_you_mean": [{"asked": place, "closest_in_records": closest}],
                    "note": _ASK_ABOUT_NAME}
        filters["communities"] = [fixed or place]
    for key in ("bedrooms", "min_price", "max_price"):
        if args.get(key) is not None:
            filters[key] = args[key]
    if args.get("property_type"):
        filters["property_types"] = [args["property_type"]]
    status = args.get("status") or "any"
    if status == "ready":
        filters["ready_only"] = True
    elif status == "off-plan":
        filters["offplan_only"] = True
    if args.get("developer"):
        filters["developers"] = [args["developer"]]
    limit = max(1, min(int(args.get("limit") or 10), ROW_CAP))
    # All matches are needed to sort in code, but photos only for the rows this tool returns (below).
    rows, total = await asyncio.to_thread(agent_projects, filters, _ALL_MATCHES, photos=False)
    await asyncio.to_thread(_fill_developers, rows)  # developer + freshest handover date
    if args.get("handover_year") is not None:
        year = str(int(args["handover_year"]))
        rows = [r for r in rows if str(r.get("handover_time") or "").startswith(year)]
    # Only projects with every key detail are listed or recommended; the rest are counted, never named.
    incomplete = []
    for row in rows:
        if (missing := _missing_details(row, status)):
            incomplete.append({"name": row.get("name"), "missing": missing})
    rows = [r for r in rows if not _missing_details(r, status)]
    total = len(rows)  # count only the complete projects the answer may talk about
    sort = args.get("sort_by") or "relevance"
    limited: list[dict] = []
    if sort in _SORTS:
        field, descending, needs_rent = _SORTS[sort]
        ok, limited, unusual = [], [], []
        for row in rows:
            if row.get(field) is None:
                continue
            y = row.get("gross_yield_pct")
            if needs_rent and isinstance(y, (int, float)) and (y < 3 or y > 12):
                unusual.append(row)  # rent and sale records likely not like for like: never ranked
                continue
            short = (row.get("sales_count") or 0) < MIN_SALES or (needs_rent and (row.get("rent_contracts") or 0) < MIN_RENTS)
            (limited if short else ok).append(row)
        ok.sort(key=lambda r: r[field], reverse=descending)
        rows = ok
    elif sort in {"handover_soon", "handover_latest"}:
        today = _today().isoformat()
        dated = [r for r in rows if r.get("handover_time")]
        if sort == "handover_soon":  # upcoming handovers first; overdue ones after them (flagged)
            rows = (sorted([r for r in dated if str(r["handover_time"])[:10] >= today], key=lambda r: str(r["handover_time"]))
                    + sorted([r for r in dated if str(r["handover_time"])[:10] < today], key=lambda r: str(r["handover_time"])))
        else:
            rows = sorted(dated, key=lambda r: str(r["handover_time"]), reverse=True)
    shown = rows[:limit]
    projects = []
    for position, row in enumerate(shown, 1):
        item = {k: _plain(row.get(k)) for k in _PROJECT_FIELDS if row.get(k) not in (None, "", [])}
        if isinstance(item.get("handover_time"), str):
            item["handover_time"] = item["handover_time"][:10]
        if sort in _SORTS:
            item["rank"] = position
        if flags := _flags(row):
            item["flags"] = flags
        projects.append(item)
    result = {"ok": True, "filters_used": {**{k: v for k, v in args.items() if v not in (None, "")}, "status": status},
              "total_matching": total, "sorted_by": sort, "sorted_over": len(rows) + len(limited) if sort in _SORTS else total,
              "projects": projects,
              "note": "Each project's price is its median recorded DLD sale over the last 12 months (for the requested "
                      "bedrooms when bedrooms is set); sales_count counts those sales; median_rent_aed / rent_contracts "
                      "are Ejari rents; gross_yield_pct = rent per sq ft / price per sq ft; handover_time is the completion or expected "
                      "handover date. These are verified figures: no extra records_query is needed for them."}
    if sort in _SORTS and unusual:
        result["not_ranked_unusual_yield"] = [{"name": r.get("name"), "gross_yield_pct": r.get("gross_yield_pct")}
                                              for r in unusual[:8]]
    if limited:
        result["limited_data"] = [{"name": r.get("name"), "sales_count": r.get("sales_count"),
                                   "rent_contracts": r.get("rent_contracts")} for r in limited[:10]]
        result["limited_data_count"] = len(limited)
    if incomplete:
        result["left_out_incomplete_count"] = len(incomplete)
        result["left_out_note"] = ("Projects without complete, current details (developer, fresh handover date, price, "
                                   "enough recent sales/rents) are left out. Never name or recommend them.")
    if place and filters.get("communities") and filters["communities"][0] != place:
        result["name_matched"] = {"asked": place, "stored": filters["communities"][0]}
    if not rows:
        result["empty"] = True
    from app.retrieval.propai_catalog import attach_photos_by_key

    named = shown + (unusual[:8] if sort in _SORTS else [])
    try:
        await asyncio.to_thread(attach_photos_by_key, named)
    except Exception as exc:  # cards still show without photos
        log.info("project photos skipped: %s", exc)
    ctx["shown_candidates"] = shown
    _add_cards(ctx, named)
    return result


# --- project_details --------------------------------------------------------------------------------------------

async def _project_details(args: dict, ctx: dict) -> dict:
    from app.database.postgres import fetch
    from app.retrieval.name_resolver import resolve
    from app.retrieval.propai_catalog import exact_project_candidates, project_payment_plans

    name = str(args.get("name") or "").strip()
    if not name:
        return {"ok": False, "reason": "no project name"}
    matches = await asyncio.to_thread(exact_project_candidates, name)
    asked = name
    if not matches:
        fixed, closest = await _check_name(name)
        if closest:
            return {"ok": True, "empty": True, "did_you_mean": [{"asked": name, "closest_in_records": closest}],
                    "note": _ASK_ABOUT_NAME}
        if fixed:
            name = fixed
            matches = await asyncio.to_thread(exact_project_candidates, name)
    if not matches:
        return {"ok": True, "empty": True, "asked": asked}
    keys = [m["key"] for m in matches[:3]]
    rows = await asyncio.to_thread(fetch, """
        select name, location_key as key, master_project, area, coalesce(nullif(btrim(developer), ''), developer_group)
               as developer, status_group, development_status, offplan_status, percent_completed, completion_date,
               estimated_completion, end_date, last_inspection_date, left(coalesce(description, ''), 600) as description
        from propai_projects where location_key = any(%s) order by location_key limit 3""", (keys,))
    details = []
    for raw in rows:
        item = _plain(raw)
        item["handover"], item["handover_basis"] = fresh_handover(
            raw.get("status_group"), raw.get("completion_date"), raw.get("estimated_completion"), raw.get("end_date"))
        item["progress_checked_on"] = str(raw.get("last_inspection_date") or "")[:10] or None
        for old in ("completion_date", "estimated_completion", "end_date", "last_inspection_date"):
            item.pop(old, None)  # only the freshest date reaches the answer
        details.append(item)
    from app.retrieval.propai_catalog import agent_projects

    async def card(item):
        try:
            found, _ = await asyncio.to_thread(agent_projects, {"name": item["name"]}, 3)
            return [r for r in found if r.get("key") == item["key"]] or found[:1]
        except Exception:
            return []

    async def plans(item):
        try:
            return await asyncio.to_thread(project_payment_plans, item["key"], item["name"])
        except Exception:
            return None

    # Cards and payment plans are independent lookups: run them at the same time.
    found = await asyncio.gather(*(card(i) for i in details[:2]), *(plans(i) for i in details))
    for picked in found[:len(details[:2])]:
        _add_cards(ctx, picked)
        ctx.setdefault("detail_cards", []).extend(picked)
    for item, plan in zip(details, found[len(details[:2]):]):
        if plan:
            item["payment_plans"] = _plain(plan)
    result = {"ok": True, "projects": details}
    if name != asked:
        result["name_matched"] = {"asked": asked, "stored": name}
    return result


# --- shown_list: what the user is looking at ---------------------------------------------------------------------

async def _shown_list(args: dict, ctx: dict) -> dict:
    from app.answers.shown_results import shown_rankings, shown_rows

    memory = ctx.get("memory")
    kind, rows = shown_rows(memory) if memory is not None else (None, [])
    if not rows:
        return {"ok": True, "empty": True}
    if kind == "agents":
        items = [{"position": i + 1, "name": r.get("name"), "brn": r.get("brn"), "card_rank": r.get("card_rank"),
                  "card_valid_until": _plain(r.get("card_expiry_date"))} for i, r in enumerate(rows)]
        return {"ok": True, "kind": "agents", "items": items}
    items = [{"position": i + 1, **{k: _plain(r.get(k)) for k in _PROJECT_FIELDS if r.get(k) not in (None, "", [])}}
             for i, r in enumerate(rows[:ROW_CAP])]
    return {"ok": True, "kind": "projects", "items": items, "rankings": shown_rankings(memory) or {}}


# --- find_name: pgvector name matching ---------------------------------------------------------------------------

async def _find_name(args: dict, ctx: dict) -> dict:
    from app.retrieval.name_resolver import is_exact, resolve
    from app.retrieval.propai_vector_search import search_propai

    text = str(args.get("text") or "").strip()
    if not text:
        return {"ok": False, "reason": "no name"}
    exact = await asyncio.to_thread(is_exact, text)
    fixed, closest = (None, None) if exact else await _check_name(text)
    near = await asyncio.to_thread(search_propai, text, "places", 8)
    return {"ok": True, "exact": exact, "best_match": text if exact else fixed,
            **({"closest_unconfirmed": closest, "note_on_closest": _ASK_ABOUT_NAME} if closest else {}),
            "note": "nearest_stored_names also shows similar real places (e.g. a phase 2) to offer as alternatives",
            "nearest_stored_names": [{"name": r.get("label"), "level": r.get("level"), "score": r.get("score")}
                                     for r in near]}


# --- find_agents: 5-star agents with a BRN, never the agency -----------------------------------------------------

_TOP_RANKS = {"five star", "5 star", "5-star", "five-star", "top"}


async def _find_agents(args: dict, ctx: dict) -> dict:
    from app.retrieval.propai_catalog import list_brokers

    limit = max(1, min(int(args.get("limit") or 5), 10))
    rows = await asyncio.to_thread(list_brokers, args.get("name"), args.get("brn"), limit * 2,
                                   args.get("place"), None if (args.get("name") or args.get("brn")) else "top")
    named = bool(args.get("name") or args.get("brn"))
    agents = []
    for row in rows:
        rank = str(row.get("card_rank") or "").strip()
        if not row.get("brn") or (not named and rank.lower() not in _TOP_RANKS and "5" not in rank and "five" not in rank.lower()):
            continue
        agents.append({"name": row.get("name_en") or row.get("name"), "brn": row.get("brn"), "card_rank": rank,
                       "card_valid_until": _plain(row.get("card_expiry_date"))})
        if len(agents) == limit:
            break
    return {"ok": True, "agents": agents, "empty": not agents,
            "rules": "say 'agent', never 'broker'; never name the agent's company"}


# --- area_ranking: Dubai areas ranked over the last 12 months ----------------------------------------------------

async def _area_ranking(args: dict, ctx: dict) -> dict:
    from app.retrieval.propai_catalog import area_ranking

    metric = args.get("metric")
    rows = await asyncio.to_thread(area_ranking, metric, args.get("bedrooms"), max(1, min(int(args.get("limit") or 8), 15)))
    result = {"ok": True, "metric": metric, "period": "last 12 months", "areas": [_plain(r) for r in rows],
              "empty": not rows}
    if metric == "best_yield":
        result["note"] = ("yield_pct is median rent per sq ft divided by median price per sq ft, ready homes, "
                          "part-share sales left out. Quote yield_pct. Do not divide rent by price.")
    return result


# --- public_search: the web, only when our records have a gap ----------------------------------------------------

async def _public_search(args: dict, ctx: dict) -> dict:
    from app.retrieval.web_context import public_answer

    if not ctx.get("database_checked"):
        return {"ok": False, "reason": "check our database tools first; public search only fills what they lack"}
    question = str(args.get("question") or "").strip()
    known = str(args.get("known_from_records") or "").strip()[:1500] or None
    found = await asyncio.to_thread(public_answer, question, known)
    if not found:
        return {"ok": True, "empty": True}
    return {"ok": True, "source": "public web", "text": str(found.get("text") or "")[:3000],
            "sources": found.get("sources") or found.get("citations") or []}


# --- developer_track_record: how a developer has delivered --------------------------------------------------------

_DATE_TEXT = "case when estimated_completion ~ '^\\d{4}-\\d{2}-\\d{2}' then estimated_completion::date end"


async def _developer_track_record(args: dict, ctx: dict) -> dict:
    from app.database.postgres import fetch

    names = [str(n).strip() for n in (args.get("developers") or []) if str(n).strip()]
    if args.get("developer"):
        names.insert(0, str(args["developer"]).strip())
    names = [n for n in dict.fromkeys(names) if len(n) >= 3][:12]
    if not names:
        return {"ok": False, "reason": "need a developer name"}
    # One lookup per developer, all at the same time.
    found = await asyncio.gather(*(_one_track_record(name) for name in names))
    results = [{"asked": name, **one} for name, one in zip(names, found)]
    return {"ok": True, "track_records": results,
            "meaning": "running_late_90d: under-construction projects whose current estimated completion is more than "
                       "90 days after the planned completion date; cancelled: projects recorded as cancelled"}


async def _one_track_record(name: str) -> dict:
    from app.database.postgres import fetch

    like = f"%{name}%"
    rows = await asyncio.to_thread(fetch, f"""
        with p as (
            select coalesce(nullif(btrim(developer), ''), developer_group) as developer, status_group,
                   completion_date as planned, {_DATE_TEXT} as estimated, percent_completed
            from propai_projects
            where not is_plot and (developer ilike %s or developer_group ilike %s))
        select developer,
               count(*) as projects,
               count(*) filter (where status_group ilike 'completed%%') as completed,
               count(*) filter (where status_group ilike 'under%%') as under_construction,
               count(*) filter (where status_group ilike 'cancel%%') as cancelled,
               count(*) filter (where status_group ilike 'under%%' and estimated > planned + 90) as running_late_90d,
               round(avg(estimated - planned) filter (where status_group ilike 'under%%' and estimated > planned))
                   as avg_delay_days_of_late,
               round(avg(percent_completed) filter (where status_group ilike 'under%%')::numeric, 1)
                   as avg_pct_complete_under_construction
        from p group by 1 order by projects desc limit 3""", (like, like))
    developers = []
    for row in rows:
        row = _plain(row)
        under, late, total = row.get("under_construction") or 0, row.get("running_late_90d") or 0, row.get("projects") or 0
        row["late_share_pct"] = round(late / under * 100, 1) if under else None
        row["cancelled_share_pct"] = round((row.get("cancelled") or 0) / total * 100, 1) if total else None
        # Delivery risk from the record alone: share of live projects running late, and cancellations.
        share = row["late_share_pct"] or 0
        if not (row.get("completed") or 0):
            row["delivery_risk"] = "unknown (no completed project on record)"
        else:
            row["delivery_risk"] = ("high" if share >= 50 or (row["cancelled_share_pct"] or 0) >= 10
                                    else "medium" if share >= 20 or (row["cancelled_share_pct"] or 0) >= 5 else "low")
        developers.append(row)
    return {"developers": developers, "found": bool(rows)}


# --- data_freshness: how current the records are --------------------------------------------------------------------

async def _data_freshness(args: dict, ctx: dict) -> dict:
    from app.database.postgres import fetch

    row = (await asyncio.to_thread(fetch, """
        select (select max(instance_date) from propai_sales where deleted_at is null and instance_date <= current_date)
                   as latest_dld_sale,
               (select max(contract_start_date) from propai_rents where contract_start_date <= current_date)
                   as latest_ejari_rent""") or [{}])[0]
    return {"ok": True, **_plain(row), "sources": {"sales": "Dubai Land Department (DLD) registered transactions",
                                                    "rents": "Ejari registered rent contracts",
                                                    "projects": "Prop-AI project catalogue (DLD project register)"}}


# --- remember: the user's key facts for this chat -------------------------------------------------------------------

async def _remember(args: dict, ctx: dict) -> dict:
    from app.memory.chat_digest import merge_facts

    memory = ctx.get("memory")
    if memory is None:
        return {"ok": False, "reason": "no chat memory"}
    return {"ok": True, "key_facts": merge_facts(memory, args)}


TOOLS: dict[str, Tool] = {tool.name: tool for tool in (
    Tool("records_query",
         "DLD-registered sales and Ejari rent contracts: counts, medians, averages, price per sq ft, yields, lists, "
         "trends and comparisons by place, project, type, bedrooms, status and period. Fill the spec; leave the "
         "period empty for the default last 12 months. Sale status values: 'ready' or 'off-plan'. Status is recorded "
         "on sales only: never filter or group rents by status. For any rental "
         "yield of an area or project use mode 'yield' (median rent per sq ft / median price per sq ft, ready homes, "
         "same type, part-share sales left out) with the places and bedrooms in one call; never build a yield by "
         "dividing median rent by median sale price, and never from separate rent and sale queries.",
         _records_parameters(), _records_query),
    Tool("search_projects",
         "Find projects by place, bedrooms, budget, type, ready/off-plan, developer or handover year, with each "
         "project's median recorded sale, sales count, rent, yield, bedrooms, status and handover.",
         _SEARCH_PARAMETERS, _search_projects),
    Tool("project_details",
         "One project's facts: developer, community, status, completion, description and payment plans.",
         {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
          "additionalProperties": False}, _project_details),
    Tool("shown_list",
         "The projects or agents shown to the user in the last answer, in order, with computed rankings "
         "(cheapest, most sales, latest handover...). Use for 'the second one', 'the cheapest one', 'which are ready'.",
         {"type": "object", "properties": {}, "additionalProperties": False}, _shown_list),
    Tool("find_name",
         "Check a place or project name against the stored names; returns the exact or closest stored names. Use "
         "when a search came back empty and the name may be misspelt or partial.",
         {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
          "additionalProperties": False}, _find_name),
    Tool("find_agents",
         "Recommended 5-star real-estate agents with a BRN, optionally for a place, or one agent by name or BRN.",
         {"type": "object", "properties": {"place": {"type": "string"}, "name": {"type": "string"},
                                           "brn": {"type": "string"}, "limit": {"type": "integer"}},
          "additionalProperties": False}, _find_agents),
    Tool("area_ranking",
         "Dubai areas ranked over the last 12 months by median rent, median sale price or rental yield. "
         "best_yield is median rent per sq ft / median price per sq ft for ready homes, part-share sales left out. "
         "Quote yield_pct. Do not divide rent by price.",
         {"type": "object", "properties": {
             "metric": {"type": "string", "enum": ["cheapest_rent", "priciest_rent", "cheapest_buy", "priciest_buy",
                                                   "best_yield"]},
             "bedrooms": {"type": "integer"}, "limit": {"type": "integer"}},
          "required": ["metric"], "additionalProperties": False}, _area_ranking),
    Tool("developer_track_record",
         "A developer's delivery record: projects completed, under construction, cancelled, how many are running "
         "late against the planned completion date, average delay, average % complete. Use for developer or "
         "handover risk questions.",
         {"type": "object", "properties": {"developers": {"type": "array", "items": {"type": "string"},
                                                          "description": "All developers to check, in one call"},
                                           "developer": {"type": "string"}},
          "additionalProperties": False}, _developer_track_record),
    Tool("remember",
         "Save the user's OWN requirements for this chat (kept for the whole chat). Call it only when the user's "
         "message states a requirement about themselves: 'my budget is 1.5M', 'I want 2 bedrooms', 'I'm a yield "
         "investor', 'I only want ready homes', 'shortlist DEC Towers'. Never for a browsing question ('show me "
         "off-plan in Dubai South', 'sales in JVC' are questions, not requirements). Send only the fields the "
         "user stated; shortlist holds project names the user picked or accepted.",
         {"type": "object", "properties": {
             "budget_aed": {"type": "number"}, "bedrooms": {"type": "string"},
             "property_type": {"type": "string"}, "status": {"type": "string"},
             "areas": {"type": "array", "items": {"type": "string"}},
             "buyer_goal": {"type": "string"},
             "shortlist": {"type": "array", "items": {"type": "string"}},
             "notes": {"type": "string", "description": "Another lasting personal requirement the user "
                                                     "stated (e.g. near a school), one short line"}},
          "additionalProperties": False}, _remember),
    Tool("data_freshness",
         "Where our data comes from and the latest recorded DLD sale and Ejari rent dates.",
         {"type": "object", "properties": {}, "additionalProperties": False}, _data_freshness),
    Tool("public_search",
         "Public web search, after our database tools: fills what they lack or have little of (floor plans, unit "
         "sizes, brochures, amenities, schools, parks, family suitability, launches and upcoming projects, "
         "regulations, fees, visa rules, market news, or a project or area with limited records). Combine it with "
         "our figures; say which facts come from public sources.",
         {"type": "object", "properties": {"question": {"type": "string"},
                                           "known_from_records": {"type": "string",
                                                                  "description": "What our records already showed, "
                                                                                 "so the search covers only the rest"}},
          "required": ["question"], "additionalProperties": False}, _public_search),
)}


def _register_calculate():
    from app.agent.calculate import PARAMETERS, calculate

    TOOLS["calculate"] = Tool(
        "calculate",
        "Compute derived numbers: % change, differences, comparison with an average, rankings "
        "(only items with at least 8 sales, and 8 rent contracts for rent or yield) and purchase scenarios (cash "
        "needed, mortgage, cash flow, what-ifs). Use yield only when the price and yearly rent were both given. "
        "Area and project yields come from records_query mode yield. Inputs must come from tool results, the question "
        "or stated assumptions. Never calculate yourself.",
        PARAMETERS, calculate)


_register_calculate()


def _note_places(ctx: dict, args: dict, result: dict) -> None:
    """Community / area names a tool was asked about or returned; shown as cards only if the answer names them."""
    names = ctx.setdefault("place_names", [])
    found = [args.get("place"), args.get("community"), *(args.get("places") or []), *(args.get("areas") or [])]
    for item in args.get("filters") or ():  # a records query can name the community as a filter instead
        if isinstance(item, dict) and item.get("field") in {"community", "dld_area"} and item.get("op") in {"eq", "in"}:
            found.extend(str(item.get("value") or "").split(","))
    for row in (result.get("areas") or []) if isinstance(result, dict) else []:
        if isinstance(row, dict):
            found.append(row.get("place") or row.get("area"))
    for row in (result.get("projects") or []) if isinstance(result, dict) else []:
        if isinstance(row, dict):
            found.append(row.get("community"))
    for name in found:
        if isinstance(name, str) and name.strip() and name.strip() not in names:
            names.append(name.strip())


async def run_tool(name: str, args: dict, ctx: dict) -> dict:
    """Run one tool; a failure comes back as {"ok": False, "error": ...} so the agent can try another way."""
    import logging

    tool = TOOLS.get(name)
    if tool is None:
        return {"ok": False, "error": f"unknown tool {name}"}
    import time

    ctx.setdefault("tools_used", set()).add(name)
    started = time.monotonic()
    try:
        result = await tool.run(args or {}, ctx)
        logging.getLogger("acot.agent").info("agent tool %s seconds=%.2f", name, time.monotonic() - started)
        if name in {"records_query", "search_projects", "area_ranking"}:  # market filters only, no personal data
            import json as _json

            logging.getLogger("acot.agent").info("agent tool %s args=%s", name,
                                                 _json.dumps(args, ensure_ascii=False, default=str)[:900])
    except Exception as exc:
        logging.getLogger("acot.agent").warning("tool %s failed", name, exc_info=True)
        # A bad query spec will fail the same way again; only a transient lookup is worth a second try.
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                "retryable": not isinstance(exc, (ValueError, KeyError, TypeError))}
    _note_places(ctx, args or {}, result)
    if name not in {"public_search", "remember", "calculate", "shown_list"}:
        ctx["database_checked"] = True
        if result.get("empty"):
            ctx["database_gap"] = True
    if result.get("ok") is not False:
        from app.agent.calculate import numbers_in

        numbers_in(result, ctx.setdefault("seen_numbers", set()))  # what the calculator and the answer may use
    return result
