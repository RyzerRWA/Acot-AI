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
import re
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


def _market_summary(engine, fetch, spec: dict, today, averages=()) -> dict:
    """For a list of sales or rents: the whole period summarised by bedrooms, with the change against the 12 months
    before (computed here, so the answer gets structure, not only raw rows)."""
    import datetime as _dt

    rents = spec.get("table") == "rents"
    value, per_sqft = ("annual_rent", "rent_per_sqft") if rents else ("price", "price_per_sqft")
    metrics = [{"fn": "count", "field": "none"}, {"fn": "median", "field": value}, {"fn": "p10", "field": value},
               {"fn": "p90", "field": value}, {"fn": "median", "field": per_sqft}]
    extra = {}
    for field in averages:
        for fn, name in (("median", "median"), ("avg", "average")):
            if {"fn": fn, "field": field} not in metrics:
                metrics.append({"fn": fn, "field": field})
                extra[f"{name}_{field}"] = f"metric_{len(metrics)}_{fn}_{field}"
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
                        f"median_{per_sqft}": row["metric_5_median_" + per_sqft],
                        **{name: row.get(column) for name, column in extra.items()}})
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
        from app.agent import averages

        means = tuple(averages.fields_for(spec.get("table"), averages.for_turn(ctx)))
        tasks[key] = asyncio.ensure_future(asyncio.to_thread(
            _market_summary, engine, fetch, spec, today, *((means,) if means else ())))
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


_COMMERCIAL = re.compile(r"\b(?:shops?|offices?|retail|commercial|warehouses?)\b", re.I)
# "1-bed near shops", "close to my office": a place nearby, not the property the user asks about.
_NEARBY = re.compile(r"\b(?:near(?:by)?|close to|next to|beside|opposite|(?:walk|walking distance|minutes?|mins?|drive|"
                     r"commute)\s+(?:to|from))\s+(?:[\w'-]+\s+){0,3}?(?:shops?|offices?|retail|warehouses?)\b"
                     r"|\b(?:shops?|offices?|retail)\s+(?:nearby|close by|within walking)\b", re.I)


def _asks_commercial(question: str) -> bool:
    return bool(_COMMERCIAL.search(_NEARBY.sub(" ", question or "")))


_NEW_AND_RENEWAL = re.compile(r"\b(?:new|renew(?:al|ed|als)?)\b", re.I)
_BEDROOM_ASK = re.compile(
    r"\b(?:studios?|bedrooms?|1[\s-]?beds?|2[\s-]?beds?|one[\s-]?bedrooms?|two[\s-]?bedrooms?)\b", re.I)


def _homes_only(spec: dict) -> bool:
    """A query about bedrooms with no property type counts homes only. True when the filter was added."""
    filters = spec.setdefault("filters", [])
    fields = {f.get("field") for f in filters if isinstance(f, dict)}
    if "property_type" in fields or not ("bedrooms" in fields or "bedrooms" in (spec.get("group_by") or [])):
        return False
    filters.append({"field": "property_type", "op": "in", "value": HOME_TYPES})
    return True


def _fit_question_scope(spec: dict, question: str) -> str:
    """Keep bedroom counts residential unless the user named a commercial type, and split new rent contracts from renewals."""
    notes = []
    text = question or ""
    filters = spec.setdefault("filters", [])
    groups = spec.setdefault("group_by", [])
    bedroom_scope = any(isinstance(item, dict) and item.get("field") == "bedrooms" for item in filters) \
        or "bedrooms" in groups or bool(_BEDROOM_ASK.search(text))
    commercial = _asks_commercial(text)
    if bedroom_scope and not commercial:
        typed = next((item for item in filters if isinstance(item, dict) and item.get("field") == "property_type"), None)
        if typed is None:
            filters.append({"field": "property_type", "op": "in", "value": HOME_TYPES})
            notes.append("Bedrooms describe homes. Shops, offices and warehouses are left out.")
        elif str(typed.get("value") or "").lower() in {"shop", "office", "warehouse"} and re.search(r"\bstudios?\b", text, re.I):
            typed["op"], typed["value"] = "in", HOME_TYPES
            notes.append("A studio is a home. Shops and offices are not studios.")
    if commercial and bedroom_scope and "property_type" not in groups:
        groups.append("property_type")
        notes.append("Report shops and offices as commercial. Do not call a 0-bedroom shop a studio.")
    mentions = {m.group(0).lower() for m in _NEW_AND_RENEWAL.finditer(text)}
    if spec.get("table") == "rents" and spec.get("mode") != "yield" and {"new"} & mentions and any(m.startswith("renew") for m in mentions):
        if "contract_type" not in groups:
            groups.append("contract_type")
        notes.append("New contracts and renewals are separate groups. The gap between their medians is not rent growth. "
                     "A combined median must be calculated from all contracts, not from the two group medians.")
    return " ".join(notes)


_HOME_KEYS = {t.lower() for t in HOME_TYPES.split(",")} | {"flat", "townhouse", "penthouse", "duplex"}


def _non_home(kind) -> bool:
    return bool(kind) and str(kind).strip().lower() not in _HOME_KEYS


def _only_non_homes(spec: dict) -> bool:
    for item in spec.get("filters") or []:
        if isinstance(item, dict) and item.get("field") == "property_type" and item.get("op") in {"eq", "in"}:
            kinds = [v for v in str(item.get("value") or "").split(",") if v.strip()]
            return bool(kinds) and all(_non_home(v) for v in kinds)
    return False


def _reconcile_bedrooms(spec: dict, rows: list[dict], overall_rows: list[dict], shown: list[dict]) -> dict:
    """Whether the bedroom rows add up to the overall count. counts_match is None when that cannot be judged."""
    grouped, overall = _count_from_rows(rows), _count_from_rows(overall_rows)
    if not rows and overall is not None:
        grouped = 0
    limit = max(1, min(int(spec.get("limit") or 10), ROW_CAP))
    cut = len(rows) > len(shown) or (len(rows) >= limit and grouped != overall)
    match = None if grouped is None or overall is None or cut else grouped == overall
    note = ("Overall figures come from the same filtered sales as the bedroom rows. "
            "An overall median is not the average of bedroom medians.")
    unknown = any(row.get("bedrooms") == "unknown" for row in shown)
    if unknown:
        note += " Show unknown bedrooms as their own row."
    if cut:
        note += " Only some groups are shown here, so their counts add up to less than the overall count."
    return {"grouped_count": grouped, "overall_count": overall, "unknown_bedrooms_included": unknown,
            "counts_match": match, "note": note}


async def _mean_figures(engine, fetch, spec: dict, today, fields: list[str], by_bedrooms: bool) -> dict:
    """Median and mean for a lookup whose own mode carries neither."""
    base = {k: v for k, v in spec.items() if k not in {"order_by", "limit", "group_by", "metrics", "mode"}}
    metrics = [{"fn": "count", "field": "none"}] + [{"fn": fn, "field": f} for f in fields for fn in ("median", "avg")]
    out = {}
    for name, groups in (("overall", []), *((("by_bedrooms", ["bedrooms"]),) if by_bedrooms else ())):
        sql, params = await asyncio.to_thread(engine.compile_spec, {
            **base, "mode": "aggregate", "group_by": groups, "metrics": metrics, "limit": ROW_CAP}, today)
        out[name] = [_plain(r) for r in await asyncio.to_thread(fetch, sql, params)]
    return out


def _record_means(ctx: dict, spec: dict, scope: str, fields: list[str], rows=(), overall=()) -> None:
    from app.agent import averages

    if not fields:
        return
    ctx["mean_queries"] = ctx.get("mean_queries", 0) + 1
    place = ", ".join(str(p) for p in spec.get("places") or []) or "All Dubai"
    # Figures beside a yield lookup count only when no other lookup gave an average.
    key = "mean_rows_spare" if spec.get("mode") == "yield" else "mean_rows"
    averages.record(ctx, ctx["mean_queries"], rows, fields, scope=scope, place=place, key=key)
    averages.record(ctx, ctx["mean_queries"], overall, fields, scope=scope, place=place, overall=True, key=key)


_MEAN_NOTE = ("The user asked for the arithmetic mean. Show every avg / average figure as 'Average', separate "
              "from the median, for each row you report.")


def _count_from_rows(rows: list[dict]) -> int | None:
    total, found = 0, False
    for row in rows or []:
        for key, value in row.items():
            if re.fullmatch(r"metric_\d+_count_\w+", str(key)) and value is not None:
                total += int(value)
                found = True
                break
    return total if found else None


def _contract_gap(rows: list[dict]) -> dict | None:
    """New-contract median against the renewal median, when each group appears once."""
    def median_of(row):
        for key, value in row.items():
            if "median" in str(key) and "rent" in str(key) and value is not None:
                return float(value)
        return None

    new = [row for row in rows if str(row.get("contract_type") or "").lower() == "new"]
    renew = [row for row in rows if str(row.get("contract_type") or "").lower().startswith("renew")]
    if len(new) != 1 or len(renew) != 1:
        return None
    new_median, renewal_median = median_of(new[0]), median_of(renew[0])
    if not new_median or not renewal_median:
        return None
    return {"new_median": new_median, "renewal_median": renewal_median,
            "new_vs_renewal_pct": round((new_median - renewal_median) / renewal_median * 100, 2),
            "meaning": "This gap is the new-contract median compared with the renewal median. It is not rent growth."}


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
    question = str(ctx.get("question") or "")
    homes_only = False if _asks_commercial(question) else _homes_only(spec)
    scope_note = _fit_question_scope(spec, question)
    if "contract_type" in (spec.get("group_by") or []):
        ctx["contract_types_split"] = True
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
    from app.agent import averages

    means = averages.fields_for(spec.get("table"), averages.for_turn(ctx))
    by_bedrooms = mode == "aggregate" and "bedrooms" in (spec.get("group_by") or [])
    if mode == "aggregate" and means:
        spec["metrics"] = averages.with_metrics(spec.get("metrics"), means, median=True)
    if by_bedrooms and spec.get("table") in engine.TABLES:
        metrics = [m for m in spec.get("metrics") or [] if isinstance(m, dict)]
        if metrics and not any(m.get("fn") == "count" for m in metrics):
            spec["metrics"] = [*metrics, {"fn": "count", "field": "none"}]
        if spec["group_by"] == ["bedrooms"]:
            spec["limit"] = ROW_CAP  # a breakdown that must add up shows every bedroom group
    summary = _summary_task(engine, fetch, spec, today, ctx)
    if mode == "report":
        asked = means or [m["field"] for m in spec.get("metrics") or [] if isinstance(m, dict)
                          and m.get("fn") == "avg" and m.get("field") in averages.FIELDS.get(spec.get("table"), {}).values()]
        # A report runs six queries at once; one report at a time keeps the connection pool (10) free.
        async with _report_slot():
            sections = await asyncio.to_thread(engine._report_sections, spec, today, *((tuple(asked),) if asked else ()))
        rows = {name: [_plain(r) for r in part[:ROW_CAP]] for name, part in sections.items()}
        result = {"ok": True, "scope": engine.describe(spec, today)}
        if means:
            # Ahead of the sections, so a long report never cuts these figures off.
            result["averages"] = {"note": _MEAN_NOTE, "overall": rows.get("totals") or [],
                                  "by_bedrooms": rows.get("by_bedrooms") or []}
            split = rows.get("by_status") or rows.get("by_contract_type") or []
            _record_means(ctx, spec, result["scope"], means,
                          [*(rows.get("by_bedrooms") or []), *split, *(rows.get("by_property_type") or [])],
                          rows.get("totals") or [])
        result.update({"spec": spec, "sections": rows})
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
    if "bedrooms" in (spec.get("group_by") or []) and mode != "rows":
        non_homes = _only_non_homes(spec)
        for row in plain_rows:
            if row.get("bedrooms") in (None, "", -1):
                if non_homes or _non_home(row.get("property_type")):
                    row["bedrooms"] = "not applicable"
                    row["bedroom_label"] = "bedrooms do not apply to this property type"
                else:
                    row["bedrooms"] = "unknown"
                    row["bedroom_label"] = "unknown bedrooms"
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
    if scope_note:
        result["note"] = ((result.get("note") + " ") if result.get("note") else "") + scope_note
    if dropped:
        result["note"] = ((result.get("note") + " ") if result.get("note") else "") + dropped
    if mode == "yield":
        for row in plain_rows:
            if row.get("rent_per_sqft") is not None and row.get("price_per_sqft") is not None:
                row["yield_basis"] = (f"{row['rent_per_sqft']} rent per sq ft / "
                                      f"{row['price_per_sqft']} price per sq ft")
        ctx.setdefault("yield_rows", []).extend(plain_rows)
        result["note"] = ((result.get("note") + " ") if result.get("note") else "") + (
            "gross_yield_pct is median rent per sq ft divided by median price per sq ft, ready homes only, "
            "part-share sales left out. Quote gross_yield_pct together with rent_per_sqft and price_per_sqft. "
            "Do not divide typical_annual_rent by typical_price.")
    if mode == "aggregate" and "contract_type" in (spec.get("group_by") or []):
        overall_spec = {**spec, "group_by": [g for g in (spec.get("group_by") or []) if g != "contract_type"]}
        try:
            overall_sql, overall_params = await asyncio.to_thread(engine.compile_spec, overall_spec, today)
            overall_rows = await asyncio.to_thread(fetch, overall_sql, overall_params)
            result["all_contracts"] = [_plain(r) for r in (overall_rows or [])[:ROW_CAP]]
            result["note"] = ((result.get("note") + " ") if result.get("note") else "") + (
                "all_contracts is the combined figure from every contract. Do not average the New and Renew medians.")
        except Exception:
            log.warning("combined rent contracts lookup failed", exc_info=True)
        if (gap := _contract_gap(plain_rows)):
            result["new_vs_renewal"] = gap
    if by_bedrooms:
        overall_spec = {**spec, "group_by": [g for g in (spec.get("group_by") or []) if g != "bedrooms"]}
        try:
            overall_sql, overall_params = await asyncio.to_thread(engine.compile_spec, overall_spec, today)
            overall_rows = [_plain(r) for r in (await asyncio.to_thread(fetch, overall_sql, overall_params)) or []]
            result["overall"] = overall_rows[:ROW_CAP]
            recon = _reconcile_bedrooms(spec, [_plain(r) for r in rows or []], overall_rows, plain_rows)
            result["bedroom_reconciliation"] = recon
            result["note"] = ((result.get("note") + " ") if result.get("note") else "") + recon["note"]
            # The check follows the widest breakdown of the turn; an empty or one-group lookup never replaces it.
            if len(plain_rows) > 1 and len(plain_rows) >= ctx.get("bedroom_groups", 0):
                ctx["bedroom_groups"] = len(plain_rows)
                ctx["bedroom_reconciliation"] = {
                    **recon, "row_counts": [c for r in plain_rows if (c := _count_from_rows([r])) is not None]}
        except Exception:
            log.warning("bedroom overall lookup failed", exc_info=True)
    if rows and (found := await _summary_result(summary)):
        result["market_summary"] = found
    if means and rows:
        await _attach_means(engine, fetch, spec, today, ctx, result, means)
    if not rows:
        result["empty"] = True
    return result


async def _attach_means(engine, fetch, spec, today, ctx, result, means) -> None:
    """Make sure this result carries the requested means and remember them for the answer check."""
    mode, scope = spec.get("mode"), result["scope"]
    try:
        if mode == "aggregate":
            if spec.get("group_by"):
                _record_means(ctx, spec, scope, means, result["rows"], result.get("overall") or [])
            else:
                _record_means(ctx, spec, scope, means, (), result["rows"])
        else:
            figures = result.get("market_summary")
            if not figures:
                part = spec
                if mode == "yield":  # a yield question's price filter is a budget; keep only type and bedrooms
                    part = {**spec, "filters": [f for f in spec.get("filters") or []
                                                if f.get("field") in {"bedrooms", "property_type"}]}
                    scope = engine.describe(part, today)
                figures = await _mean_figures(engine, fetch, part, today, means,
                                              bool(_BEDROOM_ASK.search(str(ctx.get("question") or ""))))
                figures = {"scope": scope, **figures}
                result["averages"] = figures
            _record_means(ctx, spec, scope, means, figures.get("by_bedrooms") or [], figures.get("overall") or [])
    except Exception:
        log.warning("average lookup failed", exc_info=True)
        return
    result["note"] = ((result.get("note") + " ") if result.get("note") else "") + _MEAN_NOTE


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
        item["planned_handover"] = str(raw.get("end_date") or "")[:10] or None
        item["estimated_handover"] = str(raw.get("estimated_completion") or "")[:10] or None
        completed = "complet" in str(raw.get("status_group") or "").lower()
        item["completed_on"] = (str(raw.get("completion_date") or "")[:10] or None) if completed else None
        for old in ("completion_date", "estimated_completion", "end_date", "last_inspection_date"):
            item.pop(old, None)
        if item.get("percent_completed") is not None:
            checked = item["progress_checked_on"] or "an unrecorded date"
            item["progress_note"] = (f"Progress is the latest available record, {item['percent_completed']}% as of "
                                     f"{checked}. It is not a live site reading.")
        if item["planned_handover"] and item["estimated_handover"] and item["planned_handover"] != item["estimated_handover"]:
            item["handover_note"] = ("These are different records: planned_handover is the earlier plan and "
                                     "estimated_handover is the later estimate. State both with their dates.")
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
         "dividing median rent by median sale price, and never from separate rent and sale queries. "
         "Bedroom counts are homes unless the user named shops or offices. New versus renewal rents: group by "
         "contract_type. Contract counts are recorded activity, not demand. "
         "For a median and an average together, or a 'mean', use mode 'aggregate' with both median and avg metrics.",
         _records_parameters(), _records_query),
    Tool("search_projects",
         "Find projects by place, bedrooms, budget, type, ready/off-plan, developer or handover year, with each "
         "project's median recorded sale, sales count, rent, yield, bedrooms, status and handover.",
         _SEARCH_PARAMETERS, _search_projects),
    Tool("project_details",
         "One project's facts: developer, community, status, completion, percent complete with the progress check "
         "date, planned and estimated handover when they differ, description and payment plans.",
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
        "needed, mortgage, cash flow, what-ifs). Use yield only when the price and yearly rent were both given; "
        "pass vacancy_months, service_charge_aed and maintenance_aed when the user stated them. "
        "Use max_price for the highest price that still meets a target yield. "
        "Use payment_plan to add milestone percentages. "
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
    if name in {"project_details", "search_projects", "area_ranking"} and result.get("ok") is not False \
            and not result.get("empty") and ctx.get("mean_measures"):
        result["average_note"] = ("These figures are medians only. For the average (arithmetic mean) the user asked "
                                  "for, call records_query in mode 'aggregate' with avg and median metrics.")
    if name not in {"public_search", "remember", "calculate", "shown_list"}:
        ctx["database_checked"] = True
        if result.get("empty"):
            ctx["database_gap"] = True
    if result.get("ok") is not False:
        from app.agent.calculate import numbers_in

        numbers_in(result, ctx.setdefault("seen_numbers", set()))  # what the calculator and the answer may use
        if name == "calculate":
            ctx.setdefault("calculations", []).append(result)
    return result
