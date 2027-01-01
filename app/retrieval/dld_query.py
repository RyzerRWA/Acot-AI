"""General DLD query engine: any sales or rent question the fixed handlers cannot express.

The model fills a small query spec (whitelisted fields, operators, groupings and statistics); this module
compiles it to parameterised SQL over propai_sales / propai_rents, runs it, and writes the answer from the
returned rows only. Model text never reaches SQL as code: identifiers come from the whitelists below and
every value is a bound parameter. Rows are recorded as evidence, so the answer check verifies each figure.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date, timedelta
from functools import lru_cache

from app.answers.plan_scope import ALL_TIME_START
from app.database.postgres import CLEAN_SALE, fetch
from app.retrieval.evidence_capture import record_evidence

_LOG = logging.getLogger(__name__)
_FLOOR = "(case when floor ~ '^[0-9]{1,3}$' then floor::int end)"
_PLACE_COLS = ("master_project_prop_ai", "project_name_prop_ai", "building_name_prop_ai", "area_name_prop_ai")

TABLES = {
    "sales": {
        "from": "public.propai_sales",
        "date": "instance_date",
        "clean": CLEAN_SALE,
        "fields": {
            "community": "master_project_prop_ai", "project": "project_name_prop_ai", "building": "coalesce(building_name_prop_ai, project_name_prop_ai)",
            "dld_area": "area_name_prop_ai", "developer": "developer_group", "property_type": "property_type",
            "status": "development_status", "mortgage": "mortgage", "bedrooms": "bedrooms", "floor": _FLOOR,
            "price": "sale_price", "price_per_sqft": "price_per_sqft", "size_sqft": "procedure_area_sqft",
            "times_sold": "num_times_sold", "previous_price": "last_sale_price",
            "gain_vs_previous_pct": "change_last_sale_percentage",
            "days_since_previous_sale": "(instance_date - last_sale_date)",
        },
        "rows": ("instance_date as date", "project_name_prop_ai as project", "master_project_prop_ai as community",
                 "bedrooms", "property_type", "development_status as status", "sale_price as price",
                 "round(procedure_area_sqft) as size_sqft", "round(price_per_sqft) as price_per_sqft", "floor", "mortgage"),
    },
    "rents": {
        "from": "public.propai_rents",
        "date": "contract_start_date",
        "clean": "deleted_at is null and annual_amount > 0 and lower(coalesce(outlier_flag, '')) not in ('1', 'true')",
        "fields": {
            "community": "master_project_prop_ai", "project": "project_name_prop_ai", "building": "building_name_prop_ai",
            "dld_area": "area_name_prop_ai", "developer": "developer_group", "property_type": "property_type",
            "bedrooms": "bedrooms", "floor": _FLOOR, "annual_rent": "annual_amount", "rent_per_sqft": "rent_per_sqft",
            "size_sqft": "actual_area_sqft", "contract_type": "contract_type", "contract_months": "contract_months",
        },
        "rows": ("contract_start_date as date", "project_name_prop_ai as project", "master_project_prop_ai as community",
                 "bedrooms", "property_type", "contract_type", "annual_amount as annual_rent",
                 "round(actual_area_sqft) as size_sqft", "contract_months"),
    },
}
_ALL_FIELDS = sorted({f for t in TABLES.values() for f in t["fields"]})
_OPS = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
_FNS = {"count": "count(*)", "median": "percentile_cont(0.5) within group (order by {x})", "avg": "avg({x})",
        "min": "min({x})", "max": "max({x})", "sum": "sum({x})",
        "p10": "percentile_cont(0.1) within group (order by {x})",
        "p90": "percentile_cont(0.9) within group (order by {x})"}
_PERIODS = {"month": "date_trunc('month', {d})::date", "quarter": "date_trunc('quarter', {d})::date",
            "year": "extract(year from {d})::int"}
_TEXT = {"community", "project", "building", "dld_area", "developer", "property_type", "status", "mortgage", "contract_type"}


def spec_schema() -> dict:
    s = lambda **kw: {"type": "string", **kw}
    obj = lambda props: {"type": "object", "additionalProperties": False, "properties": props, "required": list(props)}
    return obj({
        "answerable": {"type": "boolean"},
        "table": s(enum=["sales", "rents"]),
        "places": {"type": "array", "items": s()},
        "date_from": {"type": ["string", "null"]},
        "date_to": {"type": ["string", "null"]},
        "filters": {"type": "array", "items": obj({"field": s(enum=_ALL_FIELDS), "op": s(enum=[*_OPS, "in"]), "value": s()})},
        "group_by": {"type": "array", "items": s(enum=[*_ALL_FIELDS, *_PERIODS, "place"])},
        "metrics": {"type": "array", "items": obj({"fn": s(enum=list(_FNS)), "field": s(enum=[*_ALL_FIELDS, "none"])})},
        "mode": s(enum=["aggregate", "rows", "yield", "report"]),
        "order_by": s(), "order_dir": s(enum=["asc", "desc"]),
        "limit": {"type": "integer"},
    })


SPEC_PROMPT = """Turn a Dubai property question into a query spec over Dubai Land Department records. Today is {today}.
Tables:
- sales: one row per registered sale. Fields: community (e.g. JUMEIRAH VILLAGE CIRCLE), project, building, dld_area \
(official DLD area, e.g. MARSA DUBAI), developer (e.g. EMAAR, DAMAC, BINGHATTI), property_type (Apartment, Villa, Office, \
Hotel Apartment, Land, Shop; townhouses are Villa), status (Off-Plan or Existing = ready), mortgage (Yes or No; No = cash), \
bedrooms (0 = studio), floor, price (AED), price_per_sqft, size_sqft, times_sold (2+ = resale), previous_price, \
gain_vs_previous_pct, days_since_previous_sale (a flip = resold within 365 days).
- rents: one row per registered rent contract (Ejari). Fields: community, project, building, dld_area, developer, \
property_type (Apartment, Villa, Office, Shop, ...), bedrooms, floor, annual_rent (AED/year), rent_per_sqft, size_sqft, \
contract_type (New or Renew), contract_months.
Rules:
- places: the community/project/building names the user named, as written (e.g. "JVC", "Damac Hills 2"); [] for all Dubai.
- Two or more places to compare: list them all and add "place" to group_by.
- date_from inclusive, date_to exclusive, YYYY-MM-DD. "this year" = Jan 1 this year to tomorrow; "last month" = the \
previous calendar month; a month named alone ("october", "in november") = that whole calendar month, the most recent one that has started (e.g. october -> 2026-10-01 to 2026-11-01); "Q3 2026" = 2026-07-01 to 2026-10-01. No period stated: the last 12 months, exactly date_from {last12_from} and date_to {today} (say so later); a follow-up that names no new period uses that same window. "All time", "entire data", "full history", "ever" = date_from 1998-01-01, the first year on record.
- Typical prices, rents and their change over time use median (robust to a few very large deals); use avg only when \
the user says average or mean.
- Use filters only for constraints the user stated. "in" takes comma-separated values. Text values are matched case-insensitively.
- Counts, averages, medians, rankings, trends, comparisons: mode=aggregate with metrics (count uses field "none") and \
group_by (month/quarter/year for trends). Rankings: order_by "metric_1" (first metric) etc., desc, limit 5-10.
- "show / list / latest / cheapest / most expensive / largest / highest psf" records: mode=rows, order_by a field (or "date"), limit 8.
- "Which area / community" means group_by community (dld_area only if the user says DLD area).
- Rental yield / ROI: mode=yield, table=sales, places and group_by (e.g. community for "best yield areas"), filters only \
on bedrooms or property_type, plus a price filter for a budget ("under 1m" = price lt 1000000), order_dir desc, limit 10.
- A report, breakdown, overview or "sales/rent data" for a place and period: mode=report (table sales, or rents for \
rent data), places and period; filters only if stated. "All property types" is no filter.
- answerable=false when the question is not about recorded sales or rents (e.g. amenities, laws, forecasts).

Question: {question}"""


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


@lru_cache(maxsize=64)
def _names_in_window(table: str, date_col: str, start: str, end: str) -> dict:
    """Distinct place names per column among the records in the period (a few hundred; the date index makes it fast)."""
    rows = fetch(f"select distinct {', '.join(_PLACE_COLS)} from {table} where {date_col} >= %s::date and {date_col} < %s::date",
                 [start, end])
    return {c: sorted({r[c] for r in rows if r.get(c)}) for c in _PLACE_COLS}


def _matches(value: str, exact: set, aliases: tuple, phases: tuple) -> bool:
    """DLD spells names loosely ("JUMERIAH BEACH RESIDENCE  - JBR"): compare letters and digits only. A short alias
    (JBR) may end the name; numbered phases and towers of a project belong to it ("AZIZI VENICE 15 - BUILDING B");
    roman-numeral communities ("ARABIAN RANCHES II") are separate places."""
    n = _norm(value)
    return n in exact or n.endswith(aliases) or any(p.match(n) for p in phases)


def _community_values(raw: str, masters: list[str], table: dict) -> list[str] | None:
    """Return the stored community spellings, [] for a known name with no rows,
    or None when the input may instead be a building, project or district.
    """
    from app.retrieval import propai_catalog as catalog

    aliases = catalog._static_dubai_names()
    canonical = catalog.canonical_area_name(raw, aliases=aliases)
    names = catalog._expanded([canonical])
    if table["from"] == TABLES["sales"]["from"] and (registered := catalog._REGISTERED_SALE_MASTERS.get(canonical.casefold())):
        names = [registered]
    keys = {_norm(n) for n in names}
    keys.update(_norm(re.sub(r"\s(2|3)$", lambda m: " " + "i" * int(m[1]), n)) for n in names)
    # Some master labels include a parenthesised alias or a trailing abbreviation.
    short = {a for a, name in aliases.items() if 2 < len(a) <= 4 and _norm(name) in keys}
    values = []
    for value in masters:
        label = re.sub(r"\s*\([^)]*\)", "", value).strip()
        base, sep, suffix = label.rpartition("-")
        if _norm(label) in keys or (sep and suffix.strip().lower() in short
                                    and (_norm(base) in keys or _norm(catalog.known_dubai_label(base)) in keys)):
            values.append(value)
    if not values:
        # A community named without a phase covers its numbered phases ("INTERNATIONAL CITY PHASE 1/2/3").
        # The reverse never widens: a named phase or a roman-numeral community stays its own place.
        phased = re.compile("(?:" + "|".join(re.escape(k) for k in sorted(keys) if len(k) >= 5) + r")(?:phase|ph)\d+$") \
            if any(len(k) >= 5 for k in keys) else None
        if phased and not re.search(r"(?:phase|ph)\s*\d+\s*$|\s\d+\s*$", raw.strip(), re.I):
            values = [value for value in masters if phased.match(_norm(re.sub(r"\s*\([^)]*\)", "", value)))]
    if values or raw.casefold() in aliases:
        return values
    return None


def _district_values(raw: str, districts: list[str]) -> list[str]:
    from app.retrieval import propai_catalog as catalog

    canonical = catalog.canonical_area_name(raw)
    mapped = catalog._CATALOG_LABELS.get(canonical.casefold())
    label = mapped[0] if mapped and mapped[1] == "area" else canonical
    return [value for value in districts if _norm(value) == _norm(label)]


def _place_match(names: list[str], known: dict) -> tuple[str, list]:
    exact = {_norm(n) for n in names}
    aliases = tuple(a for a in exact if 2 < len(a) <= 4)
    phases = tuple(re.compile(f"{re.escape(n)}(?:[0-9]|tower|building|phase|block|podium|cluster)") for n in exact if len(n) >= 5)
    parts, params = [], []
    for c in _PLACE_COLS:
        values = [v for v in known[c] if _matches(v, exact, aliases, phases)]
        if values:
            parts.append(f"{c} = any(%s)")
            params.append(values)
    return ("(" + " or ".join(parts) + ")", params) if parts else ("false", [])


@lru_cache(maxsize=512)
def _resolved_cached(raw: str) -> str | None:
    from app.retrieval.propai_catalog import resolve_dubai_place

    return resolve_dubai_place(raw)


def _resolved(raw: str) -> str | None:
    """A failed lookup returns None for this call only; only real answers are cached."""
    try:
        return _resolved_cached(raw)
    except Exception:
        return None


def _places_clause(places: list[str], table: dict, start: str, end: str) -> tuple[str, list, list[tuple[str, str, list]]]:
    """Each named place matched as written, as resolved, and with a trailing 2/3 as II/III (DLD spelling)."""
    labelled, sql, params = [], [], []
    for raw in places:
        if raw.strip().lower() in {"dubai", "uae", "all dubai"}:
            continue
        raw = raw.strip()
        try:  # a misspelt name ("Dubai Hils Estate") becomes its stored label first: pgvector, checked by spelling
            from app.retrieval.name_resolver import is_sure, resolve

            found = resolve(raw)
            raw = found["name"] if is_sure(found) else raw  # a weaker match is never used without asking
        except Exception:
            pass
        known = _names_in_window(table["from"], table["date"], start, end)
        master = table["fields"]["community"]
        communities = _community_values(raw, known[master], table)
        if communities:
            clause, values = f"{master} = any(%s)", [communities]
        elif district := _district_values(raw, known[table["fields"]["dld_area"]]):
            clause, values = "area_name_prop_ai = any(%s)", [district]
        elif communities == []:
            clause, values = "false", []
        else:
            names = {raw.lower()}
            resolved = _resolved(raw)
            # A numbered phase must not resolve to the parent.
            if resolved and resolved.lower() == re.sub(r"\s+\d+$", "", raw.lower()) != raw.lower():
                resolved = None
            if resolved and resolved.lower() != "dubai":
                names.add(resolved.lower())
            names |= {re.sub(r"\s(2|3)$", lambda m: " " + "i" * int(m.group(1)), n) for n in names}
            clause, values = _place_match(sorted(names), known)
        if values and any((clause, values) == (c, v) for _, c, v in labelled):
            continue
        labelled.append((raw.strip(), clause, values))
        sql.append(clause)
        params += values
    if not labelled:
        return "", [], []
    return "(" + " or ".join(sql) + ")", params, labelled


_SERIES_CAP = 120


def _comparison_period(spec: dict) -> str | None:
    """A timeline needs all place/period pairs. Explicit metric rankings still use their requested limit."""
    groups = spec.get("group_by") or []
    if (spec["mode"] != "aggregate" or len(groups) != 2
            or re.fullmatch(r"metric_\d+", spec.get("order_by") or "")):
        return None
    named = sum(p.strip().lower() not in {"dubai", "uae", "all dubai"} for p in spec.get("places") or []) > 1
    filtered = any(f["field"] == "community" and f["op"] == "in" for f in spec.get("filters") or [])
    if ("place" in groups and named) or ("community" in groups and (named or filtered)):
        return next((g for g in groups if g in _PERIODS), None)
    return None


def compile_spec(spec: dict, today: date, cap: int = 25) -> tuple[str, list]:
    table = TABLES[spec["table"]]
    fields, d = table["fields"], table["date"]
    where, params = [table["clean"]], []
    start = spec.get("date_from") or (today - timedelta(days=365)).isoformat()
    end = min(spec.get("date_to") or "9999", (today + timedelta(days=1)).isoformat())  # no future window
    place_sql, place_params, labelled = _places_clause(spec.get("places") or [], table, start, end)
    if place_sql:
        where.append(place_sql)
        params += place_params
    where += [f"{d} >= %s::date", f"{d} < %s::date"]
    params += [start, end]
    for f in spec.get("filters") or []:
        col = fields.get(f["field"])
        if col is None:
            raise ValueError(f"{f['field']} is not recorded for {spec['table']}")
        if f["field"] == "community" and f["op"] in {"eq", "in", "ne"}:
            known = _names_in_window(table["from"], d, start, end)
            labels = f["value"].split(",") if f["op"] == "in" else [f["value"]]
            matches = [v for label in labels if label.strip()
                       for v in (_community_values(label.strip(), known[col], table) or [])]
            where.append(f"{col} <> all(%s)" if f["op"] == "ne" else f"{col} = any(%s)")
            params.append(list(dict.fromkeys(matches)))
        elif f["op"] == "in":
            values = [v.strip() for v in f["value"].split(",") if v.strip()]
            where.append(f"lower({col}::text) = any(%s)" if f["field"] in _TEXT else f"{col} = any(%s)")
            params.append([v.lower() for v in values] if f["field"] in _TEXT else [float(v) for v in values])
        elif f["field"] in _TEXT:
            where.append(f"lower({col}) {_OPS[f['op']]} lower(%s)")
            params.append(f["value"])
        else:
            where.append(f"{col} {_OPS[f['op']]} %s")
            number = re.search(r"-?\d+(?:\.\d+)?", f["value"].replace(",", ""))
            if not number:
                raise ValueError(f"{f['field']} needs a number, got {f['value']!r}")
            params.append(float(number.group()))
    limit = max(1, min(int(spec.get("limit") or 10), cap))
    direction = "asc" if spec.get("order_dir") == "asc" else "desc"
    if spec["mode"] == "rows":
        order = d if spec.get("order_by") in {None, "", "date"} else fields.get(spec["order_by"], d)
        sql = (f"select {', '.join(table['rows'])} from {table['from']} where {' and '.join(where)} "
               f"and {order} is not null order by {order} {direction} limit {limit}")
        return sql, params
    groups, selects = [], []
    for g in spec.get("group_by") or []:
        if g == "place" and labelled:
            expr = "(case " + " ".join(f"when {clause} then %s" for _, clause, _ in labelled) + " end)"
            group_params = [v for label, _, values in labelled for v in [*values, label]]
            selects.append((f"{expr} as place", group_params))
            groups.append(expr)
            continue
        expr = _PERIODS[g].format(d=d) if g in _PERIODS else fields.get(g)
        if expr:
            selects.append((f"{expr} as {g}", []))
            groups.append(expr)
    metrics = []
    for i, m in enumerate(spec.get("metrics") or [{"fn": "count", "field": "none"}], 1):
        col = fields.get(m["field"])
        if m["fn"] != "count" and col is None:
            continue
        metrics.append(f"round(({_FNS[m['fn']].format(x=col)})::numeric, 1) as metric_{i}_{m['fn']}_{m['field']}")
    head_params = [p for _, ps in selects for p in ps]
    # Grouped expressions repeat their bound values in GROUP BY.
    sql = (f"select {', '.join([s for s, _ in selects] + metrics)} from {table['from']} where {' and '.join(where)}"
           + (f" group by {', '.join(str(i) for i in range(1, len(groups) + 1))}" if groups else ""))
    order = spec.get("order_by") or ""
    # "metric_1" or the result column "metric_1_count_none" both mean the first metric.
    m = re.fullmatch(r"metric_(\d+)(?:_[a-z_]+)?", order)
    if m and int(m.group(1)) <= len(metrics):
        sql += f" order by {len(selects) + int(m.group(1))} {direction} nulls last"
    elif (period := _comparison_period(spec)) and len(groups) == 2:
        pos = spec["group_by"].index(period) + 1
        sql += f" order by {pos}, {3 - pos}"
        limit = _SERIES_CAP + 1  # Sentinel for oversized comparisons, never silently report a prefix.
    elif any(g in _PERIODS for g in spec.get("group_by") or []):
        sql += " order by 1"
    elif groups and metrics:  # never cut groups in arbitrary order: largest first metric first
        sql += f" order by {len(selects) + 1} {direction} nulls last"
    return sql + f" limit {limit if groups else 1}", head_params + params


_WORDS = {"eq": "is", "ne": "is not", "gt": "above", "gte": "at least", "lt": "below", "lte": "at most", "in": "in"}


def describe(spec: dict, today: date) -> str:
    """Deterministic plain statement of the scope applied, for the writer and the reader."""
    start = date.fromisoformat(spec.get("date_from") or (today - timedelta(days=365)).isoformat())
    end = date.fromisoformat(min(spec.get("date_to") or "9999", (today + timedelta(days=1)).isoformat())) - timedelta(days=1)
    period = (f"all recorded years, up to {end.day} {end:%b %Y}" if start <= ALL_TIME_START else
              f"{start.day} {start:%b %Y} to {end.day} {end:%b %Y}" + ("" if spec.get("date_from") else " (last 12 months)"))
    bits = ["registered sales (DLD)" if spec["table"] == "sales" else "registered rent contracts (Ejari)",
            ", ".join(spec.get("places") or []) or "all Dubai",
            period]
    bits += [f"{f['field'].replace('_', ' ')} {_WORDS[f['op']]} {'studio' if f['field'] == 'bedrooms' and f['value'] == '0' else f['value']}"
             for f in spec.get("filters") or []]
    return "; ".join(bits)


WRITE_PROMPT = """You are ACOT, a Dubai property assistant. Answer the question from the query result below only.
- First sentence answers the question directly with the key figure(s), naming the place and period. Then one short \
"Scope:" line restating the scope below in plain words (keep its dates and values).
- {presentation} AED with thousands separators; round psf to whole AED; dates as given.
- Use only numbers in the result. Do not add causes, forecasts or advice. If the result is empty, say no records \
matched that scope and name the scope.
- Sales are DLD-registered transactions; rents are registered Ejari contracts. A Villa filter asked as townhouses: say "villa/townhouse (DLD registers townhouses as villas)". Gross yield is median rent per sq ft \
divided by median price per sq ft, ready homes only, with part-share sales left out. typical_price and typical_annual_rent are context only: do not divide them. Say it is gross (before costs) when giving a yield. Under 170 words.

Question: {question}
Scope: {scope}
Result ({count}): {rows}"""


# A sale smaller than this share of the normal full size is a part-share transfer, not a whole home.
_FULL_SIZE_SHARE = 0.75
_SALE_PSF = "coalesce(price_per_sqft, sale_price / nullif(procedure_area_sqft, 0))"
_RENT_PSF = "coalesce(nullif(rent_per_sqft, 0), annual_amount / nullif(actual_area_sqft, 0))"


def yield_from_rates(rent_psf, price_psf):
    """Gross yield is the yearly rent rate divided by the sale rate, so size cancels out."""
    rent_psf, price_psf = float(rent_psf or 0), float(price_psf or 0)
    if rent_psf <= 0 or price_psf <= 0:
        return None
    return round(100.0 * rent_psf / price_psf, 2)


def _yield_group_sql(groups: list[str], table: str) -> tuple[list[str], list[str]]:
    """Select and group expressions for one yield row. place and community both mean the master community."""
    columns = {
        "community": "master_project_prop_ai",
        "place": "master_project_prop_ai",
        "project": "project_name_prop_ai",
        "bedrooms": "coalesce(bedrooms, -1)" if table == "rents" else "bedrooms",
        "property_type": "property_type",
    }
    selects, group_sql = [], []
    for name in groups:
        expr = columns[name]
        selects.append(f"{expr} as {name}")
        group_sql.append(expr)
    return selects, group_sql


def _yield_rows(spec: dict, today: date, floor: int = 10, *, screen_bedrooms=False) -> tuple[list[dict], str]:
    """Gross yield = median rent per sq ft / median price per sq ft.

    Ready homes only, same property type, part-share sales left out. An area row needs more than one
    project, so one building cannot set the area yield. typical_price and typical_annual_rent are shown
    for context; the yield is not those two totals divided.
    """
    start = spec.get("date_from") or (today - timedelta(days=365)).isoformat()
    end = min(spec.get("date_to") or "9999", (today + timedelta(days=1)).isoformat())
    groups = [g for g in spec.get("group_by") or [] if g in {"community", "project", "bedrooms", "property_type", "place"}]
    if not groups:
        groups = ["community"] if not (spec.get("places") or []) else []
    sale_selects, sale_groups = _yield_group_sql(groups, "sales")
    rent_selects, rent_groups = _yield_group_sql(groups, "rents")

    sale_place, sale_place_params, _ = _places_clause(spec.get("places") or [], TABLES["sales"], start, end)
    rent_place, rent_place_params, _ = _places_clause(spec.get("places") or [], TABLES["rents"], start, end)

    type_values, bed_eq, bed_cmp = [], [], []
    for item in spec.get("filters") or []:
        if item.get("field") == "property_type" and item.get("value"):
            type_values.extend(v.strip() for v in str(item["value"]).split(",") if v.strip())
        if item.get("field") == "bedrooms" and str(item.get("value") or "").strip():
            if item.get("op") in {"eq", "in", None}:
                bed_eq.extend(v.strip() for v in str(item["value"]).split(",") if v.strip())
            elif item.get("op") in _OPS:
                number = re.search(r"-?\d+(?:\.\d+)?", str(item["value"]).replace(",", ""))
                if number:
                    bed_cmp.append((item["op"], float(number.group())))
    if not type_values:
        type_values = ["Apartment", "Villa"]
    type_keys = [v.lower() for v in type_values]

    sale_where = [CLEAN_SALE, "development_status = 'Existing'",
                  "instance_date >= %s::date", "instance_date < %s::date",
                  "procedure_area_sqft > 0", f"{_SALE_PSF} > 0",
                  "nullif(btrim(coalesce(project_name_prop_ai, master_project_prop_ai)), '') is not null",
                  "(lower(btrim(property_type)) = any(%s)"
                  " or (lower(btrim(coalesce(property_sub_type_en, ''))) = 'flat' and 'apartment' = any(%s))"
                  " or (lower(btrim(coalesce(property_sub_type_en, ''))) = 'villa' and 'villa' = any(%s)))"]
    sale_params: list = [start, end, type_keys, type_keys, type_keys]
    if sale_place:
        sale_where.append(sale_place)
        sale_params += sale_place_params
    if bed_eq:
        sale_where.append("bedrooms::text = any(%s)")
        sale_params.append(bed_eq)
    for op, number in bed_cmp:
        sale_where.append(f"bedrooms {_OPS[op]} %s")
        sale_params.append(number)

    rent_where = ["deleted_at is null", "annual_amount > 0",
                  "lower(coalesce(outlier_flag, '')) not in ('1', 'true')",
                  "contract_start_date >= %s::date", "contract_start_date < %s::date",
                  "contract_months between 11 and 13", "units_in_contract = 1",
                  f"{_RENT_PSF} > 0",
                  "nullif(btrim(coalesce(project_name_prop_ai, master_project_prop_ai)), '') is not null",
                  "lower(btrim(property_type)) = any(%s)"]
    rent_params: list = [start, end, type_keys]
    if rent_place:
        rent_where.append(rent_place)
        rent_params += rent_place_params
    if bed_eq:
        rent_where.append("bedrooms::text = any(%s)")
        rent_params.append(bed_eq)
    for op, number in bed_cmp:
        rent_where.append(f"bedrooms {_OPS[op]} %s")
        rent_params.append(number)

    budget = [f for f in spec.get("filters") or [] if f["field"] == "price" and f["op"] in {"lt", "lte"}]
    cell_mode = screen_bedrooms or bool(budget)
    query_groups = list(groups)
    if cell_mode:
        query_groups += [g for g in ("bedrooms", "property_type") if g not in query_groups]
    sale_selects, sale_groups = _yield_group_sql(query_groups, "sales")
    rent_selects, rent_groups = _yield_group_sql(query_groups, "rents")
    sale_cols = (", " + ", ".join(sale_selects)) if sale_selects else ""
    rent_cols = (", " + ", ".join(rent_selects)) if rent_selects else ""
    join_on = " and ".join(f"s.{g} is not distinct from r.{g}" for g in query_groups) if query_groups else "true"
    named = [p for p in (spec.get("places") or []) if str(p).strip().lower() not in {"dubai", "uae", "all dubai"}]
    area_row = (not named) and "project" not in groups and (not groups or any(g in {"community", "place"} for g in groups))
    project_floor = "and s.projects >= 2 and r.projects >= 2" if area_row and not cell_mode else ""

    sql = f"""
        with sale_rows as (
            select master_project_prop_ai,
                   coalesce(nullif(btrim(project_name_prop_ai), ''), master_project_prop_ai) as project_name_prop_ai,
                   coalesce(bedrooms, -1) as bedrooms, property_type,
                   sale_price, procedure_area_sqft, {_SALE_PSF} as price_psf
            from propai_sales
            where {' and '.join(sale_where)}
        ), size_ref as (
            select project_name_prop_ai, bedrooms, property_type,
                   percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size,
                   count(*) as n
            from sale_rows
            group by 1, 2, 3
        ), community_ref as (
            select master_project_prop_ai, bedrooms, property_type,
                   percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size,
                   count(*) as n
            from sale_rows
            group by 1, 2, 3
        ), full_sales as (
            select s.*
            from sale_rows s
            join size_ref z using (project_name_prop_ai, bedrooms, property_type)
            left join community_ref c using (master_project_prop_ai, bedrooms, property_type)
            where s.procedure_area_sqft >= {_FULL_SIZE_SHARE} * coalesce(
                case when z.n >= 5 then z.typical_size end,
                case when c.n >= 5 then c.typical_size end,
                s.procedure_area_sqft)
        ), sales as (
            select count(*)::int as sales,
                   count(distinct project_name_prop_ai)::int as projects,
                   percentile_cont(0.5) within group (order by sale_price) as price,
                   percentile_cont(0.5) within group (order by price_psf) as price_psf
                   {sale_cols}
            from full_sales
            {('group by ' + ', '.join(sale_groups)) if sale_groups else ''}
            having count(*) >= %s
        ), rents as (
            select count(*)::int as rents,
                   count(distinct project_name_prop_ai)::int as projects,
                   percentile_cont(0.5) within group (order by annual_amount) as rent,
                   percentile_cont(0.5) within group (order by {_RENT_PSF}) as rent_psf
                   {rent_cols}
            from propai_rents
            where {' and '.join(rent_where)}
            {('group by ' + ', '.join(rent_groups)) if rent_groups else ''}
            having count(*) >= %s
        )
        select s.sales, r.rents, s.projects,
               round(s.price)::bigint as typical_price,
               round(r.rent)::bigint as typical_annual_rent,
               round(s.price_psf::numeric, 1) as price_per_sqft,
               round(r.rent_psf::numeric, 1) as rent_per_sqft,
               round((100.0 * r.rent_psf / s.price_psf)::numeric, 2) as gross_yield_pct
               {''.join(', s.' + g for g in query_groups)}
        from sales s
        join rents r on {join_on}
        where s.price_psf > 0 and r.rent_psf > 0 {project_floor}
        order by gross_yield_pct {'asc' if spec.get('order_dir') == 'asc' else 'desc'}
        limit %s
    """
    limit = max(1, min(int(spec.get("limit") or 10), 25))
    fetch_limit = 5000 if cell_mode else limit
    params = tuple([*sale_params, floor, *rent_params, floor, fetch_limit])

    def within_budget(price):
        for item in budget:
            cap = float(re.sub(r"[^0-9.]", "", item["value"]) or 0)
            if price > cap or (item["op"] == "lt" and price == cap):
                return False
        return True

    method = ("median rent per sq ft / median price per sq ft; ready homes; "
              "part-share sales left out")
    fetched = list(fetch(sql, params))
    if cell_mode:
        totals = {}
        for raw in fetched:
            price = float(raw.get("typical_price") or 0)
            rent = float(raw.get("typical_annual_rent") or 0)
            yielded = raw.get("gross_yield_pct")
            sales_n, rents_n = int(raw.get("sales") or 0), int(raw.get("rents") or 0)
            if yielded is None or price <= 0 or sales_n < floor or rents_n < floor:
                continue
            if screen_bedrooms and (not str(raw.get("community") or "").strip()
                                    or raw.get("bedrooms") in (None, -1)):
                continue
            if not within_budget(price):
                continue
            key = tuple(raw.get(g) for g in groups)
            total = totals.setdefault(key, {**{g: raw.get(g) for g in groups}, "w": 0, "y": 0.0,
                                            "p": 0.0, "r": 0.0, "sales": 0, "rents": 0, "projects": 0,
                                            "price_psf": 0.0, "rent_psf": 0.0})
            total["w"] += sales_n
            total["sales"] += sales_n
            total["rents"] += rents_n
            total["y"] += sales_n * float(yielded)
            total["p"] += sales_n * price
            total["r"] += sales_n * rent
            total["price_psf"] += sales_n * float(raw.get("price_per_sqft") or 0)
            total["rent_psf"] += sales_n * float(raw.get("rent_per_sqft") or 0)
            total["projects"] = max(total["projects"], int(raw.get("projects") or 0))
        rows = []
        for total in totals.values():
            if total["w"] < (20 if floor >= 10 else floor):
                continue
            if area_row and total["projects"] < 2:
                continue
            if not within_budget(total["p"] / total["w"]):
                continue
            row = {**{g: total[g] for g in groups},
                   "gross_yield_pct": round(total["y"] / total["w"], 2),
                   "typical_price": round(total["p"] / total["w"]),
                   "typical_annual_rent": round(total["r"] / total["w"]),
                   "price_per_sqft": round(total["price_psf"] / total["w"], 1),
                   "rent_per_sqft": round(total["rent_psf"] / total["w"], 1),
                   "sales": total["sales"], "rents": total["rents"], "projects": total["projects"],
                   "yield_method": method}
            if floor < 10:
                row["small_sample"] = "fewer than 10 sales or rents behind this figure: indicative only"
            rows.append(row)
        rows.sort(key=lambda r: r["gross_yield_pct"], reverse=spec.get("order_dir") != "asc")
        return rows[:limit], sql

    rows = []
    for raw in fetched:
        price = float(raw.get("typical_price") or 0)
        if raw.get("gross_yield_pct") is None or not within_budget(price):
            continue
        row = {k: raw.get(k) for k in (*groups, "gross_yield_pct", "typical_price", "typical_annual_rent",
                                       "price_per_sqft", "rent_per_sqft", "sales", "rents", "projects")}
        row["yield_method"] = method
        if floor < 10:
            row["small_sample"] = "fewer than 10 sales or rents behind this figure: indicative only"
        rows.append(row)
    return rows, sql


def _with_other_table(spec: dict, today: date, rows: list[dict], sql: str) -> tuple[list[dict], str]:
    """A spec has one table, but "compare sales and rents" asks for metrics from both: compile_spec drops
    the other table's metrics, so query them there with the same places, period and groups, and merge."""
    other = "rents" if spec["table"] == "sales" else "sales"
    own, theirs = TABLES[spec["table"]]["fields"], TABLES[other]["fields"]
    extra = [m for m in spec.get("metrics") or [] if m["field"] not in own and m["field"] in theirs]
    if not extra:
        return rows, sql
    o_sql, o_params = compile_spec({**spec, "table": other, "metrics": [*extra, {"fn": "count", "field": "none"}],
                                    "filters": [f for f in spec.get("filters") or [] if f["field"] in theirs]}, today)
    o_rows = fetch(o_sql, o_params)
    rename = lambda row, table: {(f"metric_0_{table}_records" if k.endswith("_count_none") else k): v for k, v in row.items()}
    groups = [g for g in spec.get("group_by") or [] if g in _PERIODS or g == "place" or g in own and g in theirs]
    key = lambda row: tuple(str(row.get(g)).lower() for g in groups)
    merged = {key(r): rename(r, spec["table"]) for r in rows}
    for r in o_rows:
        merged.setdefault(key(r), {g: r.get(g) for g in groups}).update(
            {k: v for k, v in rename(r, other).items() if k not in groups})
    return list(merged.values()), f"{sql} || {o_sql}"


def _timeline_table(rows: list[dict], period: str, group: str) -> str:
    """Render every retrieved period once. A missing cell is not a zero observation."""
    places = list(dict.fromkeys(row[group] for row in rows))
    metrics = list(dict.fromkeys(k for row in rows for k in row if k not in (period, group)))
    values = {(r[period], r[group]): r for r in rows}
    units = {"price": "AED", "annual_rent": "AED/year", "price_per_sqft": "AED/sq ft",
             "rent_per_sqft": "AED/sq ft", "size_sqft": "sq ft"}
    labels = []
    for metric in metrics:
        unit = units.get(metric.partition("_")[2])
        labels.append(metric.replace("_", " ") + (f" ({unit})" if unit else ""))
    columns = [str(p).replace("|", r"\|").replace("\n", " ") for p in places]
    lines = [f"| {period.title()} | " + " | ".join(columns) + " |",
             "| --- |" + " ---: |" * len(places)]
    for date_key in sorted({r[period] for r in rows}):
        cells = []
        for place in places:
            record = values.get((date_key, place), {})
            cells.append(" / ".join("—" if record.get(m) is None else f"{record[m]:,}".removesuffix(".0")
                                    for m in metrics))
        stamp = str(date_key)
        if period == "month":
            stamp = date.fromisoformat(stamp).strftime("%b %Y")
        lines.append(f"| {stamp} | " + " | ".join(cells) + " |")
    if any("—" in line for line in lines):
        lines.extend(["", "A dash means no matching figure was available."])
    return "**" + " / ".join(labels) + "**\n\n" + "\n".join(lines)


_MIN_MEDIAN = 5  # a median of fewer records is not published


def _report_sections(spec: dict, today: date, averages=()) -> dict:
    """Every section of a sales or rent report for one scope, straight from SQL. `averages` names fields whose
    arithmetic mean every section also carries."""
    from concurrent.futures import ThreadPoolExecutor

    sales = spec["table"] == "sales"
    money, unit = ("price", "price_per_sqft") if sales else ("annual_rent", "rent_per_sqft")
    m = lambda fn, field="none": {"fn": fn, "field": field}
    base = {**spec, "mode": "aggregate", "order_by": "metric_1", "order_dir": "desc"}
    queries = {
        "totals": {**base, "group_by": [], "metrics": [m("count"), m("sum", money), m("median", money), m("median", unit)]},
        "by_property_type": {**base, "group_by": ["property_type"], "limit": 12,
                             "metrics": [m("count"), m("median", money), m("median", unit)]},
        ("by_status" if sales else "by_contract_type"): {**base, "group_by": ["status" if sales else "contract_type"],
                                                         "limit": 5, "metrics": [m("count"), m("median", money)]},
        "by_bedrooms": {**base, "group_by": ["bedrooms"], "limit": 12, "metrics": [m("count"), m("median", money)]},
        "top_buildings": {**base, "group_by": ["building"], "limit": 13, "metrics": [m("count"), m("median", money)]},
    }
    if sales:
        queries["by_mortgage"] = {**base, "group_by": ["mortgage"], "limit": 3, "metrics": [m("count"), m("median", money)]}
    if averages:
        for name, query in queries.items():
            have = {(x["fn"], x["field"]) for x in query["metrics"]}
            wanted = ([("median", unit)] if name == "by_bedrooms" else []) \
                + [(fn, f) for f in averages for fn in ("median", "avg")]
            query["metrics"] = query["metrics"] + [m(fn, f) for fn, f in dict.fromkeys(wanted) if (fn, f) not in have]
    compile_spec(queries["totals"], today)  # resolve the place names once, before the parallel queries
    with ThreadPoolExecutor(len(queries)) as pool:
        futures = {name: pool.submit(lambda q: fetch(*compile_spec(q, today)), q) for name, q in queries.items()}
        sections = {name: future.result() for name, future in futures.items()}
    if sales:
        from app.listings.tools import latest_sale_date

        sections["data_through"] = [{"latest_registered_sale": latest_sale_date()}]
    # The answer check sees at most 12 rows per evidence section: show no row it cannot verify.
    sections["top_buildings"] = [r for r in sections["top_buildings"] if r.get("building")][:12]
    from decimal import ROUND_HALF_UP, Decimal

    for name, rows in sections.items():
        for row in rows:
            for key, value in row.items():  # whole AED, rounded once, so evidence and report show the same figure
                if averages and "_avg_" in key and key.endswith("per_sqft"):
                    continue  # a requested mean rate keeps its one decimal
                if key.startswith("metric_") and value is not None:
                    row[key] = int(Decimal(str(value)).quantize(Decimal(1), rounding=ROUND_HALF_UP))
            if "metric_1_count_none" in row and row["metric_1_count_none"] < _MIN_MEDIAN:  # hide medians of tiny groups
                for key in [k for k in row if "_median_" in k]:
                    row[key] = None
    sections["method"] = [{"note": f"Medians of groups with fewer than {_MIN_MEDIAN} records are withheld (shown as "
                                   "'not published'). Amounts are rounded half-up to whole AED. Counts are registered "
                                   "transactions." + (" Off-plan/ready is the DLD registration status (development_status)."
                                                      if sales else " Rents are Ejari-registered contracts.")}]
    return sections


def _aed(value, short=False) -> str:
    if value is None:
        return "not published"
    value = float(value)
    return f"AED {value / 1e6:,.2f}M" if short and value >= 1e6 else f"AED {int(value):,}"


def _render_report(spec: dict, sections: dict, today: date) -> str:
    sales = spec["table"] == "sales"
    money, unit = ("price", "price_per_sqft") if sales else ("annual_rent", "rent_per_sqft")
    noun = "sales" if sales else "rent contracts"
    total = sections["totals"][0] if sections["totals"] else {}
    count = int(total.get("metric_1_count_none") or 0)
    place = ", ".join(spec.get("places") or []) or "Dubai"
    lines = [f"## {place} registered {noun} report", f"Scope: {describe(spec, today)}", ""]
    if not count:
        return "\n".join(lines + [f"No registered {noun} matched this scope."])
    lines += ["| Total " + noun + " | Total value | Median " + ("price" if sales else "annual rent") + " | Median per sq ft |",
              "|---:|---:|---:|---:|",
              f"| {count:,} | {_aed(total.get(f'metric_2_sum_{money}'), True)} | {_aed(total.get(f'metric_3_median_{money}'))} "
              f"| {_aed(total.get(f'metric_4_median_{unit}'))} |", ""]
    share = lambda n: f"{n / count * 100:.1f}%"

    def table(title, rows, label, name_of, with_median=True, with_unit=False):
        if not rows:
            return
        head = f"| {label} | {noun.capitalize()} | Share |" + (" Median |" if with_median else "") + (" Median per sq ft |" if with_unit else "")
        lines.extend([f"### {title}", head, "|---|---:|---:|" + ("---:|" if with_median else "") + ("---:|" if with_unit else "")])
        for r in rows:
            n = int(r.get("metric_1_count_none") or 0)
            cells = [name_of(r), f"{n:,}", share(n)]
            if with_median:
                cells.append(_aed(r.get(f"metric_2_median_{money}")))
            if with_unit:
                cells.append(_aed(r.get(f"metric_3_median_{unit}")))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # DLD names carry stray "?" where a dash was lost ("AZIZI VENICE 13 ? BUILDING B").
    title = lambda v: re.sub(r"\s\?\s", " - ", str(v)).title() if v not in (None, "") else "Not recorded"
    table("By property type", sections["by_property_type"], "Property type", lambda r: title(r.get("property_type")), True, True)
    if sales:
        table("Off-plan vs ready", sections["by_status"], "DLD status",
              lambda r: {"Off-Plan": "Off-plan", "Existing": "Ready (existing)"}.get(r.get("status"), title(r.get("status"))))
        table("Mortgage recorded", sections["by_mortgage"], "Financing",
              lambda r: {"Yes": "Mortgage recorded", "No": "No mortgage recorded"}.get(r.get("mortgage"), "Not recorded"))
    else:
        table("New vs renewed contracts", sections["by_contract_type"], "Contract", lambda r: title(r.get("contract_type")))
    beds = sorted(sections["by_bedrooms"], key=lambda r: (r.get("bedrooms") is None, r.get("bedrooms") or 0))
    table("By bedrooms", beds, "Bedrooms", lambda r: "Not recorded" if r.get("bedrooms") is None
          else "Studio" if int(r["bedrooms"]) == 0 else f"{int(r['bedrooms'])} bedroom")
    table("Most active buildings", [r for r in sections["top_buildings"] if r.get("building")], "Building", lambda r: title(r.get("building")))
    latest = (sections.get("data_through") or [{}])[0].get("latest_registered_sale")
    lines.append(("Source: Dubai Land Department registered sales. Counts are registered transactions, not unique "
                  "properties or listings; off-plan/ready is the DLD registration status." if sales else
                  "Source: Ejari-registered rent contracts (Dubai Land Department). Counts are contracts, not unique units.")
                 + f" Medians of fewer than {_MIN_MEDIAN} records are not published."
                 + (f" Latest registered sale on record: {latest}." if latest else ""))
    return "\n".join(lines)


OBSERVE_PROMPT = """From these DLD report figures only, write "**Key observations**" and exactly three short bullets \
(one line each) about what stands out: concentration, off-plan vs ready, unit mix, price levels. Quote figures exactly \
as given (shares as %). No causes, forecasts or advice.

Report:
{report}"""


def _search_context(search: dict | None) -> str:
    """The user's current search (shared search state), so a follow-up keeps its filters in the spec."""
    keep = {k: v for k, v in (search or {}).items() if k != "shown_projects" and v not in (None, "", [])}
    if not keep:
        return ""
    return ("\nCurrent search in this conversation (keep each of these filters unless the question changes or drops it; "
            "a new place replaces only the place): " + json.dumps(keep, default=str) + "\n")


async def answer(question: str, structured, generate, today: date | None = None, *, search: dict | None = None) -> str | None:
    """A written answer from DLD records, or None when the question is not a records question or fails."""
    today = today or date.today()
    try:
        last12_from = (today.replace(year=today.year - 1) if not (today.month == 2 and today.day == 29)
                       else today.replace(year=today.year - 1, day=28)).isoformat()
        prompt = SPEC_PROMPT.format(today=today.isoformat(), last12_from=last12_from, question=question) + _search_context(search)
        spec = json.loads(await structured(prompt, spec_schema()))
        if spec.get("answerable") is False:
            return None
        if spec.get("answerable") is not True:
            raise ValueError("Missing or invalid DLD answerability decision")
        from app.core.progress import report

        report("fetching", f"Querying {describe(spec, today)}")
        if spec["mode"] == "report":
            sections = await asyncio.to_thread(_report_sections, spec, today)
            text = _render_report(spec, sections, today)
            record_evidence("dld_report", {"question": question, "scope": describe(spec, today), "sections": {
                name: [{k: (float(v) if hasattr(v, "as_integer_ratio") and not isinstance(v, (int, float)) else v)
                        for k, v in row.items()} for row in rows] for name, rows in sections.items()}})
            report("writing", "Report built from DLD records; summarising")
            if sections["totals"] and sections["totals"][0].get("metric_1_count_none"):
                notes = (await generate(OBSERVE_PROMPT.format(report=text), max_output_tokens=300) or "").strip()
                if notes:
                    head, _, rest = text.partition("\n\n")
                    first_table_end = rest.find("\n\n") + 2
                    text = head + "\n\n" + rest[:first_table_end] + notes + "\n\n" + rest[first_table_end:]
            return text
        if spec["mode"] == "yield":
            rows, sql = await asyncio.to_thread(_yield_rows, spec, today)
            if not rows and spec.get("places"):  # one named project rarely has 10 sales of a type: say so, don't refuse
                rows, sql = await asyncio.to_thread(_yield_rows, spec, today, 3)
        else:
            sql, params = compile_spec(spec, today)
            rows = await asyncio.to_thread(fetch, sql, params)
            if spec["mode"] == "aggregate":
                rows, sql = await asyncio.to_thread(_with_other_table, spec, today, rows, sql)
        total = None
        if spec["mode"] == "rows":  # a list shows the latest few; say how many match in all
            count_sql, count_params = compile_spec({**spec, "mode": "aggregate", "group_by": [],
                                                    "metrics": [{"fn": "count", "field": "none"}]}, today)
            total = int((await asyncio.to_thread(fetch, count_sql, count_params))[0]["metric_1_count_none"])
    except Exception:
        # Distinguish a failed request from an explicit decision that this is outside the registers.
        record_evidence("dld_query_error", {"failed": True})
        _LOG.warning("DLD query failed for %r", question, exc_info=True)
        return None
    rows = [{re.sub(r"_none$", "", re.sub(r"^metric_\d+_", "", k)):
             v for k, v in row.items()} for row in rows]  # "metric_1_count_none" -> "count", "..._median_price" -> "median_price"
    rows = [{k: (v.isoformat() if hasattr(v, "isoformat") else float(v) if hasattr(v, "as_integer_ratio") and not isinstance(v, (int, float)) else v)
             for k, v in r.items()} for r in rows]
    scope = describe(spec, today)
    period = _comparison_period(spec)
    if period and len(rows) > _SERIES_CAP:
        record_evidence("dld_query", {"scope": scope, "spec": spec, "truncated": True, "rows": []})
        return "This comparison spans too many periods to show in full. Please choose fewer places or a shorter period."
    evidence_rows = rows if period else rows[:25]
    timeline = {}
    if period and len(rows) > 12:
        # The existing judge samples long lists. Group the aggregate evidence by
        # calendar bucket so that later periods remain visible within its budget.
        fields = list(dict.fromkeys(k for row in rows for k in row if k != period))
        buckets = {}
        for row in rows:
            buckets.setdefault(str(row[period]), []).append([row.get(k) for k in fields])
        timeline = {"period_columns": fields, "period_values": buckets}
    record_evidence("dld_query", {"question": question, "scope": scope, "spec": spec, **timeline, "definitions": (
        "Source: Dubai Land Department (DLD) registers. Each sales row is one registered sale of one unit (count = units "
        "sold). DLD has no townhouse type: townhouses are registered as Villa, so a townhouse question uses Villa. "
        "Sales exclude records DLD flags as outliers, sales under AED 100,000, and non-land sales under AED 150 per sq ft "
        "(likely data errors), so a highest/lowest figure is among these cleaned records: say so. "
        "Each rents row is one Ejari-registered rent contract. Gross yield = median rent per sq ft / median sale "
        "price per sq ft, ready homes only, before costs. Part-share sales, whose sold size is below 75% of the "
        "normal full size for that project, type and bedrooms, are left out. typical_price and typical_annual_rent "
        "are shown for context, so typical_annual_rent / typical_price is not the yield."), "sql": " ".join(sql.split()),
                                  "rows_returned": len(rows), "total_matching_records": total,
                                  "rows": evidence_rows})
    _LOG.info("dld_query spec=%s rows=%d first=%s", json.dumps(spec)[:600], len(rows), json.dumps(rows[:2], default=str)[:300])
    report("writing", f"Found {total:,} matching records; writing the answer" if total is not None
           else "Calculated from the DLD records; writing the answer")
    if spec["mode"] != "rows":
        shown = f"{len(rows)} result rows, all shown; they are totals, not individual records, so never call them latest"
    else:
        by_date = spec.get("order_by") in ("", "date", None) and spec.get("order_dir", "desc") == "desc"
        label = f"latest {len(rows)}" if by_date else \
            f"top {len(rows)} sorted by {spec['order_by']} {'highest' if spec.get('order_dir') == 'desc' else 'lowest'} first"
        shown = f"{len(rows)} records shown of {total:,} matching in total; describe them as the {label}, " \
                "and give the total"
    presentation = "Several rows: a short markdown table."
    if period:
        from app.answers.public_language import wants_one_sentence

        if wants_one_sentence(question):
            period = None
            presentation = "Give the requested one-sentence summary without a table."
    if period and rows:
        presentation = ("A complete table follows automatically. Give a short comparison without a table. "
                        "Mention missing places or partial calendar periods. Never treat gaps as zero.")
    text = await generate(WRITE_PROMPT.format(question=question, scope=scope, count=shown, presentation=presentation,
                                              rows=json.dumps(evidence_rows, default=str)), max_output_tokens=600)
    if period and rows and text and text.strip():
        group = "place" if "place" in spec["group_by"] else "community"
        # The writer can still emit a table. Keep its prose and render the verified rows once.
        prose = re.sub(r"(?m)^[^\n]*\|[^\n]*\n[ \t|:-]*---[ \t|:-]*\n(?:[^\n]*\|[^\n]*(?:\n|$))*", "", text)
        return (prose.strip() + "\n\n" + _timeline_table(rows, period, group)).strip()
    return (text or "").strip() or None
