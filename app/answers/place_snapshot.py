"""Extra verified market facts for one place, so the answer writer can explain a single figure in context.

A count or a median alone is a thin answer. For a turn about ONE resolved place, this reads the same clean
DLD sales the executors use (same place lock, home type, bedrooms and window) and returns a labelled
breakdown: totals, bedroom split, ready/off-plan split, the busiest projects and the previous equal window.
The writer may use these facts; it may not invent others. Read-only; any failure returns None.
"""

from __future__ import annotations

import re

_TYPES = {"apartment": "apartment", "apartments": "apartment", "flat": "apartment", "flats": "apartment",
          "villa": "villa", "villas": "villa", "townhouse": "townhouse", "townhouses": "townhouse"}


def scope_of(prepared: dict, question: str) -> dict | None:
    """Place, home type, bedrooms and months of a single-place market turn; None when it is not one."""
    summary = prepared.get("structured_summary") or {}
    if any(summary.get(key) for key in ("projects", "listings", "brokers", "communities")):
        return None  # a result list already carries its own facts
    router = prepared.get("response_judge_router") or {}
    areas = [e.get("name") for e in router.get("entities") or () if isinstance(e, dict) and e.get("kind") == "area"]
    receipts = [r.get("data") or {} for r in ((prepared.get("response_judge_evidence") or {}).get("retrieval_receipts") or ())
                if isinstance(r, dict)]
    if len({str(a).casefold() for a in areas if a}) > 1 or any(len(d.get("areas") or ()) > 1 for d in receipts
                                                                if isinstance(d.get("areas"), list)):
        return None  # comparisons carry both sides already
    place = prepared.get("requested_place") or (areas[0] if areas else None) or next(
        (d.get("place") for d in receipts if isinstance(d.get("place"), str)), None)
    if not place or not isinstance(place, str):
        return None
    kind = next((_TYPES.get(str(e.get("name")).lower()) for e in router.get("entities") or ()
                 if isinstance(e, dict) and e.get("kind") == "property_type"), None)
    kind = kind or next((_TYPES.get(str(d.get("property_type") or "").lower()) for d in receipts if d.get("property_type")), None)
    if not kind:
        found = re.search(r"\b(apartments?|flats?|villas?|townhouses?)\b", question or "", re.I)
        kind = _TYPES.get(found.group(1).lower()) if found else None
    beds = next((d.get("bedrooms") for d in receipts if isinstance(d.get("bedrooms"), (int, float))), None)
    if beds is None:
        found = re.search(r"\b(\d)\s*-?\s*(?:bed|br|bedroom)", question or "", re.I)
        beds = int(found.group(1)) if found else None
    months = next((d.get(k) for d in receipts for k in ("months", "last_months") if isinstance(d.get(k), int)), None)
    count = next((d.get("count") for d in receipts if isinstance(d.get("count"), int)), None)
    # The answer's own window when a receipt states it ("sales_scope": date_from / date_to, end exclusive).
    window = next((d.get("sales_scope") for d in receipts if isinstance(d.get("sales_scope"), dict)
                   and d["sales_scope"].get("date_from") and d["sales_scope"].get("date_to")), None)
    return {"place": place.strip(), "type": kind, "bedrooms": beds, "months": months if months and 1 <= months <= 36 else 12,
            "count": count, "date_from": str(window["date_from"])[:10] if window else None,
            "date_to": str(window["date_to"])[:10] if window else None}


def _type_sql(kind: str | None) -> str | None:
    from app.retrieval import propai_catalog as catalog

    return {"apartment": "property_sub_type_en = 'Flat'", "villa": catalog.VILLA_SALE_SQL,
            "townhouse": catalog.townhouse_sale_sql("propai_sales")}.get(kind or "")


def fetch_snapshot(scope: dict) -> dict | None:
    from app.database.postgres import CLEAN_SALE, fetch
    from app.retrieval import propai_catalog as catalog

    resolved = catalog.exact_catalog_area(scope["place"])
    if not resolved:
        return None
    label, level = resolved
    parts, params = catalog._cohort_sales_scope({}, label, catalog_place_level=level)
    if not parts:
        return None
    where = [CLEAN_SALE, *parts]
    if (type_sql := _type_sql(scope.get("type"))):
        where.append(type_sql)
    if scope.get("bedrooms") is not None:
        where.append("bedrooms = %s")
        params = [*params, int(scope["bedrooms"])]
    months = int(scope["months"])
    if scope.get("date_from") and scope.get("date_to"):
        # Same window as the answer; the previous window has the same length and ends where it starts.
        window_sql = ("instance_date >= %s::date and instance_date < %s::date",
                      "instance_date >= %s::date - (%s::date - %s::date) and instance_date < %s::date")
        now_params = [scope["date_from"], scope["date_to"]]
        span_params = [scope["date_from"], scope["date_to"], scope["date_from"], scope["date_to"]]
    else:
        window_sql = ("instance_date >= current_date - make_interval(months => %s)",
                      "instance_date >= current_date - make_interval(months => %s)")
        now_params, span_params = [months], [months * 2]
    rows = fetch(
        f"""
        with base as (
            select bedrooms, sale_price, price_per_sqft, project_name_prop_ai as project,
                   development_status as status, instance_date,
                   ({window_sql[0]}) as now_window
            from public.propai_sales
            where {' and '.join(where)}
              and {window_sql[1]}
        ), cur as (select * from base where now_window)
        select 'all' as grp, null::text as label, count(*)::int as n,
               percentile_cont(0.5) within group (order by sale_price)::float8 as price,
               percentile_cont(0.5) within group (order by price_per_sqft) filter (where price_per_sqft > 0)::float8 as psf,
               min(instance_date)::text as first_day, max(instance_date)::text as last_day
        from cur
        union all
        select 'previous', null, count(*)::int, percentile_cont(0.5) within group (order by sale_price)::float8,
               percentile_cont(0.5) within group (order by price_per_sqft) filter (where price_per_sqft > 0)::float8,
               min(instance_date)::text, max(instance_date)::text
        from base where not now_window
        union all
        select 'bedrooms', case when bedrooms is null then 'not recorded' when bedrooms = 0 then 'studio'
                                when bedrooms >= 5 then '5+ bed' else bedrooms::int::text || ' bed' end,
               count(*)::int, percentile_cont(0.5) within group (order by sale_price)::float8, null, null, null
        from cur group by 2
        union all
        select 'status', case when status = 'Off-Plan' then 'off-plan' when status = 'Existing' then 'ready'
                              else coalesce(lower(status), 'not recorded') end,
               count(*)::int, percentile_cont(0.5) within group (order by sale_price)::float8, null, null, null
        from cur group by 2
        union all
        (select 'project', project, count(*)::int, percentile_cont(0.5) within group (order by sale_price)::float8,
                null, null, null
         from cur where coalesce(project, '') <> '' group by project order by count(*) desc, project limit 3)
        """,
        [*now_params, *params, *span_params],
    )
    if not rows:
        return None
    total = next((r for r in rows if r["grp"] == "all"), None)
    if not total or not total["n"]:
        return None
    if scope.get("count") is not None and scope["count"] != total["n"]:
        return None  # not the same cohort as the answer: never show figures that disagree with it
    return {"place": label, "level": level, "type": scope.get("type"), "bedrooms": scope.get("bedrooms"),
            "months": months, "window": bool(scope.get("date_from")), "rows": rows}


def _title(name: str) -> str:
    words = str(name or "").split()
    return " ".join(w.upper() if re.fullmatch(r"(?i)[ivx]+", w) and len(w) <= 4 else w.capitalize() for w in words)


def _sales(n: int) -> str:
    return f"{n:,} sale" + ("" if n == 1 else "s")


def _aed(value) -> str:
    return f"AED {round(value):,}" if value is not None else "not available"


def _pct(new, old) -> str | None:
    if not new or not old:
        return None
    change = (new - old) / old * 100
    return f"{change:+.1f}%"


def render(snapshot: dict) -> str:
    """Plain labelled facts, every figure already rounded the way it may be shown."""
    rows = snapshot["rows"]
    total = next(r for r in rows if r["grp"] == "all")
    prev = next((r for r in rows if r["grp"] == "previous"), None)
    what = {"apartment": "apartments", "villa": "villas", "townhouse": "townhouses"}.get(snapshot.get("type"), "all property types")
    if snapshot.get("bedrooms") is not None:
        what = f"{int(snapshot['bedrooms'])}-bed {what}"
    months = snapshot["months"]
    period = "the same period as the answer" if snapshot.get("window") else f"last {months} months"
    lines = [f"MARKET SNAPSHOT: {_title(snapshot['place'])}, {what}, DLD registered sales, {period} "
             f"({total['first_day']} to {total['last_day']})",
             f"- sales: {total['n']:,}; median price {_aed(total['price'])}"
             + (f"; median AED {round(total['psf']):,} per sq ft" if total.get("psf") else "")]
    beds = sorted((r for r in rows if r["grp"] == "bedrooms" and r["label"] != "not recorded"), key=lambda r: -r["n"])
    if len(beds) > 1:
        lines.append("- by bedrooms: " + "; ".join(f"{r['label']} {_sales(r['n'])} (median {_aed(r['price'])})" for r in beds))
    status = sorted((r for r in rows if r["grp"] == "status"), key=lambda r: -r["n"])
    if len(status) > 1:
        lines.append("- ready vs off-plan: " + "; ".join(f"{r['label']} {_sales(r['n'])} (median {_aed(r['price'])})" for r in status))
    projects = [r for r in rows if r["grp"] == "project"]
    if projects:
        lines.append("- busiest projects: " + "; ".join(f"{_title(r['label'])} {_sales(r['n'])} (median {_aed(r['price'])})"
                                                        for r in projects))
    if prev and prev["n"]:
        line = (f"- the period of the same length just before ({prev['first_day']} to {prev['last_day']}): "
                f"{prev['n']:,} sales; median price {_aed(prev['price'])}")
        if (change := _pct(total["n"], prev["n"])):
            line += f"; change in number of sales {change}"
        if (change := _pct(total["price"], prev["price"])):
            line += f"; change in median price {change}"
        lines.append(line)
    return "\n".join(lines)
