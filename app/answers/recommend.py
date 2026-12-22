"""
Shared project recommendation: score Prop-AI / project rows and format a clear pick.

Used by named compare, which-of-these shortlists, and open invest/buy answers.
Reasons stay positive and cite price, size, sales/transactions, and rentals.
"""
from __future__ import annotations

import re
from datetime import datetime
from math import isfinite
from typing import Any

from app.database.postgres import CLEAN_SALE

_READY = re.compile(r"\b(?:ready|completed|on[\s-]?sale|available)\b", re.I)
_INACTIVE = re.compile(r"\b(?:cancelled|canceled|hold|inactive|sold[\s-]?out)\b", re.I)
_BEDS = re.compile(r"\b(\d+)\s*[- ]?\s*(?:bed(?:room)?s?|br)\b", re.I)

_WHY_LABELS = {
    "lower price": "Attractive price among these options",
    "budget fit": "Close to the budget you gave",
    "more space": "Larger recorded size",
    "more bedrooms": "Wider bedroom range",
    "bedroom fit": "Strong bedroom fit for your request",
    "earlier handover": "Earlier handover timing",
    "latest recorded sale": "Most recent recorded sale among these options",
    "readiness": "Strong readiness / availability status",
    "more recent sales activity": "Strong recent sales and transaction activity",
    "active rental market": "Active rental market for this project",
}

# Recommend quotes the last year of DLD sales, not a 20-year-old completion date.
_RECENT_SALES_INTERVAL = "12 months"
_BUDGET_FLOOR = 0.6
RECOMMEND_POOL = 40
RECOMMEND_SHOW = 6

# Phase 4: goal → factor weights. Higher = more influence on the winner.
# Keys match factor names produced in rank_projects().
_GOAL_WEIGHTS: dict[str, dict[str, float]] = {
    "budget": {
        "budget fit": 4.0,
        "lower price": 3.0,
        "bedroom fit": 1.5,
        "more bedrooms": 1.0,
        "more space": 1.0,
        "readiness": 1.0,
        "earlier handover": 0.8,
        "latest recorded sale": 0.8,
        "more recent sales activity": 0.6,
        "active rental market": 0.4,
    },
    "afford": {
        "budget fit": 4.0,
        "lower price": 3.5,
        "bedroom fit": 1.5,
        "more bedrooms": 1.0,
        "more space": 1.0,
        "readiness": 1.2,
        "earlier handover": 0.8,
        "latest recorded sale": 0.8,
        "more recent sales activity": 0.5,
        "active rental market": 0.4,
    },
    "family": {
        "bedroom fit": 4.0,
        "more bedrooms": 3.0,
        "more space": 3.0,
        "readiness": 2.5,
        "earlier handover": 1.5,
        "budget fit": 2.0,
        "lower price": 1.0,
        "latest recorded sale": 1.0,
        "more recent sales activity": 0.8,
        "active rental market": 0.4,
    },
    "invest": {
        # Market evidence first — handover alone must never win an invest pick.
        "more recent sales activity": 4.5,
        "active rental market": 4.0,
        "latest recorded sale": 2.5,
        "lower price": 2.0,
        "budget fit": 1.5,
        "more space": 1.0,
        "readiness": 0.6,
        "earlier handover": 0.2,
        "bedroom fit": 0.5,
        "more bedrooms": 0.4,
    },
    "ready": {
        "readiness": 4.0,
        "earlier handover": 3.5,
        "latest recorded sale": 2.5,
        "bedroom fit": 1.5,
        "more bedrooms": 1.0,
        "more space": 1.0,
        "budget fit": 1.5,
        "lower price": 1.0,
        "more recent sales activity": 1.0,
        "active rental market": 0.6,
    },
    "compare": {
        "budget fit": 2.0,
        "lower price": 1.5,
        "bedroom fit": 1.5,
        "more bedrooms": 1.2,
        "more space": 1.5,
        "readiness": 1.5,
        "earlier handover": 1.2,
        "latest recorded sale": 1.5,
        "more recent sales activity": 1.5,
        "active rental market": 1.5,
    },
    "open_buy": {
        "budget fit": 3.0,
        "lower price": 1.5,
        "bedroom fit": 1.5,
        "more bedrooms": 1.2,
        "more space": 1.2,
        "readiness": 1.5,
        "earlier handover": 1.0,
        "latest recorded sale": 1.2,
        "more recent sales activity": 1.5,
        "active rental market": 1.2,
    },
}


def _weights_for_goal(goal: str | None) -> dict[str, float]:
    key = (goal or "open_buy").strip().lower()
    if key not in _GOAL_WEIGHTS:
        key = "open_buy"
    return _GOAL_WEIGHTS[key]


def _factor_weight(goal: str | None, factor: str) -> float:
    weights = _weights_for_goal(goal)
    if factor in weights:
        return float(weights[factor])
    # Legacy default: budget fit was triple-weighted when no goal profile hit.
    if factor == "budget fit" and not goal:
        return 3.0
    return 1.0


def wanted_bedrooms(question: str | None) -> int | None:
    match = _BEDS.search(question or "")
    return int(match.group(1)) if match else None


def _num(*values) -> float | None:
    for value in values:
        if value is None or value == "":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number:  # not NaN
            return number
    return None


def _handover_stamp(value) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        # Unix seconds, not a calendar year. Windows rejects out-of-range stamps.
        if number < 0 or number > 4_102_444_800:  # 1970–2100
            return None
        return number
    year = getattr(value, "year", None)
    if year is not None and (year < 1970 or year > 2100):
        return None
    if hasattr(value, "timestamp"):
        try:
            return float(value.timestamp())
        except (OSError, OverflowError, ValueError, TypeError):
            pass
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.year < 1970 or parsed.year > 2100:
            return None
        return parsed.timestamp()
    except (OSError, OverflowError, ValueError, TypeError):
        return None


def _is_future_stamp(stamp: float | None) -> bool:
    if stamp is None:
        return False
    try:
        return datetime.fromtimestamp(stamp) > datetime.now()
    except (OSError, OverflowError, ValueError, TypeError):
        return False


def _month_year(stamp: float | None) -> str | None:
    if stamp is None:
        return None
    try:
        return datetime.fromtimestamp(stamp).strftime("%b %Y")
    except (OSError, OverflowError, ValueError, TypeError):
        return None


def _status_rank(status) -> int | None:
    text = str(status or "").strip()
    if not text:
        return None
    if _INACTIVE.search(text):
        return 0
    if _READY.search(text):
        return 2
    return 1


def features(row: dict) -> dict[str, Any]:
    """Normalize one project/listing-like row for scoring."""
    price = _num(row.get("price"), row.get("price_aed"), row.get("starting_price_aed"))
    if price is not None and price <= 0:
        price = None
    bed_min = _num(row.get("bedroom_min"), row.get("beds"))
    bed_max = _num(row.get("bedroom_max"), bed_min)
    if bed_min is not None and bed_max is not None and bed_min == bed_max:
        beds = bed_min
    elif bed_min is not None and bed_max is not None:
        beds = (bed_min + bed_max) / 2
    else:
        beds = bed_min if bed_min is not None else bed_max
    size = _num(row.get("size"), row.get("size_sqft"), row.get("size_min"))
    size_max = _num(row.get("size_max"))
    if size is None and size_max is not None:
        size = size_max
    elif size is not None and size_max is not None:
        size = (size + size_max) / 2
    return {
        "id": row.get("id"),
        "name": row.get("name") or row.get("title") or "Option",
        "price": price,
        "beds": beds,
        "bed_min": bed_min,
        "bed_max": bed_max,
        "size": size,
        "handover": _handover_stamp(row.get("handover_time") or row.get("handover")),
        "last_sale": _handover_stamp(row.get("last_sold_on") or row.get("last_sale")),
        "status_rank": _status_rank(row.get("project_status") or row.get("status")),
        "sales_count": _num(row.get("sales_count"), row.get("recent_sales_count")),
        "rent_count": (
            _num(row.get("rent_contracts"))
            if row.get("sale_evidence_scoped") and row.get("rent_contracts") is not None
            else _num(row.get("rent_count"), row.get("rental_count"), row.get("rent_contracts"))
        ),
        "median_rent": _num(row.get("median_rent"), row.get("median_annual_rent_aed")),
        "price_kind": row.get("price_kind"),
        "row": row,
    }


def attach_market_activity(projects: list[dict]) -> None:
    """Fill sales and rental activity from Prop-AI when missing. Best-effort."""
    from concurrent.futures import ThreadPoolExecutor

    names = []
    for project in projects:
        name = str(project.get("name") or "").strip()
        if len(name) >= 3:
            names.append(name.upper())
    names = list(dict.fromkeys(names))
    # Recommendation receipts use the scoped lease-row count. Keep ranking on
    # that same figure even when a displayed card still carries a project-wide rent_count.
    for project in projects:
        if project.get("sale_evidence_scoped") and project.get("rent_contracts") is not None:
            project["rent_count"] = int(project["rent_contracts"])
    if not names:
        return
    try:
        from app.database.postgres import fetch
    except Exception:
        return

    need_sales = any(
        project.get("sales_count") is None and project.get("recent_sales_count") is None
        for project in projects
    )
    need_size = any(
        _num(project.get("size"), project.get("size_sqft"), project.get("size_min"), project.get("size_max")) is None
        for project in projects
    )
    need_sold = any(project.get("last_sold_on") is None and project.get("last_sale") is None for project in projects)
    need_rent = any(
        project.get("rent_count") is None and project.get("rental_count") is None
        and project.get("rent_contracts") is None
        for project in projects
    )

    def _sales_rows():
        if not (need_sales or need_size or need_sold):
            return []
        try:
            return fetch(
                f"""
                select upper(project_name_prop_ai) as name,
                       count(*)::int as n,
                       max(instance_date) as last_sale,
                       percentile_cont(0.5) within group (
                           order by procedure_area_sqft
                       ) filter (where procedure_area_sqft > 0) as median_size
                from propai_sales
                where {CLEAN_SALE}
                  and instance_date >= current_date - interval '{_RECENT_SALES_INTERVAL}'
                  and upper(project_name_prop_ai) = any(%s)
                group by 1
                """,
                (names,),
            )
        except Exception:
            return []

    def _rent_rows():
        if not need_rent:
            return []
        try:
            return fetch(
                """
                select upper(project_name_prop_ai) as name,
                       count(*)::int as n,
                       percentile_cont(0.5) within group (order by annual_amount)::bigint as median_rent
                from propai_rents
                where deleted_at is null and annual_amount > 0
                  and contract_start_date >= current_date - interval '18 months'
                  and upper(project_name_prop_ai) = any(%s)
                group by 1
                """,
                (names,),
            )
        except Exception:
            return []

    # Parallel sales + rent aggregates (was sequential ~2× DB RTT).
    if (need_sales or need_size or need_sold) and need_rent:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sales_future = pool.submit(_sales_rows)
            rent_future = pool.submit(_rent_rows)
            rows = sales_future.result() or []
            rents = rent_future.result() or []
    else:
        rows = _sales_rows() or []
        rents = _rent_rows() or []

    if rows:
        by_name = {str(row["name"]): row for row in rows if row.get("name")}
        for project in projects:
            key = str(project.get("name") or "").strip().upper()
            row = by_name.get(key)
            if not row:
                continue
            if project.get("sales_count") is None and project.get("recent_sales_count") is None:
                project["sales_count"] = int(row["n"] or 0)
            if project.get("last_sold_on") is None and project.get("last_sale") is None and row.get("last_sale"):
                project["last_sold_on"] = row["last_sale"]
            if need_size and _num(project.get("size"), project.get("size_sqft"), project.get("size_min")) is None:
                if row.get("median_size"):
                    project["size_sqft"] = int(round(float(row["median_size"])))

    if rents:
        by_rent = {str(row["name"]): row for row in rents if row.get("name")}
        for project in projects:
            key = str(project.get("name") or "").strip().upper()
            row = by_rent.get(key)
            if not row:
                continue
            if project.get("sale_evidence_scoped") and project.get("rent_contracts") is not None:
                continue
            project["rent_count"] = int(row["n"] or 0)
            if row.get("median_rent") is not None:
                project["median_rent"] = int(row["median_rent"])

    for project in projects:
        if project.get("sale_evidence_scoped") and project.get("rent_contracts") is not None:
            project["rent_count"] = int(project["rent_contracts"])


def attach_sale_counts(projects: list[dict]) -> None:
    """Back-compat wrapper."""
    attach_market_activity(projects)


def _rank_key(values: list[float | None], lower_is_better: bool) -> list[float | None]:
    known = [value for value in values if value is not None]
    if len(known) < 2 or len(set(known)) < 2:
        return [None] * len(values)
    ordered = sorted(known, reverse=not lower_is_better)
    points = {value: (len(ordered) - 1 - index) / (len(ordered) - 1) for index, value in enumerate(ordered)}
    return [None if value is None else points[value] for value in values]


def _budget_fit_scores(prices: list[float | None], budget: int | None) -> list[float | None]:
    """1.0 at the budget, 0 at 60% of it, weak above it."""
    if not budget or budget <= 0:
        return [None] * len(prices)
    span = 1.0 - _BUDGET_FLOOR
    scores = []
    for price in prices:
        if price is None or price <= 0:
            scores.append(None)
            continue
        ratio = price / budget
        if ratio <= 1:
            scores.append(max(0.0, min(1.0, (ratio - _BUDGET_FLOOR) / span)))
        else:
            scores.append(max(0.0, 1.0 - (ratio - 1.0) * 2))
    if sum(1 for score in scores if score is not None) < 1:
        return [None] * len(prices)
    return scores


def _bed_fit_scores(items: list[dict], wanted: int | None) -> list[float | None]:
    """Wanted bedroom count inside the project's min–max is a full match."""
    if wanted is None:
        return _rank_key([item.get("beds") for item in items], lower_is_better=False)
    scores = []
    for item in items:
        lo = item.get("bed_min")
        hi = item.get("bed_max")
        if lo is None and hi is None:
            scores.append(None)
            continue
        lo = lo if lo is not None else hi
        hi = hi if hi is not None else lo
        if lo <= wanted <= hi:
            scores.append(1.0)
        else:
            gap = min(abs(wanted - lo), abs(wanted - hi))
            scores.append(max(0.0, 1.0 - gap / max(wanted, 1)))
    known = [score for score in scores if score is not None]
    if len(known) < 2 or len(set(known)) < 2:
        return [None] * len(items)
    return scores


def _factor_phrase(names: list[str] | None) -> str:
    labels = [name for name in (names or []) if name]
    if not labels:
        return "the recorded details"
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def _sale_project_rows(rows: list[dict], place: str, bedrooms: int | None) -> list[dict]:
    """Turn grouped sale rows into project cards, with that bedroom's median price."""
    if not rows:
        return []
    names = [str(row.get("name") or "").strip() for row in rows if row.get("name")]
    catalog: dict[str, dict] = {}
    try:
        from app.database.postgres import fetch
        from app.retrieval.propai_catalog import _agent_id, _handover

        found = fetch(
            """
            select distinct on (upper(name))
                   key, name, developer, area, master_project, offplan_status, end_date
            from propai_projects
            where upper(name) = any(%s)
            order by upper(name), (developer is not null) desc, name
            """,
            ([name.upper() for name in names],),
        )
        catalog = {str(row["name"]).upper(): row for row in found if row.get("name")}
    except Exception:
        _agent_id = None
        _handover = None
    projects = []
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name or row.get("price") is None:
            continue
        source = catalog.get(name.upper()) or {}
        key = source.get("key")
        beds = None if bedrooms is None else int(bedrooms)
        projects.append({
            "id": _agent_id(str(key)) if key and _agent_id else name,
            "key": key,
            "name": source.get("name") or name.title(),
            "developer_name": source.get("developer"),
            "community": source.get("master_project") or source.get("area") or place,
            "sub_community": source.get("area"),
            "city": "Dubai",
            "price": int(round(float(row["price"]))),
            "price_kind": "recent_sale",
            "sale_price_basis": "median recorded transaction price",
            "sales_window": _RECENT_SALES_INTERVAL,
            "bedroom_min": beds,
            "bedroom_max": beds,
            "sales_count": int(row.get("sales") or 0),
            "status": source.get("offplan_status"),
            "project_status": source.get("offplan_status"),
            "handover_time": _handover(source.get("end_date")) if _handover else None,
            "last_sale": row.get("last_sale"),
            "last_sold_on": (
                row["last_sale"].isoformat()[:10]
                if hasattr(row.get("last_sale"), "isoformat")
                else (str(row["last_sale"])[:10] if row.get("last_sale") else None)
            ),
            "source": "propai",
        })
    from app.answers.grounding import ground_project_rows

    return ground_project_rows(projects)


def fetch_recommend_projects(
    place: str,
    bedrooms: int | None = None,
    budget: int | None = None,
    limit: int = RECOMMEND_POOL,
    property_type: str | None = None,
    *,
    by_activity: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Projects with recorded sales for this place and bedroom, near the budget when given.

    The first list is inside about 60–100% of the budget (about 30–50 candidates).
    The second is the closest recorded sales when that band is empty.
    """
    from app.answers.predict import _sales_place_filter
    from app.database.postgres import fetch

    lock, lock_params = _sales_place_filter(place)
    if lock == "false":
        return [], []
    where = [
        CLEAN_SALE,
        f"instance_date >= current_date - interval '{_RECENT_SALES_INTERVAL}'",
        "coalesce(project_name_prop_ai, '') <> ''",
        lock,
    ]
    kind = (property_type or "").strip().lower()
    if kind == "villa":
        where.append("property_type_en = 'Villa'")
    elif kind == "townhouse":
        where.append(
            "("
            "property_type_en ilike 'townhouse%%'"
            " or lower(coalesce(property_sub_type_en, '')) like '%%townhouse%%'"
            ")"
        )
    elif kind == "apartment":
        where.append(
            "("
            "property_type_en = 'Unit' and property_sub_type_en = 'Flat'"
            ")"
        )
    params: list[Any] = list(lock_params)
    if bedrooms is not None:
        where.append("bedrooms between %s - 0.2 and %s + 0.2")
        params.extend([int(bedrooms), int(bedrooms)])
    base = f"""
        select project_name_prop_ai as name,
               count(*)::int as sales,
               percentile_cont(0.5) within group (order by sale_price)::float8 as price,
               max(instance_date) as last_sale
        from public.propai_sales
        where {' and '.join(where)}
        group by 1
    """
    target = int(budget or 0)
    try:
        if budget:
            band = fetch(
                base + """
                having percentile_cont(0.5) within group (order by sale_price) between %s and %s
                order by abs(percentile_cont(0.5) within group (order by sale_price) - %s),
                         max(instance_date) desc nulls last,
                         count(*) desc
                limit %s
                """,
                tuple([*params, int(budget * _BUDGET_FLOOR), int(budget), target, int(limit)]),
            )
            matches = _sale_project_rows(band or [], place, bedrooms)
            if matches:
                return matches, []
        if by_activity and not budget:
            closest = fetch(
                base + " order by sales desc, last_sale desc nulls last, name limit %s",
                (*params, int(limit)),
            )
        else:
            closest = fetch(
                base + """
                order by abs(percentile_cont(0.5) within group (order by sale_price) - %s),
                         max(instance_date) desc nulls last,
                         count(*) desc
                limit %s
                """,
                (*params, target, int(limit)),
            )
    except Exception:
        return [], []
    rows = _sale_project_rows(closest or [], place, bedrooms)
    if budget:
        return [], rows
    return rows, []


def fetch_villa_projects_under_budget(
    budget: int | None = None,
    limit: int = RECOMMEND_SHOW,
    skip_place: str | None = None,
    property_type: str = "villa",
    bedrooms: int | None = None,
) -> list[dict]:
    """Villa / townhouse projects from recorded sales (not catalog-only towers)."""
    from app.database.postgres import fetch

    kind = (property_type or "villa").strip().lower()
    if kind == "townhouse":
        type_sql = (
            "("
            "property_type_en ilike 'townhouse%%'"
            " or lower(coalesce(property_sub_type_en, '')) like '%%townhouse%%'"
            ")"
        )
    else:
        type_sql = "property_type_en = 'Villa'"
    bed_sql = ""
    params: list[Any] = []
    if bedrooms is not None:
        bed_sql = " and bedrooms = %s"
        params.append(int(bedrooms))
    # Require real transaction volume so handover-only catalog rows never win.
    having_parts = ["count(*) >= 3"]
    if budget:
        having_parts.append(
            "percentile_cont(0.5) within group (order by sale_price) "
            "between %s and %s"
        )
        params.extend([int(budget * _BUDGET_FLOOR), int(budget)])
    having = "having " + " and ".join(having_parts)
    params.append(int(limit))
    try:
        rows = fetch(
            f"""
            select project_name_prop_ai as name,
                   count(*)::int as sales,
                   percentile_cont(0.5) within group (order by sale_price)::float8 as price,
                   max(instance_date) as last_sale
            from public.propai_sales
            where {CLEAN_SALE}
              and instance_date >= current_date - interval '{_RECENT_SALES_INTERVAL}'
              and coalesce(project_name_prop_ai, '') <> ''
              and {type_sql}
              {bed_sql}
            group by 1
            {having}
            order by max(instance_date) desc nulls last, count(*) desc
            limit %s
            """,
            tuple(params),
        )
    except Exception:
        return []
    projects = _sale_project_rows(rows or [], "Dubai", bedrooms)
    skip = (skip_place or "").strip().lower()
    if skip:
        projects = [
            row for row in projects
            if skip not in str(row.get("community") or "").lower()
            and skip not in str(row.get("name") or "").lower()
        ]
    return projects


def fetch_studio_projects_under_budget(
    budget: int | None = None,
    limit: int = RECOMMEND_SHOW,
) -> list[dict]:
    """Studio apartment projects backed by recorded sales under a budget."""
    from app.database.postgres import fetch

    params: list[Any] = []
    having_parts = ["count(*) >= 3"]
    if budget:
        having_parts.append(
            "percentile_cont(0.5) within group (order by sale_price) "
            "between %s and %s"
        )
        params.extend([int(budget * _BUDGET_FLOOR), int(budget)])
    having = "having " + " and ".join(having_parts)
    params.append(int(limit))
    try:
        rows = fetch(
            f"""
            select project_name_prop_ai as name,
                   count(*)::int as sales,
                   percentile_cont(0.5) within group (order by sale_price)::float8 as price,
                   max(instance_date) as last_sale
            from public.propai_sales
            where {CLEAN_SALE}
              and instance_date >= current_date - interval '{_RECENT_SALES_INTERVAL}'
              and coalesce(project_name_prop_ai, '') <> ''
              and bedrooms = 0
              and (
                property_type_en ilike '%%apartment%%'
                or property_type_en ilike '%%flat%%'
                or property_type_en ilike '%%unit%%'
                or property_type_en is null
              )
            group by 1
            {having}
            order by max(instance_date) desc nulls last, count(*) desc
            limit %s
            """,
            tuple(params),
        )
    except Exception:
        return []
    return _sale_project_rows(rows or [], "Dubai", 0)


def _why_line(factor: str) -> str:
    return _WHY_LABELS.get(factor, factor.replace("_", " ").capitalize())


def _sort_factors_for_goal(factors: list[str], goal: str | None) -> list[str]:
    """Put the goal's primary factors first in Why / used_factors."""
    return sorted(
        factors,
        key=lambda name: (-_factor_weight(goal, name), name),
    )


_INVEST_EVIDENCE_FACTORS = frozenset({
    "more recent sales activity",
    "active rental market",
    "latest recorded sale",
    "lower price",
    "budget fit",
})


def _has_transaction_evidence(item: dict[str, Any] | None) -> bool:
    """True only with recorded sales or rents — not handover-only catalog rows."""
    item = item or {}
    try:
        if item.get("sales_count") is not None and int(item["sales_count"]) > 0:
            return True
    except (TypeError, ValueError):
        pass
    try:
        if item.get("recent_sales_count") is not None and int(item["recent_sales_count"]) > 0:
            return True
    except (TypeError, ValueError):
        pass
    try:
        if item.get("rent_count") is not None and int(item["rent_count"]) > 0:
            return True
    except (TypeError, ValueError):
        pass
    try:
        if item.get("rent_contracts") is not None and int(item["rent_contracts"]) > 0:
            return True
    except (TypeError, ValueError):
        pass
    if item.get("last_sale") or item.get("last_sold_on"):
        return True
    # Sale-backed price from propai_sales (never catalog starting price alone).
    try:
        if (
            str(item.get("price_kind") or "") == "recent_sale"
            and item.get("price") is not None
            and float(item["price"]) > 0
        ):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _has_market_evidence(item: dict[str, Any] | None) -> bool:
    """True only with recorded sales/rent evidence — never catalog price alone."""
    return _has_transaction_evidence(item)


def evidence_projects(
    projects: list[dict] | None,
    *,
    attach_sales: bool = True,
) -> list[dict]:
    """Keep only rows with recorded sales or rents (market-analyst choke-point)."""
    rows = [project for project in (projects or []) if isinstance(project, dict)]
    if not rows:
        return []
    if attach_sales:
        attach_market_activity(rows)
    return [row for row in rows if _has_transaction_evidence(row)]


def rank_projects(
    projects: list[dict],
    *,
    wanted_beds: int | None = None,
    budget_aed: int | None = None,
    attach_sales: bool = True,
    goal: str | None = None,
    require_evidence: bool = True,
) -> dict[str, Any]:
    """Rank projects with goal-weighted factors (Phase 4).

    Goals: family | budget | afford | invest | ready | compare | open_buy

    By default only transaction-backed rows are ranked — handover-only catalog
    towers never become Acot Recommend winners.
    """
    rows = [project for project in projects if isinstance(project, dict)]
    if attach_sales:
        attach_market_activity(rows)
    if require_evidence:
        rows = [row for row in rows if _has_transaction_evidence(row)]
    items = [features(row) for row in rows]
    for item in items:
        item["wanted_beds"] = wanted_beds
        item["goal"] = goal
    if not items:
        return {
            "ranked": [],
            "can_rank": False,
            "goal": goal,
            "used_factors": [],
            "winner": None,
            "alternatives": [],
            "why": [],
            "notes": [
                "Latest recorded sales and rent activity are thin for these options — "
                "share a community or budget and I will match stronger transaction-backed picks."
            ],
            "recommendation": {
                "name": None,
                "id": None,
                "why": ["Need recorded sales or rent activity before recommending."],
                "notes": [
                    "Latest recorded sales and rent activity are thin for these options — "
                    "share a community or budget and I will match stronger transaction-backed picks."
                ],
            },
        }
    if len(items) < 2:
        winner = items[0]
        return {
            "ranked": items,
            "can_rank": False,
            "goal": goal,
            "used_factors": [],
            "winner": winner,
            "alternatives": [],
            "why": [],
            "notes": ["Limited data: share one more project to compare side by side."],
            "recommendation": {
                "name": winner["name"],
                "id": winner.get("id"),
                "why": ["A solid option from the recorded project data."],
                "notes": ["Limited data: share one more project to compare side by side."],
            },
        }

    prices = [item["price"] for item in items]
    budget_pts = _budget_fit_scores(prices, budget_aed)
    price_pts = (
        budget_pts
        if budget_aed and any(point is not None for point in budget_pts)
        else _rank_key(prices, lower_is_better=True)
    )
    price_factor = "budget fit" if budget_aed and price_pts is budget_pts else "lower price"
    size_pts = _rank_key([item["size"] for item in items], lower_is_better=False)
    bed_pts = _bed_fit_scores(items, wanted_beds)
    # Past completion dates are old stock, not a reason to rank a tower first.
    future_handovers = [
        item["handover"] if _is_future_stamp(item.get("handover")) else None
        for item in items
    ]
    hand_pts = _rank_key(future_handovers, lower_is_better=True)
    last_sale_pts = _rank_key([item.get("last_sale") for item in items], lower_is_better=False)
    status_pts = _rank_key([item["status_rank"] for item in items], lower_is_better=False)
    sales_pts = _rank_key([item["sales_count"] for item in items], lower_is_better=False)
    rent_pts = _rank_key([item["rent_count"] for item in items], lower_is_better=False)

    factor_sets = {
        price_factor: price_pts,
        "more space": size_pts,
        "bedroom fit" if wanted_beds is not None else "more bedrooms": bed_pts,
        "earlier handover": hand_pts,
        "latest recorded sale": last_sale_pts,
        "readiness": status_pts,
        "more recent sales activity": sales_pts,
        "active rental market": rent_pts,
    }
    active_factors = _sort_factors_for_goal(
        [
            name for name, points in factor_sets.items()
            if any(point is not None for point in points)
        ],
        goal,
    )
    can_rank = len(active_factors) >= 2
    # Full denominator so thin rows (handover only) cannot inflate their average.
    full_weight = sum(_factor_weight(goal, name) for name in active_factors) or 1.0

    for index, item in enumerate(items):
        weighted = 0.0
        why = []
        evidence = 0
        for name in active_factors:
            points = factor_sets[name]
            point = points[index]
            weight = _factor_weight(goal, name)
            if point is None:
                point = 0.0
            else:
                if name in _INVEST_EVIDENCE_FACTORS and point > 0:
                    evidence += 1
                if point >= 0.75:
                    why.append(name)
            weighted += point * weight
        item["score"] = weighted / full_weight
        item["why"] = _sort_factors_for_goal(why, goal)
        item["factor_count"] = len(why)
        item["market_evidence"] = _has_market_evidence(item) or evidence > 0

    # Never let a no-sales/no-rent row outrank market-backed ones (any goal).
    for item in items:
        if not item.get("market_evidence"):
            item["score"] = float(item.get("score") or 0) * 0.15

    items.sort(
        key=lambda item: (
            -int(bool(item.get("market_evidence"))),
            -(item.get("score") or 0),
            item["name"],
        )
    )
    if not can_rank:
        limited = (
            f"Limited data: ranked on {_factor_phrase(active_factors)}."
            if active_factors else
            "Limited data: too few recorded factors to rank these options."
        )
        return {
            "ranked": items,
            "can_rank": False,
            "goal": goal,
            "used_factors": active_factors,
            "winner": items[0] if items else None,
            "alternatives": items[1:4],
            "why": active_factors,
            "notes": [limited],
            "recommendation": {
                "name": items[0]["name"] if items else None,
                "id": items[0].get("id") if items else None,
                "why": active_factors or ["A practical starting point from the projects in view."],
                "notes": [limited],
                "alternatives": [
                    {"name": item["name"], "id": item.get("id")}
                    for item in items[1:4]
                ],
            },
        }

    best = items[0]
    # Never crown a row with no sales/rent when a backed option exists.
    if not best.get("market_evidence"):
        backed = next((item for item in items if item.get("market_evidence")), None)
        if backed is not None:
            best = backed
            items = [best] + [item for item in items if item is not best]

    tied = [
        item for item in items
        if item["score"] == best["score"]
        and bool(item.get("market_evidence")) == bool(best.get("market_evidence"))
    ]
    if len(tied) > 1:
        names = [item["name"] for item in tied]
        note = "Use your priorities and check comparable units to choose among the tied options."
        return {
            "ranked": items,
            "can_rank": True,
            "goal": goal,
            "used_factors": active_factors,
            "winner": None,
            "alternatives": tied,
            "why": active_factors,
            "notes": [note],
            "recommendation": {
                "name": None,
                "tied": names,
                "why": [f"These options share the top overall score across {_factor_phrase(active_factors)}."],
                "notes": [note],
            },
        }

    why = list(best.get("why") or active_factors[:3])
    if (goal or "").lower() == "invest":
        market_why = [name for name in why if name in _INVEST_EVIDENCE_FACTORS]
        if market_why:
            why = market_why + [name for name in why if name not in market_why]
        # Do not claim invest strength from handover-only Why lines.
        why = [name for name in why if name != "earlier handover" or market_why]
        if not why and best.get("market_evidence"):
            why = [
                name for name in active_factors
                if name in _INVEST_EVIDENCE_FACTORS
            ][:3] or why
    notes = []
    alts = [
        item for item in items
        if item is not best and (
            (goal or "").lower() not in {"invest", "open_buy"}
            or item.get("market_evidence")
        )
    ][:3]
    if not alts:
        alts = [item for item in items if item is not best][:3]
    if alts:
        notes.append(
            "Also worth reviewing: "
            + ", ".join(item["name"] for item in alts)
            + "."
        )
    if (goal or "").lower() == "invest" and not best.get("market_evidence"):
        notes.append(
            "Limited invest data on these projects — only handover timing was available, not recorded sales or prices."
        )

    return {
        "ranked": items,
        "can_rank": True,
        "goal": goal,
        "used_factors": active_factors,
        "winner": best,
        "alternatives": alts,
        "why": why,
        "notes": notes,
        "recommendation": {
            "name": best["name"],
            "id": best.get("id"),
            "why": why,
            "notes": notes,
            "alternatives": [
                {"name": item["name"], "id": item.get("id")}
                for item in alts
            ],
        },
    }


def _comparison_basis(item: dict, key: str) -> tuple | None:
    """Compare matching evidence where the ranked row exposes its basis."""
    row = item.get("row") or item
    entity = row.get("entity_type") or "project"
    scope = (item.get("bed_min"), item.get("bed_max")) if row.get("sale_evidence_scoped") else None
    sale_basis = (scope, row.get("sales_window") or "12 months")
    if key == "price":
        if str(row.get("currency") or "AED").upper() != "AED":
            return None
        kind = item.get("price_kind")
        if kind in {"rent", "yearly rent"}:
            return entity, "yearly rent"
        if kind == "recent_sale":
            return entity, kind, sale_basis, row.get("sale_price_basis") or "median recorded transaction price"
        return (entity, kind) if kind else None
    if key == "size":
        if str(row.get("size_unit") or "sqft").casefold() not in {"sqft", "sq ft", "ft2", "ft²"}:
            return None
        ranged = row.get("size_min") is not None or row.get("size_max") is not None
        return entity, row.get("size_basis"), "range" if ranged else "sqft"
    if key in {"sales_count", "last_sale"}:
        return entity, sale_basis
    if key == "rent_count":
        return entity, row.get("rent_window"), row.get("rent_count") is not None
    return (entity,)


def _comparison_value(item: dict, key: str):
    value = item.get(key)
    if not isinstance(value, (int, float)) or not isfinite(value):
        return None
    if key == "handover" and not _is_future_stamp(value):
        return None
    if key in {"handover", "last_sale"}:
        stamp = _handover_stamp(value)
        return datetime.fromtimestamp(stamp).date() if stamp is not None else None
    if value < 0 or (key in {"price", "size"} and value <= 0):
        return None
    if key in {"sales_count", "rent_count"} and value != int(value):
        return None
    return int(value)


def _detail_why(
    item: dict | None,
    factors: list[str],
    *,
    alternatives: list[dict] | None = None,
    used_factors: list[str] | None = None,
    budget_aed: int | None = None,
) -> tuple[list[str], list[str]]:
    """Explain observable advantages and trade-offs without changing the ranking."""
    if not item:
        return [], []
    candidates = [alt for alt in alternatives or [] if isinstance(alt, dict) and alt.get("name")]
    reasons, tradeoffs = [], []
    scoped_leases = bool((item.get("row") or {}).get("sale_evidence_scoped"))
    rent_metric = (
        ("rent_count", "Registered leases", "More qualifying registered lease rows", "{:,} lease rows", False)
        if scoped_leases else
        ("rent_count", "Rental contracts", "More recorded rental contracts", "{:,} contracts", False)
    )
    metrics = {
        "lower price": ("price", "Price", "Lower price", "AED {:,}", True),
        "more space": ("size", "Size", "Larger recorded size", "{:,} sqft", False),
        "more recent sales activity": ("sales_count", "Recorded sales", "Higher recorded sales activity", "{:,} sales", False),
        "active rental market": rent_metric,
        "earlier handover": ("handover", "Handover", "Earlier scheduled handover", "{:%d %b %Y}", True),
        "latest recorded sale": ("last_sale", "Latest sale", "More recent recorded sale", "{:%d %b %Y}", False),
    }
    preferred = set(factors[:5])
    requested = list(dict.fromkeys([*factors[:5], *(used_factors or [])]))
    for factor in requested:
        if factor not in metrics and factor not in {"budget fit", "bedroom fit"}:
            continue
        key, label, claim, display, lower = metrics.get(
            factor, metrics["lower price"] if factor == "budget fit"
            else ("bed_fit", "Bedroom fit", "Recorded bedroom match", "{}", False),
        )
        if key == "bed_fit":
            wanted = item.get("wanted_beds")
            if wanted is None:
                continue

            def value(row):
                low = row.get("bed_min")
                high = row.get("bed_max")
                if low is None or high is None:
                    return None
                return low <= wanted <= high
        else:
            def value(row):
                return _comparison_value(row, key)

        current = value(item)
        basis = _comparison_basis(item, key)
        if current is None or basis is None:
            continue
        match = next(
            ((alt, other) for alt in candidates
             if _comparison_basis(alt, key) == basis and (other := value(alt)) is not None),
            None,
        )
        if match is None:
            continue
        alt, other = match
        if current == other:
            continue

        if factor == "budget fit" and budget_aed and budget_aed > 0:
            if current <= budget_aed and (other > budget_aed or budget_aed - current < budget_aed - other):
                if factor in preferred:
                    explanation = "within" if other > budget_aed else "closer to"
                    reasons.append(
                        f"**Budget fit:** AED {current:,} is {explanation} the AED {budget_aed:,} budget "
                        f"compared with AED {other:,} for {alt['name']}."
                    )
        if key == "price" and basis[1] == "yearly rent":
            claim = "Lower annual rent"
        better = current < other if lower else current > other
        if key == "bed_fit":
            bedroom = "studio" if wanted == 0 else f"{wanted:g}-bedroom"
            detail = (
                f"The recorded range includes the requested {bedroom} category for "
                f"{item['name'] if better else alt['name']} only."
            )
        elif better:
            detail = f"{claim} ({display.format(current)}) than {alt['name']} ({display.format(other)})."
        else:
            detail = f"{alt['name']}: {claim} ({display.format(other)} vs {display.format(current)})."
        line = f"**{label}:** {detail}"
        if better and factor in preferred and (factor != "budget fit" or not budget_aed):
            reasons.append(line)
        elif not better and line not in tradeoffs:
            tradeoffs.append(line)
    return reasons, tradeoffs


def format_footer(
    result: dict,
    *,
    intro: str | None = None,
    budget_aed: int | None = None,
    explain_all: bool = False,
) -> str:
    """Explain the recommendation using the existing ranking evidence."""
    lines = []
    if intro:
        lines.append(intro)
        lines.append("")
    rec = result.get("recommendation") or {}
    winner = result.get("winner")
    ranked = result.get("ranked") or []
    if rec.get("tied"):
        tied = rec["tied"]
        names = f'{", ".join(tied[:-1])} and {tied[-1]}' if len(tied) > 1 else tied[0]
        lines.append(f"**Acot Recommend:** {names}")
        lines.extend(["", "**Why:**"])
        for item in rec.get("why") or [
            "These options share the top overall score on the available factors."
        ]:
            lines.append(f"- {_why_line(item) if item in _WHY_LABELS else item}")
        for note in rec.get("notes") or result.get("notes") or []:
            lines.append(f"- {note}")
        return "\n".join(lines)

    name = rec.get("name") or ((winner or {}).get("name"))
    if not name:
        notes = rec.get("notes") or result.get("notes") or []
        thin = any("thin" in str(note).lower() or "transaction" in str(note).lower() for note in notes)
        if thin:
            lines.append(
                "**Acot Recommend:** Hold for stronger market evidence before picking a winner."
            )
            lines.extend(["", "**What limits the comparison**"])
            for note in notes[:2]:
                lines.append(f"- {note}")
            return "\n".join(lines)
        lines.append("**Acot Recommend:** Compare the available figures before choosing a project.")
        return "\n".join(lines)

    # Prefer full ranked rows for vs-alternative facts (stubs only have name/id).
    alt_rows = [
        row for row in ranked
        if isinstance(row, dict)
        and row.get("name")
        and str(row.get("name")) != str(name)
    ]
    if not alt_rows:
        alt_rows = list(rec.get("alternatives") or [])

    lines.append(f"**Acot Recommend:** {name}")
    why = rec.get("why") or result.get("why") or []
    detail, tradeoffs = _detail_why(
        winner, why, alternatives=alt_rows, used_factors=result.get("used_factors"), budget_aed=budget_aed,
    )
    if explain_all and winner and result.get("can_rank") and len(alt_rows) > 1:
        detail, tradeoffs = [], []
        used = result.get("used_factors") or []
        for alt in alt_rows:
            reasons, risks = _detail_why(
                winner, why, alternatives=[alt], used_factors=used, budget_aed=budget_aed,
            )
            if not reasons:
                reasons, _ = _detail_why(
                    winner, used, alternatives=[alt], used_factors=used, budget_aed=budget_aed,
                )
            for reason in reasons[:2]:
                if reason not in detail:
                    detail.append(reason)
            for risk in risks[:1]:
                if risk not in tradeoffs:
                    tradeoffs.append(risk)
    if explain_all and winner and result.get("can_rank") and not detail:
        visible = [winner, *alt_rows]
        prices = [
            _comparison_value(row, "price") if row.get("price_kind") == "recent_sale" else None
            for row in visible
        ]
        counts = [_comparison_value(row, "sales_count") for row in visible]
        facts = []
        if prices[0] is not None:
            lowest = len(prices) > 1 and all(p is not None and prices[0] < p for p in prices[1:])
            label = "lowest displayed recorded sale median" if lowest else "recorded sale median"
            facts.append(f"{label}: AED {prices[0]:,}")
        if counts[0] is not None and counts[0] > 0:
            highest = len(counts) > 1 and all(c is not None and counts[0] > c for c in counts[1:])
            label = "highest displayed sales count" if highest else "recorded sales count"
            facts.append(f"{label}: {counts[0]:,}")
        lines[-1] = (
            f"**First in the shortlist:** {name}."
            if facts
            else f"**First in the shortlist:** {name}. The available figures do not establish a clear advantage."
        )
        if facts:
            lines.extend(["", "**Recorded evidence**", *(f"- {fact}" for fact in facts)])
    if detail:
        lines.extend(["", "**Why this is the strongest match:**" if result.get("can_rank") else "**Why:**"])
        lines.extend(f"- {item}" for item in detail)
    elif len(ranked) == 1:
        lines.extend(["", "**Why:** The shortlist contains one option."])
    if tradeoffs:
        lines.extend(["", "**Trade-offs:**"])
        lines.extend(f"- {item}" for item in tradeoffs)
    # Skip weak "Limited data: ranked on …" when concrete fact lines already explain.
    for note in rec.get("notes") or result.get("notes") or []:
        lower = str(note).lower()
        if lower.startswith("limited") and detail:
            continue
        if lower.startswith("limited"):
            lines.append(f"- {note}")
    alts = rec.get("alternatives") or []
    if alts:
        alt_names = ", ".join(
            str(alt.get("name") or "") for alt in alts[:3] if alt.get("name")
        )
        if alt_names:
            lines.extend(["", f"Also worth reviewing: {alt_names}."])
    return "\n".join(lines)


def format_shortlist(result: dict, *, question: str | None = None, assumptions: str | None = None) -> str:
    """Explain the selected option before showing the ranked evidence."""
    from app.answers.explain_contract import slots_from_question

    ranked = result.get("ranked") or []
    goal = (result.get("goal") or "").lower()
    slots = slots_from_question(question)
    lines = [format_footer(result, budget_aed=slots.get("budget_aed")), ""]
    if assumptions:
        lines.append(assumptions)
        lines.append("")
    if goal == "invest":
        lead = "For an investment shortlist, the ranking weighs "
    elif goal == "family":
        lead = "For a family home, the ranking weighs "
    else:
        lead = "The shortlist weighs "
    # For invest, emphasize market factors in the header when present.
    header_factors = result.get("used_factors")
    if goal == "invest":
        market = [
            name for name in (header_factors or [])
            if name in _INVEST_EVIDENCE_FACTORS
        ]
        if market:
            header_factors = market
    if ranked:
        lines.extend([lead + _factor_phrase(header_factors) + ".", ""])
    for index, item in enumerate(ranked[:12], start=1):
        bits = [f"{index}. **{item['name']}**"]
        price = item.get("price")
        if price:
            bits.append(f"AED {int(price):,}")
        size = item.get("size")
        if size:
            bits.append(f"{int(size):,} sqft")
        sales = item.get("sales_count")
        if sales:
            bits.append(f"{int(sales)} recent sales")
        rents = item.get("rent_count")
        if rents:
            scoped = bool((item.get("row") or {}).get("sale_evidence_scoped"))
            bits.append(f"{int(rents)} {'qualifying lease rows' if scoped else 'rental contracts'}")
        if goal == "invest" and not (
            price or sales or rents or item.get("last_sale")
        ):
            bits.append("limited sales/price data")
        lines.append(" — ".join(bits))
    if ranked:
        lines.extend(["", _recommendation_limit(goal)])
    return "\n".join(lines).rstrip()


def format_explain_on_screen(
    result: dict,
    *,
    goal: str | None = None,
    place: str | None = None,
    beds: int | None = None,
) -> str:
    """Explain why the on-screen shortlist fits — do not re-run a fresh search list."""
    where = place or "Dubai"
    # The ranker's rental-activity signal can use an aggregate rent count. The
    # registered-lease count is a separate cohort, so keep it out of that reason.
    factors = [factor for factor in result.get("used_factors") or [] if factor != "active rental market"]
    rec = result.get("recommendation") or {}
    safe_result = {**result, "used_factors": factors,
                   "why": [item for item in result.get("why") or [] if item != "active rental market"],
                   "recommendation": {**rec, "why": [item for item in rec.get("why") or [] if item != "active rental market"]}}
    if goal == "family":
        bed_bit = f"{beds}-bedroom " if beds is not None else "family-sized "
        lead = (
            f"For a {bed_bit}home in {where}, compare the recorded details of these on-screen options. "
            "School access and other day-to-day needs require a separate check."
        )
    elif goal == "budget":
        lead = (
            f"These on-screen options in {where} were ranked on "
            f"{_factor_phrase(factors)}, with budget fit first."
        )
    elif goal == "invest":
        lead = (
            f"These on-screen options in {where} were ranked on "
            f"{_factor_phrase(factors)}. Check the specific unit’s rental evidence and costs before investing."
        )
    else:
        lead = (
            f"These on-screen options in {where} were ranked on "
            f"{_factor_phrase(factors)} from recorded sales."
        )
    lines = [format_footer(safe_result), "", lead]
    if goal == "family":
        sizes = [(item.get("name"), size) for item in result.get("ranked") or ()
                 if item.get("name") and (size := _comparison_value(item, "size")) is not None]
        if sizes:
            lines.extend(["", "**Recorded size figures**", *[f"- **{name}:** {size:,} sq ft" for name, size in sizes]])
    if not result.get("can_rank"):
        lines.append(
            "Limited data — only a few recorded factors differ between these options."
        )
    lines.extend(["", _recommendation_limit(goal)])
    return "\n".join(lines).rstrip()


def format_recorded_sales_comparison(projects: list[dict], metric: str) -> tuple[str, dict]:
    """Compare only comparable recorded sale evidence on the selected cards."""
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS

    lines = [f"**Recorded sales in the last {RECENT_SALE_MONTHS} months**", "",
             "| Project | Median recorded sale | Recorded sales |", "| --- | ---: | ---: |"]
    evidence = []
    for row in projects:
        name = row["name"].replace("|", "\\|")
        price, count = row.get("price"), row.get("sales_count")
        if row.get("price_kind") == "recent_sale" and type(price) is int and price > 0 and type(count) is int and count > 0:
            evidence.append((row, price, count))
            lines.append(f"| {name} | **AED {price:,}** | {count:,} |")
        else:
            lines.append(f"| {name} | Unverified | Unverified |")
    if len(evidence) != len(projects):
        lead = "Comparable sale prices and counts are missing for part of this list, so I can’t rank every project."
        return "\n".join([lead, "", *lines]), {}

    low = min(evidence, key=lambda item: (item[1], -item[2]))
    active = min(evidence, key=lambda item: (-item[2], item[1]))
    if metric in {"recorded_sale_price", "sale_price", "median_sale_price"}:
        price = low[1]
        cheapest = [row["name"] for row, candidate_price, _ in evidence if candidate_price == price]
        lead = f"**{', '.join(cheapest)}** {'had' if len(cheapest) == 1 else 'tied for'} the lowest recorded median at **AED {price:,}**."
        recommendation = {"name": cheapest[0], "id": low[0].get("id")} if len(cheapest) == 1 else {"tied": cheapest}
        return "\n".join([lead, "", *lines, "",
                          "Use these past sale prices to compare budgets. Check current asking prices for comparable homes."]), recommendation
    activity_first = metric in {"sale_count", "sales_activity", "recent_sales_activity"}
    winner, price, count = active if activity_first else low
    tied = [row["name"] for row, candidate_price, candidate_count in evidence
            if (candidate_price, candidate_count) == (price, count)]
    basis = "sales activity first, then recorded price" if activity_first else "recorded price first, then sales activity"
    if len(tied) > 1:
        lead = "**Joint pick:** " + ", ".join(tied) + f", using {basis}."
        recommendation = {"tied": tied}
    else:
        lead = f"**My pick is {winner['name']}**, using {basis}. Its median was **AED {price:,}** across **{count:,} sales**."
        recommendation = {"name": winner["name"], "id": winner.get("id")}
    alternative, other_price, other_count = low if activity_first else active
    if alternative is not winner:
        lines.append(f"**Trade-off:** {alternative['name']} had {other_count:,} sales at a median of AED {other_price:,}.")
    lines.append("These are historical project-level figures. Check comparable units and current asking prices before choosing.")
    return "\n".join([lead, "", *lines]), recommendation


def format_compare_table(projects: list[dict], result: dict) -> str:
    """Side-by-side style text for named compare when not using structured snapshots."""
    items = result.get("ranked") or [features(row) for row in projects]
    ordered = []
    for row in projects:
        for item in items:
            if item.get("row") is row and item not in ordered:
                ordered.append(item)
                break
    for item in items:
        if item not in ordered:
            ordered.append(item)
    names = [item["name"] for item in ordered]
    header = "| Factor | " + " | ".join(names) + " |"
    sep = "|" + " --- |" * (len(names) + 1)

    def cell(value):
        return str(value).replace("|", "\\|")

    def price_cell(item):
        if item.get("price") is None:
            return "—"
        kind = str(item.get("price_kind") or "")
        if kind == "recent_sale":
            label = "median recent sale"
        elif kind in {"yearly rent", "rent"}:
            label = "yearly rent"
        else:
            label = "price"
        return f"AED {int(item['price']):,} ({label})"

    def beds_cell(item):
        row = item.get("row") or {}
        low, high = row.get("bedroom_min"), row.get("bedroom_max")
        if type(low) is int and type(high) is int and high > low:
            return f"Studio to {high} bedrooms" if low == 0 else f"{low}–{high} bedrooms"
        beds = item.get("beds")
        if beds is None:
            return "—"
        if beds == 0:
            return "Studio"
        if beds == 1:
            return "1 bedroom"
        return f"{beds:g} bedrooms"

    def hand_cell(item):
        stamp = item.get("handover")
        if stamp is None:
            return "—"
        return _month_year(stamp) or "—"

    def count_cell(item, key):
        value = item.get(key)
        return "—" if value is None else str(int(value))

    rentals = bool(ordered) and all(
        str(item.get("price_kind") or "") in {"yearly rent", "rent"}
        for item in ordered
    )
    rows = [
        header,
        sep,
        "| Price | " + " | ".join(cell(price_cell(item)) for item in ordered) + " |",
        "| Size | " + " | ".join(
            cell(f"{int(item['size']):,} sqft" if item.get("size") else "—") for item in ordered
        ) + " |",
        "| Bedrooms | " + " | ".join(cell(beds_cell(item)) for item in ordered) + " |",
    ]
    show_activity = (not rentals) or any(
        item.get("sales_count") is not None or item.get("rent_count") is not None
        for item in ordered
    )
    if show_activity and not rentals:
        rows.append(
            "| Recent sales | " + " | ".join(cell(count_cell(item, "sales_count")) for item in ordered) + " |"
        )
        rows.append(
            "| Rental contracts | " + " | ".join(cell(count_cell(item, "rent_count")) for item in ordered) + " |"
        )
    elif any(item.get("sales_count") is not None for item in ordered):
        rows.append(
            "| Recent sales | " + " | ".join(cell(count_cell(item, "sales_count")) for item in ordered) + " |"
        )
    if any(item.get("rent_count") is not None for item in ordered) and rentals:
        rows.append(
            "| Rental contracts | " + " | ".join(cell(count_cell(item, "rent_count")) for item in ordered) + " |"
        )
    if (not rentals) or any(item.get("handover") is not None for item in ordered):
        rows.append(
            "| Handover | " + " | ".join(cell(hand_cell(item)) for item in ordered) + " |"
        )
    scores = [float(item.get("score") or 0) for item in ordered]
    low, high = (min(scores), max(scores)) if scores else (0, 0)
    if not scores or high == low:
        score_cells = ["50%"] * len(ordered)
    else:
        score_cells = [f"{round(100 * (score - low) / (high - low))}%" for score in scores]
    rows.append("| Score | " + " | ".join(cell(value) for value in score_cells) + " |")
    sections = [format_footer(result)]
    winner = result.get("winner") or {}
    recommendation = result.get("recommendation") or {}
    if winner.get("size") and not recommendation.get("tied"):
        alternative = next(
            (item for item in result.get("alternatives") or []
             if item.get("name") in names and item.get("size") and item["size"] > winner["size"]),
            None,
        )
        if alternative:
            sections.append(
                f"**Trade-off:** {alternative['name']} has more recorded space "
                f"({int(alternative['size']):,} sqft versus {int(winner['size']):,} sqft). "
                "That may matter if floor area is a priority."
            )
    sections.append("**Comparison details**\n\n" + "\n".join(rows))
    return "\n\n".join(sections)


def tag_project(row: dict | None) -> str:
    """Display name only. Cards come from structured data, never from raw ids."""
    name = str((row or {}).get("name") or "this project").strip() or "this project"
    return f"**{name}**"


def _aed_text(value) -> str | None:
    number = _num(value)
    if number is None or number <= 0:
        return None
    return f"AED {int(round(number)):,}"


def _project_points(
    row: dict | None,
    *,
    recommendation: bool = False,
    family_details: bool = False,
) -> list[str]:
    from app.answers.grounding import ground_project_row

    row = ground_project_row(row or {})
    points = []
    community = str(row.get("community") or row.get("area") or "").strip()
    if community:
        points.append(community)
    if recommendation and family_details:
        lo = _num(row.get("bedroom_min"))
        hi = _num(row.get("bedroom_max"))
        lo = lo if lo is not None and isfinite(lo) and lo >= 0 and lo.is_integer() else None
        hi = hi if hi is not None and isfinite(hi) and hi >= 0 and hi.is_integer() else None
        if lo is not None and hi is not None and lo <= hi:
            if lo == hi:
                points.append("studio" if lo == 0 else f"{lo:g}-bedroom options")
            elif lo == 0:
                points.append(f"studios to {hi:g} bedrooms")
            else:
                points.append(f"{lo:g}–{hi:g} bedrooms")
        elif lo is not None and hi is None:
            points.append(f"recorded minimum bedroom count: {lo:g}")
        elif hi is not None and lo is None:
            points.append(f"recorded maximum bedroom count: {hi:g}")
        types = row.get("property_types") or []
        if isinstance(types, str):
            types = [types]
        if isinstance(types, (list, tuple)):
            labels = list(dict.fromkeys(
                value.strip() for value in types
                if isinstance(value, str) and value.strip()
                and value.strip().casefold() not in {"any", "unknown", "n/a"}
            ))
            if labels:
                points.append("property types: " + ", ".join(labels))
        status = row.get("project_status") or row.get("status")
        if status:
            points.append(f"catalogue status: {status}")
    price = _aed_text(row.get("price") or row.get("starting_price_aed") or row.get("price_aed"))
    if price:
        kind = str(row.get("price_kind") or "")
        if not recommendation:
            points.append(f"median recent sale {price}" if kind == "recent_sale" else f"from {price}")
        elif kind == "recent_sale":
            points.append(f"median recent sale **{price}**")
        elif kind in {"yearly rent", "rent"}:
            points.append(f"annual rent **{price}**")
        elif row.get("starting_price_aed") and row.get("starting_price_aed") == (row.get("price") or row.get("starting_price_aed")):
            points.append(f"starting price **{price}**")
        else:
            points.append(f"price shown **{price}**")
    sales = _num(row.get("sales_count"), row.get("recent_sales_count"))
    if sales:
        sale_label = "sale" if recommendation and sales == 1 else "sales"
        points.append(f"{int(sales)} {sale_label} in the last 12 months")
    sold = _handover_label({"handover_time": row.get("last_sold_on") or row.get("last_sale")})
    if sold:
        points.append(f"latest recorded sale {sold}")
    rents = (
        _num(row.get("rent_contracts"))
        if row.get("sale_evidence_scoped") and row.get("rent_contracts") is not None
        else _num(row.get("rent_count"), row.get("rental_count"), row.get("rent_contracts"))
    )
    median_rent = _aed_text(
        _num(row.get("median_rent"), row.get("median_annual_rent_aed"))
    )
    scoped_rent = _aed_text(row.get("median_rent_aed")) if recommendation else None
    scoped_count = _num(row.get("rent_contracts")) if scoped_rent else None
    if scoped_count:
        points.append(f"typical registered rent **{scoped_rent}/year** ({int(scoped_count):,} lease records in the last 24 months)")
    elif rents and median_rent:
        points.append(f"{int(rents)} rent contracts (median ~{median_rent}/yr)")
    elif rents:
        points.append(f"{int(rents)} rent contracts in the last 18 months")
    elif median_rent:
        points.append(f"median rent ~{median_rent}/yr")
    # Handover is secondary context only — never the sole reason to recommend.
    hand = _handover_label(row)
    if (
        hand
        and _is_future_stamp(_handover_stamp(row.get("handover_time") or row.get("handover")))
        and (sales or rents or sold)
    ):
        points.append(f"handover {hand}")
    return points


def _project_bullet(
    index: int,
    row: dict,
    *,
    recommendation: bool = False,
    family_details: bool = False,
) -> str:
    points = _project_points(row, recommendation=recommendation, family_details=family_details)
    separator = " · " if recommendation else "; "
    detail = f" — {separator.join(points)}" if points else ""
    return f"{index}. {tag_project(row)}{detail}."


def _recommendation_limit(goal: str | None) -> str:
    if goal == "invest":
        return (
            "**Next step:** Compare current asking prices, expected rental income, service charges and "
            "vacancy to estimate your net returns."
        )
    if goal == "family":
        return (
            "**Next step:** Compare unit layouts, school access, nearby amenities, daily travel needs "
            "and current availability."
        )
    return "**Next step:** Confirm current asking prices and availability for your preferred unit."


def _handover_label(row: dict) -> str | None:
    value = row.get("handover_time") or row.get("handover")
    stamp = _handover_stamp(value)
    if stamp is None:
        return str(value) if value else None
    return _month_year(stamp)


def within_months(row: dict, months: int) -> bool:
    stamp = _handover_stamp(row.get("handover_time") or row.get("handover"))
    if stamp is None:
        text = str(row.get("status") or row.get("project_status") or "")
        return bool(_READY.search(text))
    horizon = datetime.utcnow().timestamp() + months * 30 * 24 * 3600
    return stamp <= horizon


def _investment_highlights(shown):
    """Explain distinct strengths only across equivalent, verified sales cohorts."""
    if len(shown) < 2:
        return []
    cohorts = [(item.get("row") or {}).get("recommendation_sale_evidence") or {} for item in shown]
    if (any(c.get("statistic") != "median" or c.get("window_months") != 12 for c in cohorts)
            or len({c.get("bedrooms") for c in cohorts}) != 1
            or any(item.get("price_kind") != "recent_sale" for item in shown)):
        return []
    highlights = [[] for _ in shown]
    for key, choose, label in (
        ("last_sale", max, "most recent recorded sale"),
        ("sales_count", max, "most recorded sales"),
        ("price", min, "lowest median purchase price"),
    ):
        values = [_comparison_value(item, key) for item in shown]
        bases = [_comparison_basis(item, key) for item in shown]
        if None in values or None in bases or any(b != bases[0] for b in bases):
            continue
        best = choose(values)
        if values.count(best) == 1:
            highlights[values.index(best)].append(label)
    return highlights


def _shortlist_reasons(shown, goal, budget):
    """Explain the displayed choices without ranking them again."""
    if len(shown) < 2 or goal not in {"family", "budget", "afford", "invest"}:
        return []
    rows = [item.get("row") or {} for item in shown]
    cohorts = [row.get("recommendation_sale_evidence") or {} for row in rows]
    beds = cohorts[0].get("bedrooms")
    basis = _comparison_basis(shown[0], "price")
    if (beds is None or not basis or any(
            c.get("bedrooms") != beds or c.get("statistic") != "median" or c.get("window_months") != 12
            or not row.get("sale_evidence_scoped") or row.get("price_kind") != "recent_sale"
            or _comparison_basis(item, "price") != basis
            for item, row, c in zip(shown, rows, cohorts))):
        return []
    prices = [_num(row.get("price")) for row in rows]
    if any(not price or not isfinite(price) or price <= 0 or (budget and price > budget) for price in prices):
        return []
    rents = [_num(row.get("median_rent_aed")) for row in rows]
    rates = [_num(row.get("gross_yield_pct")) for row in rows]
    rental = goal == "invest" and all(
        value and isfinite(value) and value > 0
        for value in [*rents, *rates, *(_num(row.get("rent_contracts")) for row in rows)]
    )
    reasons = []
    for i, price in enumerate(prices):
        cheaper = [j for j, other in enumerate(prices) if other < price]
        dearer = [j for j, other in enumerate(prices) if other > price]
        reason = ""
        if rental and rates[i] == max(rates) and rates.count(rates[i]) == 1:
            reason = "Worth checking first if gross yield matters most. Confirm the unit’s service charges before comparing net income."
        elif rental and cheaper and rents[i] > max(rents[j] for j in cheaper):
            reason = "The higher median purchase price comes with a higher median annual rent."
            if rates[i] < min(rates[j] for j in cheaper):
                reason = ("This sits in the middle on price. The extra rent still leaves a lower gross yield than the cheapest option."
                          if dearer else "This offers more annual rent than the cheaper choices, but less gross rent per dirham invested.")
        elif dearer and not cheaper:
            reason = "The lower median leaves more of your budget for purchase costs." if budget else "Consider this if keeping the purchase price down is your priority."
            if rental and rents[i] < min(rents[j] for j in dearer):
                reason = "Buying in costs less at the median, though the recorded annual rent is also lower."
        elif dearer:
            reason = "This is a middle-priced option. Compare the layout and condition with the lower-priced choice."
        elif cheaper and budget:
            reason = "The median fits your budget but leaves less room for fees than the cheaper options."
            if rental and rents[i] < min(rents[j] for j in cheaper):
                reason = "The higher median price comes with lower recorded rent. Check whether the specific unit justifies the premium."
        if goal == "family" and cheaper and not dearer and reason:
            reason += " Check whether the layout and school commute justify paying more."
        reasons.append(reason)
    return reasons


def format_ranked_picks(
    ranked: dict,
    *,
    intro: str,
    relaxed: str | None = None,
    question: str | None = None,
    place: str | None = None,
    beds: int | None = None,
    budget_aed: int | None = None,
    goal: str | None = None,
    opening: str | None = None,
) -> str:
    """Start with the ranked recommendation, followed by the recorded figures."""
    from app.answers.explain_contract import (
        build_understood,
        prepend_understood,
        slots_from_question,
    )

    slots = slots_from_question(question)
    understood = build_understood(
        place=place or slots.get("place"),
        beds=beds if beds is not None else slots.get("beds"),
        budget_aed=budget_aed if budget_aed is not None else slots.get("budget_aed"),
        ready_only=bool(slots.get("ready_only")),
        goal=goal,
        intent="recommend",
        under_budget=bool(slots.get("under_budget", True)),
    )

    items = ranked.get("ranked") or []
    winner = ranked.get("winner") or (items[0] if items else None)
    shown = items[:3]
    if not winner:
        return prepend_understood(intro.rstrip(",") + ".", understood)
    effective_budget = budget_aed if budget_aed is not None else slots.get("budget_aed")
    shown_names = {item["name"] for item in shown}
    recommendation = ranked.get("recommendation") or {}
    visible_recommendation = {
        **recommendation,
        "alternatives": [item for item in recommendation.get("alternatives") or [] if item.get("name") in shown_names],
        "tied": [name for name in recommendation.get("tied") or [] if name in shown_names],
    }
    footer = format_footer(
        {**ranked, "ranked": shown, "recommendation": visible_recommendation},
        budget_aed=effective_budget,
        explain_all=True,
    )
    footer = footer.replace("**Why this is the strongest match:**", "**Why it made the shortlist:**")
    notes_goal = goal or ranked.get("goal")
    yields = [(item["name"], rate) for item in shown
              if (rate := _num((item.get("row") or {}).get("gross_yield_pct"))) is not None]
    rent_lead = None
    if notes_goal in {"budget", "invest"} and yields:
        best = max(rate for _, rate in yields)
        leaders = " and ".join(name for name, rate in yields if rate == best)
        comparison = "highest among the estimates shown" if len(yields) > 1 else "the only estimate available here"
        rent_lead = (f"**For gross rental yield:** {leaders} at **{best:g}%** ({comparison}). "
                     "This estimate is before costs and vacancy.")
    highlights = (_investment_highlights(shown)
                  if notes_goal == "invest" and rent_lead and ranked.get("winner")
                  and ranked.get("can_rank") and ranked.get("used_factors") and not relaxed else [])
    if highlights and any(highlights):
        factors = {"more recent sales activity": "recent sales activity", "latest recorded sale": "the latest recorded sale",
                   "budget fit": "fit with your budget", "active rental market": "rental activity"}
        basis = _factor_phrase([factors.get(f, f) for f in ranked["used_factors"]])
        lines = [f"**First in the overall shortlist:** {winner['name']}. The ranking weighs {basis}.",
                 "", rent_lead, ""]
    elif notes_goal == "invest" and rent_lead:
        first_line, _, explanation = footer.partition("\n\n")
        heading = first_line.replace("**Acot Recommend:**", "**First in the overall shortlist:**", 1)
        lines = [rent_lead, "", "The overall shortlist also weighs other recorded factors.",
                 heading, "", explanation, ""]
    else:
        lines = [footer, ""]
    winner_row = (ranked.get("winner") or {}).get("row") or {}
    wanted = beds if beds is not None else slots.get("beds")
    price = _num(winner_row.get("price"))
    if (winner_row.get("sale_evidence_scoped") and wanted is not None
            and winner_row.get("bedroom_min") == winner_row.get("bedroom_max") == wanted
            and winner_row.get("price_kind") == "recent_sale" and price and effective_budget and price <= effective_budget):
        category = "studio" if wanted == 0 else f"{wanted}-bedroom"
        price_label = _aed_text(price)
        project_name = winner.get("name") or winner_row.get("name")
        project_label = f" at **{project_name}**" if project_name else ""
        lines.extend([
            f"**Budget fit:** The recorded median for the matching {category} sales was **{price_label}**"
            f"{project_label}, within your budget of **AED {effective_budget:,}**.",
            "",
        ])
    if opening:
        lines[0:0] = [opening, ""]
        lines.extend(["**Project details**", ""])
    else:
        context = intro.removeprefix("**Acot Recommend:** ").rstrip(" ,.")
        lines.extend([f"**Your shortlist**\n\n{context}", ""])
        if len(items) > len(shown):
            lines.extend([f"Showing {len(shown)} ranked options.", ""])
    reasons = _shortlist_reasons(shown, notes_goal, effective_budget) if not relaxed else []
    for index, item in enumerate(shown, start=1):
        row = item.get("row") or item
        if highlights and any(highlights):
            points = _project_points(row, recommendation=True)
            date = _comparison_value(item, "last_sale")
            if date:
                points = [f"latest recorded sale {date:%d %b %Y}" if point.startswith("latest recorded sale ")
                          else point for point in points]
            strengths = highlights[index - 1]
            rate = _num(row.get("gross_yield_pct"))
            if rate is not None and isfinite(rate):
                points.append(f"estimated gross yield **{rate:g}%**")
            reason = f" — {_factor_phrase(strengths)} among these options" if strengths else ""
            lines.append(f"{index}. {tag_project(row)}{reason}.\n   " + " · ".join(points) + ".")
            if reasons and reasons[index - 1]:
                lines.append("   " + reasons[index - 1])
            continue
        lines.append(
            _project_bullet(
                index,
                {**row, "name": item.get("name") or row.get("name")},
                recommendation=True,
                family_details=notes_goal == "family",
            )
        )
        if reasons and reasons[index - 1]:
            lines.append("   " + reasons[index - 1])
    if highlights and any(highlights):
        lines.extend(["", "These are historical figures. Check current prices and availability for the specific unit. "
                      "Lease records may include more than one entry per contract."])
    if not ranked.get("can_rank"):
        lines.extend(["", "The available figures give only a limited basis for choosing between these options."])
    if relaxed:
        lines.extend(["", relaxed])
    if notes_goal == "budget" and rent_lead:
        lines.extend(["", rent_lead])
    lines.extend(["", _recommendation_limit(notes_goal)])
    return "\n".join(lines)


_NO_BRIEF = re.compile(
    r"\bno (?:area|budget|place)|without (?:an? )?(?:area|budget)|"
    r"not (?:sure|decided)|haven'?t (?:picked|chosen|decided)|"
    r"no area yet|no budget yet",
    re.I,
)
_BEST_PROPERTY = re.compile(
    r"\bbest (?:property|project)|which one is the best",
    re.I,
)
_WHERE_BUY = re.compile(r"\bwhere should i (?:buy|invest|live)\b", re.I)


def _open_buy_header(question: str | None, *, more: bool = False) -> list[str]:
    """First lines should answer the question, not reuse one canned opener."""
    from app.answers.explain_contract import build_understood, slots_from_question

    text = question or ""
    slots = slots_from_question(text)
    understood = build_understood(
        place=slots.get("place"),
        beds=slots.get("beds"),
        budget_aed=slots.get("budget_aed"),
        ready_only=bool(slots.get("ready_only")),
        goal="open_buy",
        intent="recommend",
        under_budget=bool(slots.get("under_budget", True)),
    )
    if more:
        return [
            understood,
            "",
            "More communities from the same market map, still ranked by recorded sales:",
            "",
        ]
    # Never claim "without an area" when the user already named one.
    try:
        from app.answers.intent_route import extract_place

        locked = extract_place(text)
    except Exception:
        locked = None
    if locked and str(locked).strip().lower() not in {"", "dubai"}:
        return [
            understood,
            "",
            f"Here are strong recorded options in {locked} based on recent sales activity:",
            "",
        ]
    if _NO_BRIEF.search(text) or _WHERE_BUY.search(text):
        return [
            understood,
            "",
            "If you have no area or budget yet, start from the goal — live in the home, or rent it out — rather than picking a building first.",
            "",
            "The comparison starts from communities with active recorded sales over the last 12 months:",
            "",
        ]
    if _BEST_PROPERTY.search(text):
        return [
            understood,
            "",
            "There isn’t a single best property in Dubai without an area and a budget.",
            "",
            "These communities are ordered by recorded sales over the last 12 months:",
            "",
        ]
    return [
        understood,
        "",
        "Without a locked area or budget, recent sales activity is a useful map of where people are buying.",
        "",
        "From recorded sales in the last 12 months:",
        "",
    ]


def format_open_best(ranked: dict, question: str | None = None) -> str:
    from app.answers.explain_contract import build_understood, prepend_understood

    items = (ranked.get("ranked") or [])[:3]
    if not items:
        return prepend_understood(
            "Share your budget and preferred area and I’ll match buy options from our data.",
            build_understood(goal="open_buy", intent="recommend"),
        )
    lines = [format_footer(ranked), "", "Here are the leading options from the shortlist.", ""]
    for index, item in enumerate(items, start=1):
        row = item.get("row") or item
        lines.append(_project_bullet(index, {**row, "name": item.get("name") or row.get("name")}, recommendation=True))
    lines.append("")
    if _BEST_PROPERTY.search(question or ""):
        lines.append("There isn’t a single best property in Dubai for every budget and goal.")
    lines.append(_recommendation_limit(ranked.get("goal")))
    lines.extend(["", "What’s your budget, and is this to live in or to rent out?"])
    return "\n".join(lines)


_FAMILY_LABELS = {
    "springs": "The Springs",
    "meadows": "The Meadows",
    "dubai hills": "Dubai Hills Estate",
}


def _family_area_label(raw: str) -> str:
    from app.listings.tools import ALIASES

    text = " ".join(str(raw or "").split())
    if not text:
        return ""
    key = text.lower()
    if key in _FAMILY_LABELS:
        return _FAMILY_LABELS[key]
    if key in ALIASES:
        return ALIASES[key]
    # A numbered phase is a separate community, even when its parent is an alias.
    return " ".join(word if word.isupper() and re.fullmatch(r"[IVXLCDM]+", word)
                    else word.title() for word in text.split())


def _family_share(part, whole) -> float:
    total = _num(whole) or 0
    if total <= 0:
        return 0.0
    return (_num(part) or 0) / total


def rank_family_areas(
    items: list[dict], focus: dict | None = None, limit: int | None = 5,
) -> list[dict]:
    """Ready villas beat raw 3-bed volume so new apartment launches do not win."""
    focus = focus or {}
    cap = None if limit is None else max(3, int(limit))
    rows = []
    for item in items:
        existing = int(item.get("existing_sales") or 0)
        villas_ready = int(item.get("existing_villas") or 0)
        villas = int(item.get("villa_sales") or item.get("villa_townhouse_sales") or 0)
        family = int(item.get("existing_family_sales") or item.get("family_sales") or 0)
        homes = int(item.get("sales_12m") or 0)
        row = {
            **item,
            "existing_villas": villas_ready,
            "villa_sales": villas,
            "villa_townhouse_sales": villas,
            "existing_villa_share": _family_share(villas_ready, existing),
            "villa_share": _family_share(villas, homes),
        }
        rows.append(row)

    # Kids / not-towers → rank by villa share (family guides), not raw 3-bed volume.
    low_rise = bool(focus.get("avoid_towers") or focus.get("kids"))
    villa_stock = bool(
        focus.get("want_villas")
        and (focus.get("want_3bed") or focus.get("not_studios"))
        and not low_rise
    )

    if low_rise:
        picked = [
            row for row in rows
            if row["existing_villas"] >= 20 and row["existing_villa_share"] >= 0.35
        ]
        picked.sort(
            key=lambda row: (
                row["existing_villa_share"],
                row["existing_villas"],
                int(row.get("existing_family_sales") or row.get("family_sales") or 0),
            ),
            reverse=True,
        )
        if len(picked) < 3:
            picked = [
                row for row in rows
                if row["existing_villas"] >= 15 and row["existing_villa_share"] >= 0.25
            ]
            picked.sort(
                key=lambda row: (
                    row["existing_villa_share"],
                    row["existing_villas"],
                    int(row.get("existing_family_sales") or row.get("family_sales") or 0),
                ),
                reverse=True,
            )
    elif villa_stock:
        picked = [
            row for row in rows
            if row["villa_sales"] >= 40 and row["villa_share"] >= 0.25
        ]
        picked.sort(
            key=lambda row: (row["villa_sales"], int(row.get("family_sales") or 0)),
            reverse=True,
        )
    else:
        picked = [
            row for row in rows
            if row["existing_villas"] >= 20 and row["existing_villa_share"] >= 0.08
        ]
        picked.sort(
            key=lambda row: (
                row["existing_villas"],
                int(row.get("existing_family_sales") or row.get("family_sales") or 0),
            ),
            reverse=True,
        )
        if len(picked) < 3:
            picked = [
                row for row in rows
                if row["existing_villas"] >= 15 and row["existing_villa_share"] >= 0.08
            ]
            picked.sort(
                key=lambda row: (
                    row["existing_villas"],
                    int(row.get("existing_family_sales") or row.get("family_sales") or 0),
                ),
                reverse=True,
            )
    return picked if cap is None else picked[:cap]


def fetch_family_areas(limit: int | None = 5, focus: dict | None = None) -> list[dict]:
    """Communities with ready villa / 3-bed sales, not land or tower volume."""
    from app.database.postgres import fetch

    try:
        rows = fetch(
            f"""
            with s as (
              select coalesce(nullif(btrim(master_project_prop_ai), ''), area_name_prop_ai) as area,
                     bedrooms,
                     property_type_en,
                     development_status,
                     sale_price
              from public.propai_sales
              where {CLEAN_SALE}
                and instance_date >= current_date - interval '12 months'
                and (
                  property_type_en = 'Villa'
                  or (property_type_en = 'Unit' and property_sub_type_en = 'Flat')
                )
                and coalesce(nullif(btrim(master_project_prop_ai), ''), area_name_prop_ai) is not null
            )
            select area,
                   count(*)::int as sales_12m,
                   count(*) filter (where development_status = 'Existing')::int as existing_sales,
                   count(*) filter (where property_type_en = 'Villa')::int as villa_sales,
                   count(*) filter (
                     where property_type_en = 'Villa' and development_status = 'Existing'
                   )::int as existing_villas,
                   count(*) filter (where bedrooms >= 3)::int as family_sales,
                   count(*) filter (
                     where bedrooms >= 3 and development_status = 'Existing'
                   )::int as existing_family_sales,
                   percentile_cont(0.5) within group (order by sale_price)
                     filter (
                       where bedrooms >= 3 and development_status = 'Existing'
                     )::float8 as median_family_sale
            from s
            group by 1
            having count(*) filter (where property_type_en = 'Villa') >= 15
                or count(*) filter (
                     where bedrooms >= 3 and development_status = 'Existing'
                   ) >= 30
            """
        )
    except Exception:
        return []
    items = []
    for row in rows:
        raw = row.get("area")
        if not raw:
            continue
        median = row.get("median_family_sale")
        items.append(
            {
                "area": _family_area_label(raw),
                "official_area": raw,
                "sales_12m": int(row.get("sales_12m") or 0),
                "existing_sales": int(row.get("existing_sales") or 0),
                "villa_sales": int(row.get("villa_sales") or 0),
                "villa_townhouse_sales": int(row.get("villa_sales") or 0),
                "existing_villas": int(row.get("existing_villas") or 0),
                "family_sales": int(row.get("family_sales") or 0),
                "existing_family_sales": int(row.get("existing_family_sales") or 0),
                "median_family_sale": int(round(median)) if median else None,
            }
        )
    return rank_family_areas(items, focus=focus, limit=limit)


def format_family_areas(
    areas: list[dict],
    focus: dict | None = None,
    budget_aed: int | None = None,
    prefer_cheaper: bool = False,
    prefer_premium: bool = False,
) -> str:
    """Explain the existing family-area shortlist using recorded home sales."""
    focus = focus or {}
    areas = areas or []
    fitting = [
        row for row in areas
        if budget_aed and row.get("median_family_sale") and int(row["median_family_sale"]) <= int(budget_aed)
    ]
    prices = [int(row["median_family_sale"]) for row in areas if row.get("median_family_sale")]
    if budget_aed and not fitting:
        lead = f"I couldn’t confirm a family-area match from the typical prices within **AED {int(budget_aed):,}**."
        if prices:
            lead += f" Typical recorded prices for homes with three or more bedrooms ranged from **AED {min(prices):,} to AED {max(prices):,}**."
            if budget_aed < min(prices):
                lead += " Your budget is below recorded typical prices in this shortlist."
        scope = "Use these past figures to review the budget for a particular home."
    elif not areas:
        return "Which budget and property type should I use to shortlist family-size homes?"
    else:
        first = (fitting or areas)[0]
        chosen = first.get("area") or "the first community below"
        lead = (
            "Here are communities worth exploring for a family home, based on recorded villa sales, "
            "larger-home transactions and typical purchase prices."
        )
        if fitting:
            scope = f"These communities had typical recorded prices for homes with three or more bedrooms within **AED {int(budget_aed):,}**."
        elif prefer_cheaper:
            scope = "These areas are ordered by typical recorded price for homes with three or more bedrooms, lowest first."
        elif prefer_premium:
            scope = "These areas are ordered by typical recorded price for homes with three or more bedrooms, highest first."
        elif focus.get("avoid_towers") or focus.get("kids"):
            scope = "The shortlist weighs the villa share of completed villa and apartment sales over the last 12 months."
            villa_sales = first.get("existing_villas")
            completed_sales = first.get("existing_sales")
            if villa_sales and completed_sales and villa_sales <= completed_sales:
                scope += f" In **{chosen}**, **{villa_sales:,} of {completed_sales:,}** sales in that group were villas."
        else:
            scope = "The shortlist uses recorded villa and larger-home sales over the last 12 months."

    lines = [lead, "", scope]
    if areas:
        shown = (fitting or areas)[:5]
        villa_label = "Completed villa sales" if all(r.get("existing_villas") for r in shown) else "Villa sales"
        lines.extend(["", f"| Community | {villa_label} | Villa share of completed villa and apartment sales | Sales of homes with 3+ bedrooms | Typical 3+ bedroom sale |",
                      "|---|---:|---:|---:|---:|"])
        for row in shown:
            name = str(row.get("area") or "This area").strip().replace("|", "\\|")
            ready_villas = row.get("existing_villas")
            villas = ready_villas or (None if budget_aed else row.get("villa_sales") or row.get("villa_townhouse_sales"))
            villa_count = f"{int(villas):,}" if villas else "Unavailable"
            if ready_villas:
                villa_count += " completed"
            elif villas and not row.get("villa_sales"):
                villa_count += " villas and townhouses"
            share = row.get("existing_villa_share")
            share_text = f"{round(share * 100):,}%" if share and share >= 0.08 else "—"
            if share_text != "—" and ready_villas and row.get("existing_sales"):
                share_text += f" ({ready_villas:,} of {row['existing_sales']:,})"
            family = row.get("existing_family_sales") or row.get("family_sales")
            family_count = f"{int(family):,}" if family else "Unavailable"
            if row.get("existing_family_sales"):
                family_count += " completed"
            price = _aed_text(row.get("median_family_sale"))
            lines.append(f"| {name} | {villa_count} | {share_text} | {family_count} | {f'**{price}**' if price else 'Unavailable'} |")
        if not (prefer_cheaper or prefer_premium) and (not budget_aed or fitting) and len(shown) > 1:
            first_price = _aed_text(shown[0].get("median_family_sale"))
            alternative = min(
                (row for row in shown[1:] if _aed_text(row.get("median_family_sale"))),
                key=lambda row: float(row["median_family_sale"]), default=None,
            )
            if (first_price and alternative and alternative.get("area")
                    and float(alternative["median_family_sale"]) < float(shown[0]["median_family_sale"])):
                typical = _aed_text(alternative["median_family_sale"])
                if typical != first_price:
                    lines.extend(["", f"**Trade-off:** {alternative['area']} had a lower typical price for homes with three or more bedrooms "
                                  f"(**{typical}** versus **{first_price}** in {shown[0]['area']})."])
        lines.extend([
            "",
            "Recorded sales help compare housing options and typical purchase prices. School access, "
            "parks, amenities and commute times require separate verification to assess family suitability.",
            "",
            "**Next step:** Compare these communities against your family's budget, preferred home size "
            "and daily travel requirements.",
        ])
    if focus.get("no_yield"):
        lines.extend(["", "These figures cover sales. They do not establish rental yield or ROI."])
    return "\n".join(lines)


def format_open_areas(areas: list[dict], question: str | None = None, more: bool = False) -> str:
    if not areas:
        return (
            "If you have no area or budget yet, tell me whether this is to live in or to rent out "
            "and I’ll map buy options from our sales data."
        )
    names = [str(row["area"]) for row in areas[:5] if row.get("area")]
    lead = "More communities to compare" if more else "Start by comparing"
    first = f"{lead} **{', '.join(names)}**." if names else f"{lead} the communities below."
    lines = [first, "", *_open_buy_header(question, more=more)[2:]]
    for index, area in enumerate(areas[:5], start=1):
        name = str(area.get("area") or "This area").strip()
        bits = []
        if area.get("sales_12m"):
            bits.append(f"{int(area['sales_12m']):,} recorded sales")
        price = _aed_text(area.get("median_sale_price_aed") or area.get("median_price"))
        if price:
            bits.append(f"typical sale around {price}")
        psf = area.get("median_price_per_sqft_aed") or area.get("median_ppsf")
        if psf:
            bits.append(f"about AED {int(psf):,} per sq ft")
        lines.append(f"{index}. **{name}**")
        if bits:
            lines.append("   " + ". ".join(bits) + ".")
        lines.append("")
    lines.append("The sale counts show how often homes changed hands. Use the typical prices as a budget guide and check individual homes for current prices and availability.")
    lines.append("What’s your budget, and is this to live in or to rent out?")
    return "\n".join(lines)


def format_cheapest(
    areas: list[dict],
    projects: list[dict],
    place: str | None = None,
    more: bool = False,
) -> str:
    """Cheapest communities/projects from recorded sales, not asking rents."""
    from app.answers.explain_contract import build_understood, prepend_understood

    where = f" in {place}" if place else " in Dubai"
    understood = build_understood(place=place, goal="budget", intent="recommend")
    if more:
        lines = [
            f"More of the lowest recorded sale prices{where}:",
            "",
        ]
    else:
        lines = [
            f"Cheapest to live{where} is based on recorded sale prices in the last 12 months, "
            "not asking rents or lifestyle scores.",
            "",
        ]
    if areas:
        lines.append("These communities currently have the lowest typical sale prices:")
        lines.append("")
        for index, area in enumerate(areas[:5], start=1):
            name = str(area.get("area") or "This area").strip()
            bits = []
            price = _aed_text(area.get("median_sale_price_aed") or area.get("median_price"))
            if price:
                bits.append(f"typical sale around {price}")
            if area.get("sales_12m"):
                bits.append(f"{int(area['sales_12m']):,} recorded sales")
            psf = area.get("median_price_per_sqft_aed") or area.get("median_ppsf")
            if psf:
                bits.append(f"about AED {int(psf):,} per sq ft")
            lines.append(f"{index}. **{name}**")
            if bits:
                lines.append("   " + ". ".join(bits) + ".")
            lines.append("")
    shown = projects[:3]
    if shown:
        if areas:
            lines.append("Lowest-priced projects from that same recorded-sales set:")
        else:
            lines.append(f"Lowest-priced projects{where} from recorded sales:")
        lines.append("")
        for index, row in enumerate(shown, start=1):
            lines.append(_project_bullet(index, row))
        lines.append("")
    if not areas and not shown:
        return prepend_understood(
            f"Share a community or a bedroom count and I’ll rank the cheapest recorded sales{where}.",
            understood,
        )
    lines.append("The cards below are example projects from this cheapest list.")
    lines.append("Share a bedroom count or a max budget and I’ll tighten this.")
    return prepend_understood("\n".join(lines), understood)


def format_yield_areas(areas: list[dict], place: str | None = None) -> str:
    """No yield %. Quote recorded rents and sales only."""
    if not areas:
        return (
            "ACOT does not have rental yield or ROI. "
            "Share an area and I’ll quote the recorded rents and sale prices we do have."
        )
    lines = [
        "ACOT does not have rental yield or ROI — that needs matched rent and purchase prices on the same homes.",
        "",
    ]
    if place:
        lines.append(
            f"From recorded rents and sales, here is what we have for {place} and other active rental areas:"
        )
    else:
        lines.append(
            "From recorded rents, these Dubai areas currently have the most rental contracts:"
        )
    lines.append("")
    for index, area in enumerate(areas[:5], start=1):
        name = str(area.get("area") or "This area").strip()
        bits = []
        contracts = area.get("rent_contracts")
        if contracts:
            bits.append(f"{int(contracts):,} recorded rental contracts")
        rent = _aed_text(area.get("median_yearly_rent_aed") or area.get("median_rent"))
        if rent:
            bits.append(f"typical yearly rent around {rent}")
        price = _aed_text(area.get("median_sale_price_aed") or area.get("median_price"))
        if price:
            bits.append(f"typical sale around {price}")
        sales = area.get("sales_12m")
        if sales:
            bits.append(f"{int(sales):,} sales in the last 12 months")
        lines.append(f"{index}. **{name}**")
        if bits:
            lines.append("   " + ". ".join(bits) + ".")
        lines.append("")
    lines.append("The cards below are example projects from these areas.")
    lines.append("What’s your budget, and is this to live in or to rent out?")
    return "\n".join(lines)


def fetch_ready_offplan_stats(place: str | None = None) -> dict[str, dict]:
    """Last-12-month sales split into ready vs off-plan. No yield or forecast."""
    from app.database.postgres import fetch

    clauses = [
        CLEAN_SALE,
        "instance_date >= current_date - interval '12 months'",
        "coalesce(property_type_en, '') not in ('Land', 'Plot')",
    ]
    params: list = ["%off%plan%", "%exist%", "%ready%", "%complet%"]
    if place:
        clauses.append(
            "(area_name_prop_ai ilike %s or master_project_prop_ai ilike %s)"
        )
        like = f"%{place}%"
        params.extend([like, like])
    try:
        rows = fetch(
            f"""
            select
              case
                when development_status ilike %s then 'offplan'
                when development_status ilike %s
                  or development_status ilike %s
                  or development_status ilike %s
                  then 'ready'
                else 'other'
              end as band,
              count(*)::int as sales_12m,
              percentile_cont(0.5) within group (order by sale_price)::float8 as median_price,
              percentile_cont(0.5) within group (
                order by price_per_sqft
              ) filter (where price_per_sqft > 0)::float8 as median_ppsf
            from public.propai_sales
            where {' and '.join(clauses)}
            group by 1
            """,
            tuple(params),
        )
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for row in rows or []:
        band = str(row.get("band") or "")
        if band not in {"ready", "offplan"}:
            continue
        out[band] = {
            "sales_12m": int(row.get("sales_12m") or 0),
            "median_price": row.get("median_price"),
            "median_ppsf": row.get("median_ppsf"),
        }
    return out


def _status_stat_line(label: str, stats: dict | None) -> list[str]:
    stats = stats or {}
    bits = []
    if stats.get("sales_12m"):
        bits.append(f"{int(stats['sales_12m']):,} recorded sales")
    price = _aed_text(stats.get("median_price"))
    if price:
        bits.append(f"typical sale around {price}")
    psf = _num(stats.get("median_ppsf"))
    if psf:
        bits.append(f"about AED {int(psf):,} per sq ft")
    lines = [f"**{label}**"]
    if bits:
        lines.append("   " + ". ".join(bits) + ".")
    else:
        lines.append("   No recorded sales in this split for the last 12 months.")
    return lines


def format_ready_offplan(
    stats: dict[str, dict] | None,
    ready_projects: list[dict],
    offplan_projects: list[dict],
    place: str | None = None,
) -> str:
    from app.answers.explain_contract import build_understood, prepend_understood

    where = f" in {place}" if place else " in Dubai"
    lines = [
        (
            f"**Acot Recommend:** Ready and off-plan are both active{where}. "
            "I compare them on recorded sales in the last 12 months — sale counts, "
            "typical sale price, and price per sq ft when available — so you can see "
            "what the market cleared for each path. ACOT does not pick a winner: that "
            "depends on whether you need the home now or can wait for handover."
        ),
        "",
        "From recorded sales in the last 12 months:",
        "",
    ]
    lines.extend(_status_stat_line("Ready (existing homes)", (stats or {}).get("ready")))
    lines.append("")
    for index, row in enumerate(ready_projects[:2], start=1):
        lines.append(_project_bullet(index, row))
    if not ready_projects:
        lines.append("Example ready projects are on the cards when the data has them.")
    lines.append("")
    lines.extend(_status_stat_line("Off-plan", (stats or {}).get("offplan")))
    lines.append("")
    start = len(ready_projects[:2]) + 1
    for offset, row in enumerate(offplan_projects[:2]):
        lines.append(_project_bullet(start + offset, row))
    if not offplan_projects:
        lines.append("Example off-plan projects are on the cards when the data has them.")
    lines.append("")
    lines.append(
        "General guidance: ready usually means you can live in or rent it after transfer. "
        "Off-plan usually means a payment plan and waiting until handover. "
        "Typical terms vary by developer — check the sale contract. This is not legal or financial advice."
    )
    lines.append("")
    lines.append("The cards below are example ready and off-plan projects.")
    lines.append("What’s your budget, and do you need to move in this year?")
    return prepend_understood(
        "\n".join(lines),
        build_understood(place=place, goal="ready", intent="recommend"),
    )


def _bed_label(bedrooms: int | None) -> str:
    if bedrooms is None:
        return "home"
    if bedrooms <= 0:
        return "studio"
    if bedrooms == 1:
        return "1-bedroom"
    return f"{int(bedrooms)}-bedroom"


def format_afford_answer(
    place: str,
    budget_aed: int,
    median: dict | None,
    projects: list[dict],
    nearby: list[dict],
    bedrooms: int | None = 1,
) -> str:
    names = [str(row.get("name") or "").strip() for row in projects[:4] if row.get("name")]
    # Industrial and plot zones are not homes to suggest (ACOT QA AI-002: "Al Qusais Industrial" for a Palm 2-bed).
    areas = [str(row.get("area") or "").title() for row in nearby
             if row.get("area") and not re.search(r"industrial|\bplot|\bwarehouse|\bfactory", str(row.get("area")), re.I)][:3]
    from app.answers.explain_contract import build_motive, build_understood, prepend_understood

    label = _bed_label(bedrooms)
    lead = prepend_understood(
        build_motive("afford")
        + "\n\n"
        + f"You're asking whether AED {budget_aed:,} is enough for a {label} in {place}.",
        build_understood(
            place=place,
            beds=bedrooms,
            budget_aed=budget_aed,
            goal="afford",
            intent="recommend",
            under_budget=True,
        ),
    )
    lines = [lead]
    if median and median.get("median"):
        centre = f"AED {int(median['median']):,}"
        lines.append(
            f"{label.capitalize()} sales in {place} recently centre around {centre} "
            f"(last 12 months of recorded Dubai sales)."
        )
        lines.append("")
        below = budget_aed < median["median"] * 0.92
        if names:
            # Under-budget recorded sales exist: never say the place is a miss.
            if below:
                lines.append(
                    f"AED {budget_aed:,} sits below that typical {place} level, "
                    f"but recorded {label} sales at or under this budget still exist there."
                )
            else:
                lines.append(f"AED {budget_aed:,} sits in that band.")
            lines.append(
                f"The cards below are recent {label} sales in {place} "
                f"at or under AED {budget_aed:,}."
            )
            if areas and below:
                lines.append(
                    "If you want more choice at this budget, recorded prices also line up in "
                    + " and ".join(areas)
                    + "."
                )
            lines.append("")
            lines.append(
                f"Want me to compare these {place} options, or switch to those nearby areas?"
            )
            return "\n".join(lines)
        if below:
            lines.append(
                f"AED {budget_aed:,} sits below that typical {place} level, "
                f"and I couldn’t find recorded {label} sales there at or under this budget."
            )
            if areas:
                lines.append(
                    f"AED {budget_aed:,} lines up with recorded prices in "
                    + " and ".join(areas)
                    + "."
                )
            lines.append("")
            lines.append(f"Want me to show {label}s in those nearby areas?")
            return "\n".join(lines)
        lines.append(f"AED {budget_aed:,} sits in that band.")
        lines.append("")
        lines.append(f"Want me to list {place} {label}s closest to this budget?")
        return "\n".join(lines)
    if names:
        return (
            lead + "\n\n"
            f"Here are recent {label} sales in {place} at or under AED {budget_aed:,}. "
            "They are on the cards below.\n\n"
            "Want me to compare these options?"
        )
    if areas:
        return (
            lead + "\n\n"
            f"AED {budget_aed:,} lines up with recorded prices in "
            + " and ".join(areas)
            + f". I can show {label}s there now."
        )
    return (
        lead + "\n\n"
        f"Share a bedroom count or a nearby area and I’ll match options around AED {budget_aed:,}."
    )


def format_split_answer(
    studios: list[dict],
    villas: list[dict],
    budget_aed: int | None,
    *,
    villa_beds: int | None = 4,
    question: str | None = None,
) -> str:
    """Explain-first split: Understood → ACOT motive → two shortlists → next step."""
    from app.answers.explain_contract import prepend_understood

    beds = int(villa_beds) if villa_beds is not None else 4
    bed_label = "studio" if beds == 0 else f"{beds}-bedroom"
    budget = f" under AED {budget_aed:,}" if budget_aed else ""
    understood = (
        f"Understood: you asked for both a {bed_label} villa and a studio apartment"
        f"{budget} at the same time."
    )
    from app.answers.explain_contract import build_motive

    # Enrich with sales + rent before bullets (Bayut/PF comps pattern).
    shortlists = [row for row in (list(studios or []) + list(villas or [])) if isinstance(row, dict)]
    if shortlists:
        attach_market_activity(shortlists)

    motive = build_motive(
        "split",
        detail=(
            "**Acot Recommend:** I ranked each path on recorded sales and rent activity "
            "first — studios for a compact buy, and "
            f"{bed_label} villas for family space — so you only see transaction-backed "
            "options, not handover-only towers."
        ),
    )
    lines = [
        motive,
        "",
        f"Studios{budget} (sales + rent evidence):",
    ]
    if studios:
        for index, row in enumerate(studios[:2], start=1):
            lines.append(_project_bullet(index, row))
    else:
        lines.append(
            "- Latest studio sales at that budget are limited — share an area and I will "
            "match the strongest recorded studio options."
        )
    lines.append("")
    lines.append(
        f"{beds}-bedroom villas{budget} (sales + rent evidence):"
    )
    if villas:
        for index, row in enumerate(villas[:2], start=1):
            lines.append(_project_bullet(index, row))
    else:
        lines.append(
            f"- Latest recorded {beds}-bedroom villa sales at that budget are limited — "
            "pick studios for a compact buy now, or share a higher budget / community "
            "and I will match stronger villa sales."
        )
    lines.append("")
    lines.append("Which path should I go deeper on — studios or villas?")
    _ = question
    return prepend_understood("\n".join(lines), understood)
