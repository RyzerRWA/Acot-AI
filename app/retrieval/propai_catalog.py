"""
Prop-AI is the sole runtime data source for ACOT.

Main tables / views (all under public):
  propai_projects, propai_places, propai_sales, propai_rents,
  propai_brokers, propai_project_images, propai_project_plans,
  propai_project_status, propai_raw, propai_area_stats, propai_project_prices

Old Bayut tables (listings, communities, sub_communities, document_chunks)
are not queried here.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import time
from datetime import date, datetime

from app.database.postgres import CLEAN_SALE, DUBAI_TODAY_SQL, fetch
from app.listings.tools import ALIASES
from app.retrieval.place_lock import (
    asked_keys,
    contains_place_sql,
    drop_numbered_siblings,
    is_numbered_sibling,
    sales_place_sql,
)
from app.retrieval.propai_vector_search import search_places

MIN_SCORE = 0.55
# Browse / recommend sale facts: present market only (not multi-year-old history).
RECENT_SALE_MONTHS = 12
RECOMMENDATION_RENT_MONTHS = 24
DEFAULT_PROJECT_SORT = "latest_handover"
_PROJECT_SORTS = {
    "cheapest",
    "priciest",
    "earliest_handover",
    "latest_handover",
    "most_recent_sale",
    "largest",
    "more",
}
_FILLER = re.compile(
    r"\b(?:show|me|find|list|properties|property|projects|project|apartments|apartment|"
    r"villas|villa|available|please|what|which|are|is|there|in|at|the|a|an|for|of|with|"
    r"under|over|bedroom|bedrooms|beds|bed|br|rent|rental|sale|buy|buying)\b",
    re.I,
)
_BEDROOMS = re.compile(r"\b(\d+)\s*[- ]?\s*(?:bed(?:room)?s?|br)\b", re.I)


def _focus(question: str) -> str:
    text = " ".join((question or "").split())
    lowered = text.lower()
    for key in sorted(ALIASES, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", lowered):
            return ALIASES[key]
    kept = _FILLER.sub(" ", text)
    kept = re.sub(r"[^a-z0-9\s]", " ", kept, flags=re.I)
    kept = " ".join(kept.split())
    if not kept:
        return kept
    label = known_dubai_label(kept)
    if label:
        return label
    return kept


def _photo_base() -> str:
    explicit = os.getenv("PROPAI_PHOTOS_BASE_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    photos = os.getenv(
        "PHOTOS_BASE_URL",
        "https://storage.googleapis.com/kinetic-axle-442714-m6-dubai-photos/photos",
    ).strip().rstrip("/")
    if photos.endswith("/photos"):
        return photos[: -len("/photos")]
    return photos


def _public_photo(object_name) -> str | None:
    name = str(object_name or "").strip().lstrip("/")
    if not name or ".." in name.split("/"):
        return None
    return f"{_photo_base()}/{name}"


def _photos(value) -> list[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, str) and value.startswith("http"):
        items = [value]
    else:
        items = []
    kept = []
    for item in items:
        url = str(item)
        if url.startswith("http") and "X-Amz-" not in url:
            kept.append(url)
        if len(kept) >= 8:
            break
    return kept


def _attach_brochures(projects: list[dict]) -> None:
    """Do not copy brochure URLs from the old projects table."""
    return


def attach_photos_by_key(projects: list[dict]) -> None:
    """Photos for rows agent_projects returned with photos=False (their catalog key is in "key")."""
    pending = [p for p in projects if p.get("key") and not p.get("photos")]
    copies = [{**p, "id": p["key"], "photos": []} for p in pending]
    _attach_photos(copies)
    for row, copy in zip(pending, copies):
        if copy.get("photos"):
            row["photos"] = copy["photos"]


def _attach_photos(projects: list[dict]) -> None:
    """Use the copied JPEGs. The links stored on the project row expire after one hour."""
    agent_ids = [
        str(project["id"])[len("agent_project_"):]
        for project in projects
        if str(project.get("id") or "").startswith("agent_project_")
    ]
    if agent_ids:
        try:
            agent_rows = fetch(
                """
                select listing_id::text as listing_id, url
                from acot.agent_listing_files
                where listing_id = any(%s::uuid[]) and kind = 'photo' and url is not null
                order by listing_id, position, created_at
                """,
                (agent_ids,),
            )
            by_agent: dict[str, list[str]] = {}
            for row in agent_rows:
                photos = by_agent.setdefault(f"agent_project_{row['listing_id']}", [])
                if len(photos) < 8:
                    photos.append(str(row["url"]))
            for project in projects:
                stored = by_agent.get(str(project.get("id")))
                if stored:
                    project["photos"] = stored
        except Exception:
            pass

    keys = [
        str(project["id"])
        for project in projects
        if project.get("id") and not str(project["id"]).startswith("agent_project_")
    ]
    if not keys:
        _fallback_photos(projects)
        return
    try:
        rows = fetch(
            """
            select project_key, object_name
            from propai_project_images
            where project_key = any(%s)
            order by project_key, position
            """,
            (keys,),
        )
    except Exception:
        return
    grouped: dict[str, list[str]] = {}
    for row in rows:
        url = _public_photo(row.get("object_name"))
        if not url:
            continue
        photos = grouped.setdefault(str(row.get("project_key")), [])
        if len(photos) < 8:
            photos.append(url)
    for project in projects:
        stored = grouped.get(str(project.get("id")))
        if stored:
            project["photos"] = stored
    _fallback_photos(projects)


def _fallback_photos(projects: list[dict]) -> None:
    """A project with no photo of its own shows a same-named project's photo, else its area's cover photo
    (marked area_photo so the app can say so). Never an empty card when something real exists."""
    missing = [p for p in projects if not p.get("photos")]
    if not missing:
        return
    names = list({str(p["name"]).upper() for p in missing if p.get("name")})
    areas = list({str(p.get("sub_community") or "").upper() for p in missing if p.get("sub_community")})
    try:
        siblings = {r["n"]: _public_photo(r["object_name"]) for r in fetch(
            "select distinct on (upper(p.name)) upper(p.name) as n, i.object_name from propai_projects p "
            "join propai_project_images i on i.project_key = p.key where upper(p.name) = any(%s) "
            "order by upper(p.name), i.position", (names,))} if names else {}
        covers = {r["a"]: _public_photo(r["cover_object"]) for r in fetch(
            "select upper(area) as a, cover_object from propai_area_stats where upper(area) = any(%s) and cover_object is not null",
            (areas,))} if areas else {}
    except Exception:
        return
    for project in missing:
        same = siblings.get(str(project.get("name") or "").upper())
        if same:
            project["photos"] = [same]
            continue
        cover = covers.get(str(project.get("sub_community") or "").upper())
        if cover:
            project["photos"] = [cover]
            project["area_photo"] = True


_SALE_PSF = "coalesce(price_per_sqft, sale_price / nullif(procedure_area_sqft, 0))"
_RENT_PSF = "coalesce(nullif(rent_per_sqft, 0), annual_amount / nullif(actual_area_sqft, 0))"
_FULL_SIZE_SHARE = 0.75


def _add_rent_yield(projects: list[dict], bedrooms=None, *, property_type=None) -> None:
    """Gross rental yield per project: median rent per sq ft over median ready-home price per sq ft.

    Needs at least 5 recent single-unit annual contracts and ready full-size sales; otherwise the project
    simply has no yield (never a guess). With a bedroom filter both sides use that bedroom count."""
    keys = [str(p["id"]) for p in projects if p.get("id") and p.get("price")]
    if not keys:
        return
    parts = [
        "location_key_project = any(%s)", "deleted_at is null", "annual_amount > 0", "coalesce(outlier_flag, '') <> '1'",
        "contract_months between 11 and 13", "units_in_contract = 1", f"{_RENT_PSF} > 0",
        f"contract_start_date between current_date - interval '{RECOMMENDATION_RENT_MONTHS} months' and current_date",
    ]
    params: list = [keys]
    sale_parts = [
        "location_key_project = any(%s)", CLEAN_SALE, "development_status = 'Existing'",
        "procedure_area_sqft > 0", f"{_SALE_PSF} > 0",
        "instance_date between current_date - interval '12 months' and current_date",
    ]
    sale_params: list = [keys]
    if property_type:
        townhouse = (f" or (lower(btrim(property_type)) = 'villa' and {_named_townhouse_development('propai_rents')})"
                     if property_type == "townhouse" else "")
        parts.append(f"(lower(btrim(property_type)) = %s{townhouse})")
        params.append(property_type)
        if property_type == "townhouse":
            sale_parts.append(f"({townhouse_sale_sql('propai_sales')})")
        elif property_type == "apartment":
            sale_parts.append("(property_sub_type_en = 'Flat' or lower(btrim(property_type)) = 'apartment')")
        elif property_type == "villa":
            sale_parts.append(VILLA_SALE_SQL)
        else:
            sale_parts.append("lower(btrim(property_type)) = %s")
            sale_params.append(property_type)
    try:
        if bedrooms is not None and bedrooms != "":
            parts.append("bedrooms = %s")
            params.append(int(float(bedrooms)))
            sale_parts.append("bedrooms = %s")
            sale_params.append(int(float(bedrooms)))
        rows = fetch(
            "select location_key_project as k, count(*)::int as n, "
            "percentile_cont(0.5) within group (order by annual_amount)::float8 as rent, "
            f"percentile_cont(0.5) within group (order by {_RENT_PSF})::float8 as rent_psf "
            f"from propai_rents where {' and '.join(parts)} group by 1",
            tuple(params),
        )
        sales = fetch(
            f"""
            with sale_rows as (
              select location_key_project as k, coalesce(bedrooms, -1) as bedrooms, procedure_area_sqft, {_SALE_PSF} as price_psf
              from propai_sales where {' and '.join(sale_parts)}
            ), sized as (
              select k, bedrooms, count(*) as n,
                     percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size
              from sale_rows group by 1, 2
            )
            select s.k, count(*)::int as n,
                   percentile_cont(0.5) within group (order by s.price_psf)::float8 as price_psf
            from sale_rows s join sized z using (k, bedrooms)
            where z.n < 5 or s.procedure_area_sqft >= {_FULL_SIZE_SHARE} * z.typical_size
            group by 1
            """,
            tuple(sale_params),
        )
    except Exception:
        return
    by_key = {r["k"]: r for r in rows}
    sale_by_key = {r["k"]: r for r in sales}
    for project in projects:
        stat = by_key.get(str(project.get("id")))
        sale = sale_by_key.get(str(project.get("id")))
        if not stat or stat["n"] < 5 or not sale or not sale.get("price_psf") or not stat.get("rent_psf"):
            continue
        gross = float(stat["rent_psf"]) / float(sale["price_psf"]) * 100
        if 1 <= gross <= 20:  # outside this the rent or the price is a data slip, not a yield
            project["gross_yield_pct"] = round(gross, 1)
            project["median_rent_aed"] = int(round(stat["rent"]))
            project["rent_contracts"] = stat["n"]


def top_yield_projects(max_price=None, min_price=None, place=None, bedrooms=None, limit: int = 8) -> tuple[list[dict], int]:
    """Residential projects ranked by gross rental yield: median rent per sq ft over median ready-home price per sq ft.

    Needs 10+ ready full-size sales and 20+ single-unit annual contracts, and the yield must be between 2% and 12%.
    With a bedroom count, rents and sales are both for that count."""
    cache_key = (max_price, min_price, str(place or "").lower(), str(bedrooms), int(limit))
    cached = _YIELD_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < 1800:
        return [dict(p) for p in cached[1]], cached[2]
    bed_sql, bed_params = "", []
    if bedrooms is not None and bedrooms != "":
        bed_sql, bed_params = " and bedrooms = %s", [int(float(bedrooms))]
    where = ["not p.is_plot", "coalesce(p.development_status, '') <> 'CANCELLED'", "lower(coalesce(p.usage, '')) = 'residential'",
             "r.rent_psf / s.price_psf * 100 between 2 and 12"]
    wparams: list = []
    if min_price is not None:
        where.append("s.price >= %s")
        wparams.append(float(min_price))
    if max_price is not None:
        where.append("s.price <= %s")
        wparams.append(float(max_price))
    if place:
        clause, extra = contains_place_sql(["p.master_project", "p.area", "p.name"], _expanded([place]))
        where.append(clause)
        wparams.extend(extra)
    rows = fetch(
        f"""
        with sale_rows as (
          select location_key_project as k, coalesce(bedrooms, -1) as bedrooms, sale_price, procedure_area_sqft, instance_date,
                 {_SALE_PSF} as price_psf
          from propai_sales
          where location_key_project is not null and {CLEAN_SALE} and sale_price <= 2000000000
            and development_status = 'Existing' and procedure_area_sqft > 0 and {_SALE_PSF} > 0
            and instance_date between current_date - interval '12 months' and current_date{bed_sql}),
        sized as (
          select k, bedrooms, count(*) as n,
                 percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size
          from sale_rows group by 1, 2),
        s as (
          select r.k, count(*)::int as n, percentile_cont(0.5) within group (order by r.sale_price)::float8 as price,
                 percentile_cont(0.5) within group (order by r.price_psf)::float8 as price_psf,
                 max(r.instance_date) as last_sale
          from sale_rows r join sized z using (k, bedrooms)
          where z.n < 5 or r.procedure_area_sqft >= {_FULL_SIZE_SHARE} * z.typical_size
          group by 1 having count(*) >= 10),
        r as (
          select location_key_project as k, count(*)::int as n,
                 percentile_cont(0.5) within group (order by annual_amount)::float8 as rent,
                 percentile_cont(0.5) within group (order by {_RENT_PSF})::float8 as rent_psf
          from propai_rents
          where location_key_project is not null and deleted_at is null and annual_amount > 0 and coalesce(outlier_flag, '') <> '1'
            and contract_months between 11 and 13 and units_in_contract = 1 and {_RENT_PSF} > 0
            and contract_start_date between current_date - interval '24 months' and current_date{bed_sql}
          group by 1 having count(*) >= 20)
        select p.key, p.name, p.developer, p.area, p.master_project, p.offplan_status, p.end_date,
               s.price, s.n as sales, s.last_sale, r.rent, r.n as contracts, r.rent_psf / s.price_psf * 100 as gross,
               count(*) over () as total
        from s join r on r.k = s.k join propai_projects p on p.location_key = s.k
        where {' and '.join(where)}
        order by gross desc, r.n desc
        limit %s
        """,
        tuple([*bed_params, *bed_params, *wparams, int(limit) * 3]),
    )
    projects, seen = [], set()
    for row in rows:
        name = str(row["name"] or "").upper()
        if not name or name in seen:
            continue
        seen.add(name)
        projects.append({
            "id": row["key"], "name": row["name"], "developer_name": row.get("developer"),
            "community": row.get("master_project") or row.get("area"), "sub_community": row.get("area"), "city": "Dubai",
            "price": int(round(row["price"])), "price_kind": "recent_sale",
            "bedroom_min": int(float(bedrooms)) if bedrooms not in (None, "") else None,
            "bedroom_max": int(float(bedrooms)) if bedrooms not in (None, "") else None,
            "status": row.get("offplan_status"), "project_status": row.get("offplan_status"), "handover_time": _handover(row.get("end_date")),
            "photos": [], "source": "propai", "size_min": None, "size_max": None, "property_types": None, "brochure_url": None,
            "sales_count": row["sales"], "last_sale": row.get("last_sale"), "last_sold_on": str(row.get("last_sale") or "")[:10] or None,
            "gross_yield_pct": round(row["gross"], 1), "median_rent_aed": int(round(row["rent"])), "rent_contracts": row["contracts"],
        })
        if len(projects) >= limit:
            break
    total = int(rows[0]["total"]) if rows else 0
    _attach_photos(projects)
    for project in projects:
        project["key"] = project["id"]
        project["id"] = _agent_id(str(project["id"]))
    _YIELD_CACHE[cache_key] = (time.time(), [dict(p) for p in projects], total)
    return projects, total


_YIELD_CACHE: dict = {}  # the ranking scans a year of sales and two years of rents (about 4 s), so answers are kept 30 minutes


def _handover(value):
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.replace(tzinfo=None)
    if parsed.year < 1970 or parsed.year > 2100:
        return None
    return parsed


_SALE_FACTS: dict[str, dict] = {}
# Bi-daily DB loads: do not keep sale medians/last_sale forever in-process.
_SALE_FACTS_LOADED_AT: float | None = None
_SALE_FACTS_TTL_SEC = 6 * 3600


def _maybe_expire_sale_facts() -> None:
    global _SALE_FACTS_LOADED_AT
    now = time.time()
    if (
        _SALE_FACTS_LOADED_AT is not None
        and (now - _SALE_FACTS_LOADED_AT) >= _SALE_FACTS_TTL_SEC
    ):
        _SALE_FACTS.clear()
        _SALE_FACTS_LOADED_AT = None


def _add_sale_facts(projects: list[dict], bedrooms=None, *, by_location=False, sale_filters=()) -> None:
    global _SALE_FACTS_LOADED_AT
    _maybe_expire_sale_facts()
    field = "location_key" if by_location else "name"
    sale_field = "location_key_project" if by_location else "project_name_prop_ai"
    keys = [str(project[field]).upper() for project in projects if project.get(field)]
    if not keys:
        return
    bed_key = None
    try:
        bed_key = int(float(bedrooms)) if bedrooms is not None and bedrooms != "" else None
    except (OverflowError, TypeError, ValueError):
        bed_key = None
    cache_prefix = (
        ("KEY|" if by_location else "") + f"M{int(RECENT_SALE_MONTHS)}|"
        + (f"B{bed_key}|" if bed_key is not None else "")
        + ("|".join(sale_filters) + "|" if sale_filters else "")
    )
    missing = [
        key for key in dict.fromkeys(keys)
        if f"{cache_prefix}{key}" not in _SALE_FACTS
    ]
    if missing:
        parts = [
            CLEAN_SALE,
            f"instance_date >= current_date - interval '{int(RECENT_SALE_MONTHS)} months'",
            f"upper({sale_field}) = any(%s)",
            *sale_filters,
        ]
        params: list = [missing]
        if bed_key is not None:
            parts.append("bedrooms = %s")
            params.append(bed_key)
        try:
            stats = fetch(
                f"""
                select upper({sale_field}) as name,
                       count(*)::int as sales,
                       percentile_cont(0.5) within group (order by sale_price) as price,
                       min(bedrooms) filter (where bedrooms between 0 and 10) as bedroom_min,
                       max(bedrooms) filter (where bedrooms between 0 and 10) as bedroom_max,
                       max(instance_date) as last_sale
                from propai_sales
                where {' and '.join(parts)}
                group by 1
                """,
                tuple(params),
            )
        except Exception:
            stats = []
        for row in stats:
            _SALE_FACTS[f"{cache_prefix}{row['name']}"] = row
        for name in missing:
            _SALE_FACTS.setdefault(f"{cache_prefix}{name}", {})
        if _SALE_FACTS_LOADED_AT is None:
            _SALE_FACTS_LOADED_AT = time.time()
    for project in projects:
        stat = _SALE_FACTS.get(f"{cache_prefix}{str(project.get(field) or '').upper()}")
        if not stat:
            # No invented recent_sale label when SQL returned no sale facts.
            if project.get("price") is None:
                project["price_kind"] = None
            continue
        if stat.get("price"):
            project["price"] = int(round(float(stat["price"])))
            if by_location and project.get("sale_evidence_scoped"):
                project["recommendation_sale_evidence"] = {
                    "statistic": "median", "window_months": RECENT_SALE_MONTHS,
                    "count": int(stat.get("sales") or 0), "bedrooms": bedrooms,
                }
        project["bedroom_min"] = stat.get("bedroom_min")
        project["bedroom_max"] = stat.get("bedroom_max")
        if stat.get("sales") is not None:
            project["sales_count"] = int(stat["sales"] or 0)
        if stat.get("last_sale"):
            project["last_sale"] = stat["last_sale"]
            # Frontend cards read last_sold_on; keep both keys in sync with the text.
            project["last_sold_on"] = (
                stat["last_sale"].isoformat()[:10]
                if hasattr(stat["last_sale"], "isoformat")
                else str(stat["last_sale"])[:10]
            )
        # price_kind tracks grounded sale price only — never claim sale without price.
        if project.get("price") is not None:
            project["price_kind"] = "recent_sale"
        else:
            project["price_kind"] = None


def lookup(question: str) -> dict | None:
    """Projects from the new data for this question, or None so the old tables answer."""
    phrase = _focus(question)
    if len(phrase) < 3:
        return None
    hits = search_places(phrase, limit=3)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return None
    place = hits[0]
    level = str(place.get("level") or "").lower()
    # Use the same project table as the agent. Keep master searches off the parent area
    # so JBR does not pull every Marsa Dubai / Marina row.
    communities = [phrase, place.get("label")]
    if level == "master":
        communities.append(place.get("master"))
    elif level == "area":
        communities.append(place.get("area"))
    communities = [name for name in communities if name]
    projects, _ = agent_projects({"communities": communities}, limit=8)
    if not projects:
        return None
    bedrooms = _BEDROOMS.search(question or "")
    if bedrooms:
        wanted = int(bedrooms.group(1))
        narrowed = [
            project for project in projects
            if project.get("bedroom_min") is not None
            and project["bedroom_min"] <= wanted <= (project.get("bedroom_max") or wanted)
        ]
        if narrowed:
            projects = narrowed
    return {
        "place": place.get("label"),
        "projects": projects,
        "question_type": "search",
    }


def _agent_id(key: str) -> str:
    number = int(hashlib.sha1(key.encode()).hexdigest()[:15], 16) % 1_000_000_000_000
    return f"P{number:012d}"


_AGENT_IDS: dict[str, str] | None = None


def _id_index(refresh: bool = False) -> dict[str, str]:
    global _AGENT_IDS
    if _AGENT_IDS is None or refresh:
        rows = fetch(
            """
            select key from propai_projects where coalesce(key, '') <> ''
            union all
            select 'agent_project_' || id::text as key
            from acot.agent_listings
            where status = 'live' and coalesce(details->>'projectName', '') <> ''
            """
        )
        _AGENT_IDS = {_agent_id(row["key"]): row["key"] for row in rows}
    return _AGENT_IDS


# Public spellings paired with their exact catalog label and geographic level.
_CATALOG_LABELS = {
    "dubai silicon oasis": ("SILICON OASIS", "master"),
    "al jaddaf": ("AL JADAF", "area"),
}

# Scoped aliases shared by exact catalogue and comparison consumers. Dubai
# South here denotes the residential comparison cohort, not the whole district.
_AREA_ALIASES = {
    "jlt": "Jumeirah Lakes Towers",
    "jumeirah lake towers": "Jumeirah Lakes Towers",
    "dubai south": "Dubai South Residential District",
}
# This historic registration label covers a sales cohort. It must not widen the current project catalog.
_REGISTERED_SALE_MASTERS = {"dubai production city": "INTERNATIONAL MEDIA PRODUCTION ZONE"}

# DLD files one community under two master labels that differ only by a generic last word, in the same
# area ("DUBAI HILLS" and "DUBAI HILLS ESTATE": Maple and Sidra sit under the first). Both are the place.
_GENERIC_MASTER_WORDS = frozenset({"estate", "estates", "district", "community"})
_MASTER_SIBLINGS: dict[str, list[str]] | None = None


def master_siblings(name) -> list[str]:
    """The other stored labels of the same master community (same area, only a generic last word apart)."""
    global _MASTER_SIBLINGS
    if _MASTER_SIBLINGS is None:
        try:
            rows = fetch("select distinct upper(btrim(area)) as area, upper(btrim(label)) as label "
                         "from propai_places where level = 'master'")
        except Exception:
            return []  # no database: no widening
        groups: dict[tuple[str, str], set[str]] = {}
        for row in rows or ():
            area, label = (row.get("area") if isinstance(row, dict) else None), (row.get("label") if isinstance(row, dict) else None)
            if not area or not label:
                continue
            words = label.split()
            core = " ".join(words[:-1]) if len(words) > 1 and words[-1].casefold() in _GENERIC_MASTER_WORDS else label
            groups.setdefault((area, core), set()).add(label)
        _MASTER_SIBLINGS = {label.casefold(): sorted(labels - {label})
                            for labels in groups.values() if len(labels) > 1 for label in labels}
    return list(_MASTER_SIBLINGS.get(str(name or "").strip().casefold(), ()))


_PLACE_EXPR = "coalesce(nullif(btrim(master_project_prop_ai), ''), area_name_prop_ai)"


def master_group_sql(expr: str = _PLACE_EXPR) -> str:
    """A grouping key that counts one community once: sibling master labels map to the longest one."""
    master_siblings("")  # loads the map
    pairs = sorted({(label.upper(), max([label.upper(), *others], key=len))
                    for label, others in (_MASTER_SIBLINGS or {}).items()})
    pairs = [(label, canon) for label, canon in pairs if label != canon]
    if not pairs:
        return expr

    def quoted(text: str) -> str:
        return "'" + text.replace("'", "''").replace("%", "%%") + "'"

    whens = " ".join(f"when {quoted(label)} then {quoted(canon)}" for label, canon in pairs)
    return f"(case upper(btrim({expr})) {whens} else {expr} end)"


_NUMBERED_LABELS: dict[str, tuple[str, str] | None] = {}


def _expanded(values) -> list[str]:
    names = []
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        names.append(text)
        alias = ALIASES.get(text.lower())
        if alias and alias not in names:
            names.append(alias)
    # DLD writes "Jumeirah Lakes Towers"; people (and ALIASES) write "Lake": JLT showed no sales (ACOT QA AI-019).
    for name in list(names):
        if alias := _CATALOG_LABELS.get(name.casefold()):
            if alias[0] not in names:
                names.append(alias[0])
        if re.search(r"\blake towers\b", name, re.I):
            plural = re.sub(r"(?i)\blake towers\b", "Lakes Towers", name)
            if plural not in names:
                names.append(plural)
    for name in list(names):
        # "Arabian Ranches 3" is stored as "ARABIAN RANCHES III": add the stored label of a numbered place.
        last = name.split()[-1].casefold() if name.split() else ""
        if (last.isdigit() and int(last) in _ROMAN) or last in _ROMAN_VALUES:
            key = name.casefold()
            if key not in _NUMBERED_LABELS:
                try:
                    _NUMBERED_LABELS[key] = exact_catalog_area(name)
                except Exception:
                    pass  # not cached: try again when the database is back
            stored = _NUMBERED_LABELS.get(key)
            if stored and stored[0].casefold() not in {n.casefold() for n in names}:
                names.append(stored[0])
    for name in list(names):
        for sibling in master_siblings(name):
            if sibling.casefold() not in {n.casefold() for n in names}:
                names.append(sibling)
    return names


def _likes(values: list[str]) -> list[str]:
    return ["%" + re.sub(r"([%_\\])", r"\\\1", value) + "%" for value in values]


def _official_areas(values) -> list[str]:
    names = _expanded(values)
    if not names:
        return []
    clause, extra = contains_place_sql(["label", "area", "master"], names)
    try:
        rows = fetch(
            f"""
            select distinct upper(area) as area, label, master
            from propai_places
            where level in ('area', 'master')
              and area is not null
              and {clause}
            """,
            tuple(extra),
        )
    except Exception:
        return asked_keys(names)
    found = []
    for row in rows or []:
        area = row.get("area")
        if not area:
            continue
        if any(
            is_numbered_sibling(name, str(row.get("label") or ""))
            or is_numbered_sibling(name, str(row.get("master") or ""))
            for name in names
        ):
            continue
        if area not in found:
            found.append(area)
    return found or asked_keys(names)


_PLACE_LABELS: list[str] | None = None


def place_named(text: str) -> str | None:
    """The community or area a question names ("in Dubai Marina", "JVC"), longest match first; None if none."""
    global _PLACE_LABELS
    if _PLACE_LABELS is None:
        try:
            rows = fetch("select distinct lower(btrim(label)) as n from propai_places where level in ('area', 'master')")
        except Exception:
            return None  # no database: do not guess
        labels = {row["n"] for row in rows if row.get("n") and len(row["n"]) >= 4}
        _PLACE_LABELS = sorted(labels | set(ALIASES), key=len, reverse=True)
    lowered = (text or "").lower()
    for label in _PLACE_LABELS:
        if re.search(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", lowered):
            # "Arabian Ranches 3" is the numbered master (stored as ... III), not the original.
            numbered = re.search(
                rf"(?<![a-z0-9]){re.escape(label)}[\s-]*([23])\b"
                r"(?!\s*-?\s*(?:bed|br|bhk|million|m\b|k\b|,\d))",
                lowered,
            )
            if numbered:
                sibling = f"{label} {'ii' if numbered.group(1) == '2' else 'iii'}"
                if sibling in _PLACE_LABELS:
                    return sibling.title().replace(" Iii", " III").replace(" Ii", " II")
            return ALIASES.get(label) or label.title()
    return None


_PHASE_NUMBER_WORDS = {
    word: number for number, word in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1
    )
}
_SPOKEN_PHASE = re.compile(r"\bphase[ -]+(" + "|".join(_PHASE_NUMBER_WORDS) + r")$", re.I)


_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}
_ROMAN_VALUES = {v.lower(): k for k, v in _ROMAN.items()}


def exact_catalog_area(text: str) -> tuple[str, str] | None:
    """Resolve a complete area name against PropAI's area and master-project labels."""
    name = " ".join(text.split()).strip(" .?!")
    aliases = _static_dubai_names()
    canonical = canonical_area_name(name, aliases=aliases)
    if len(canonical) < 3 or canonical.lower() in _WHOLE_MARKET:
        return None
    norm = _compact_place(canonical).upper()
    if not norm:
        return None
    keys = [norm] if norm.startswith("DUBAI") else [norm, f"DUBAI{norm}"]
    stored_label = _CATALOG_LABELS.get(canonical.casefold())
    if stored_label:
        keys.append(_compact_place(stored_label[0]).upper())
    if phase := _SPOKEN_PHASE.search(canonical):
        numbered = _compact_place(canonical[:phase.start()] + f"Phase {_PHASE_NUMBER_WORDS[phase[1].lower()]}").upper()
        keys.append(numbered)
        if not numbered.startswith("DUBAI"):
            keys.append(f"DUBAI{numbered}")
    if numeral := re.search(r"\s(\d{1,2}|i{1,3}|iv|vi{0,3}|ix|x)\s*$", canonical, re.I):
        # "Sobha Hartland 2" and "Sobha Hartland II" name the same place; the registry may use either form.
        token = numeral[1].lower()
        other = _ROMAN.get(int(token)) if token.isdigit() else str(_ROMAN_VALUES.get(token) or "")
        if other:
            swapped = _compact_place(canonical[:numeral.start()] + " " + other).upper()
            keys.extend(k for k in (swapped, f"DUBAI{swapped}") if k not in keys and not (k == f"DUBAI{swapped}" and swapped.startswith("DUBAI")))
    try:
        rows = fetch(
            "select label, level from public.propai_places "
            "where level in ('master', 'area') and norm = any(%s::text[]) "
            "order by array_position(%s::text[], norm), (level = 'master') desc, label limit 1",
            (keys, keys),
        )
    except Exception:
        return None
    if rows:
        label = rows[0]["label"]
        level = rows[0]["level"]
        if stored_label and level == stored_label[1] and label.casefold() == stored_label[0].casefold():
            return canonical, level
        titled = re.sub(r"\s(i{1,3}|iv|vi{0,3}|ix)$", lambda m: " " + m[1].upper(), label.title(), flags=re.I)
        return aliases.get(label.lower(), titled), rows[0]["level"]
    return None


def exact_sales_area(text: str) -> tuple[str, str] | None:
    """Resolve registry-specific labels without widening the project catalog."""
    label = " ".join(text.split()).strip(" .?!")
    if label.casefold() in _REGISTERED_SALE_MASTERS:
        return label, "master"
    return exact_catalog_area(label)


def _stamp_value(value) -> float:
    parsed = value if hasattr(value, "timestamp") else _handover(value)
    if parsed is None:
        return -1.0
    try:
        return float(parsed.timestamp())
    except (OSError, OverflowError, ValueError, TypeError):
        return -1.0


def _project_sort_key(project: dict, sort: str):
    price = project.get("price") or 0
    handover = project.get("handover_time")
    last_sale = project.get("last_sale") or project.get("last_sold_on")
    if sort == "priciest":
        return (price <= 0, -(price or 0), -_stamp_value(last_sale))
    if sort == "earliest_handover":
        return (handover is None, handover or datetime(2099, 12, 31))
    if sort == "latest_handover":
        return (handover is None, -_stamp_value(handover))
    if sort == "most_recent_sale":
        # Present market activity first — never rank on decade-old handover alone.
        return (
            last_sale is None,
            -_stamp_value(last_sale),
            price <= 0,
            price or 10**18,
        )
    if sort == "largest":
        size = project.get("size_max") or project.get("size_min") or 0
        return (size <= 0, -(size or 0))
    # cheapest (default price sort): budget fit, then freshest sale.
    return (price <= 0, price or 10**18, -_stamp_value(last_sale))


def _recent_best_key(project: dict) -> tuple:
    """Newest handover first, then latest recorded sale, then activity."""
    sales = 0.0
    try:
        sales = float(project.get("sales_count") or 0)
    except (TypeError, ValueError):
        sales = 0.0
    has_price = 1.0 if (project.get("price") or 0) > 0 else 0.0
    return (
        _stamp_value(project.get("handover_time") or project.get("handover")),
        _stamp_value(project.get("last_sale") or project.get("last_sold_on")),
        sales,
        has_price,
    )


def _more_mix(projects: list[dict], limit: int, rng=None) -> list[dict]:
    """Half the strongest remaining projects, half a random sample of the rest."""
    if len(projects) <= limit:
        return list(projects)
    rng = rng or random
    ranked = sorted(projects, key=_recent_best_key, reverse=True)
    best_n = max(1, (limit + 1) // 2)
    best = ranked[:best_n]
    rest = ranked[best_n:]
    rng.shuffle(rest)
    randoms = rest[: max(0, limit - len(best))]
    mixed = []
    extra = list(randoms)
    for item in best:
        mixed.append(item)
        if extra:
            mixed.append(extra.pop(0))
    mixed.extend(extra)
    return mixed[:limit]


def _bedroom_fit_key(project: dict, wanted: int) -> tuple:
    """Prefer exact / narrow bedroom ranges that include the requested count."""
    lo = project.get("bedroom_min")
    hi = project.get("bedroom_max")
    if lo is None:
        return (9, 99.0, 99.0)
    try:
        lo_f = float(lo)
        hi_f = float(hi) if hi is not None else lo_f
    except (TypeError, ValueError):
        return (9, 99.0, 99.0)
    exact = 0 if lo_f == hi_f == float(wanted) else 1
    span = hi_f - lo_f
    center = abs((lo_f + hi_f) / 2.0 - float(wanted))
    return (exact, span, center)


def _order_projects(
    projects: list[dict],
    sort: str,
    limit: int,
    skip_names=None,
    rng=None,
    prefer_bedrooms=None,
    skip_field="name",
) -> list[dict]:
    skip = {
        str(name).strip().lower()
        for name in (skip_names or [])
        if str(name or "").strip()
    }
    remaining = [
        project for project in projects
        if str(project.get(skip_field) or "").strip().lower() not in skip
    ]
    if prefer_bedrooms is not None:
        wanted = int(prefer_bedrooms)
        if sort == "more":
            remaining.sort(key=lambda project: _bedroom_fit_key(project, wanted))
            return _more_mix(remaining, limit, rng=rng)
        remaining.sort(
            key=lambda project: (
                _bedroom_fit_key(project, wanted),
                _project_sort_key(project, sort),
            )
        )
        return remaining[:limit]
    if sort == "more":
        return _more_mix(remaining, limit, rng=rng)
    remaining.sort(key=lambda project: _project_sort_key(project, sort))
    return remaining[:limit]


_APARTMENT_TYPES = {
    "apartment", "apartments", "flat", "flats", "unit", "units",
}


def _propai_rejects_filters(filters: dict) -> bool:
    """True when a filter has no column on Prop-AI project rows.

    Apartment is the default residential stock here, so that type is not a
    reject. Villa / townhouse / size still fall through to the older table.
    """
    if filters.get("min_size") or filters.get("max_size"):
        return True
    types = [
        str(item).strip().lower()
        for item in (filters.get("property_types") or [])
        if str(item).strip()
    ]
    if not types:
        return False
    return any(
        item not in _APARTMENT_TYPES and item.rstrip("s") not in {"apartment", "flat", "unit", "villa", "townhouse"}
        for item in types
    )


def _browse_sale_filters(filters: dict) -> list[str]:
    kinds = {str(t).strip().lower().rstrip("s") for t in (filters.get("property_types") or [])}
    clauses = []
    if filters.get("verify_apartment_type") and kinds & {"apartment", "flat"}:
        clauses.append("property_sub_type_en = 'Flat'")
    if "villa" in kinds:
        clauses.append(VILLA_SALE_SQL)
    if "townhouse" in kinds:
        clauses.append(townhouse_sale_sql("propai_sales"))
    if not clauses:
        return ["development_status = 'Existing'"] if filters.get("verify_recommendation_scope") and filters.get("ready_only") else []
    scope = ["(" + " or ".join(clauses) + ")"]
    if filters.get("ready_only"):
        scope.append("development_status = 'Existing'")
    return scope


def browse_projects_near_budget(
    filters: dict,
    limit: int = 8,
    sort: str = DEFAULT_PROJECT_SORT,
    skip_names=None,
) -> tuple[list[dict], int, dict | None]:
    """Run agent_projects; if a max budget yields nothing, return cheapest above it.

    Third value is None on a normal hit, or a small meta dict on budget miss:
    {budget_miss, asked_max_price, lowest_price}.
    """
    rows, total = agent_projects(
        filters, limit=limit, sort=sort, skip_names=skip_names
    )
    asked_max = filters.get("max_price")
    # A nonempty result set with no remaining page is not a budget miss.
    if (rows or total or asked_max is None or filters.get("strict_developer") or filters.get("strict_budget")
            or (filters.get("exclusive_max_price") and not filters.get("allow_related_results"))):
        return rows, total, None
    loose = {
        key: value
        for key, value in (filters or {}).items()
        if key not in {"max_price", "min_price"}
    }
    near, near_total = agent_projects(
        loose, limit=limit, sort="cheapest", skip_names=skip_names
    )
    lowest = None
    if near and near[0].get("price") is not None:
        try:
            lowest = int(near[0]["price"])
        except (TypeError, ValueError):
            lowest = None
    return near, near_total, {
        "budget_miss": True,
        "asked_max_price": int(asked_max) if asked_max is not None else None,
        "lowest_price": lowest,
    }


_UNIFIED_CATALOG_FROM = """(
                select key, location_key, name, developer, developer_group, area, master_project,
                       offplan_status, status_group, development_status, end_date, description,
                       null::numeric as agent_price_from,
                       null::int as agent_bed_min,
                       null::int as agent_bed_max,
                       null::text as agent_handover,
                       is_plot
                from propai_projects
                union all
                select
                  'agent_project_' || l.id::text as key,
                  null::text as location_key,
                  l.details->>'projectName' as name,
                  l.details->>'developerName' as developer,
                  l.details->>'developerName' as developer_group,
                  l.details->>'community' as area,
                  l.details->>'community' as master_project,
                  case when l.details->>'status' = 'off_plan' then 'On Sale' else 'Ready' end as offplan_status,
                  case when l.details->>'status' = 'ready' then 'Completed' else 'Under construction' end as status_group,
                  case when l.details->>'status' = 'ready' then 'COMPLETED' else 'UNDER_CONSTRUCTION' end as development_status,
                  null::timestamp as end_date,
                  l.details->>'description' as description,
                  (select min((u->>'priceFrom')::numeric) from jsonb_array_elements(coalesce(l.details->'unitTypes', '[]'::jsonb)) u where (u->>'priceFrom') ~ '^[0-9]+$') as agent_price_from,
                  (select min(case u->>'type' when 'studio' then 0 when '1br' then 1 when '2br' then 2 when '3br' then 3 when '4br' then 4 when '5br' then 5 end) from jsonb_array_elements(coalesce(l.details->'unitTypes', '[]'::jsonb)) u) as agent_bed_min,
                  (select max(case u->>'type' when 'studio' then 0 when '1br' then 1 when '2br' then 2 when '3br' then 3 when '4br' then 4 when '5br' then 5 end) from jsonb_array_elements(coalesce(l.details->'unitTypes', '[]'::jsonb)) u) as agent_bed_max,
                  l.details->>'handover' as agent_handover,
                  false as is_plot
                from acot.agent_listings l
                where l.status = 'live'
                  and coalesce(l.details->>'projectName', '') <> ''
            ) propai_projects"""


def agent_projects(
    filters: dict,
    limit: int = 8,
    sort: str = DEFAULT_PROJECT_SORT,
    skip_names=None,
    photos: bool = True,
) -> tuple[list[dict], int]:
    """New-data projects in the old project-row shape. Empty when a filter the new rows cannot answer is set.
    photos=False leaves photos to the caller (attach_photos_by_key), for a caller that keeps only a few rows."""
    if _propai_rejects_filters(filters):
        return [], 0
    parts, params = ["coalesce(name, '') <> ''"], []
    verify_scope = filters.get("verify_recommendation_scope") is True
    if verify_scope:
        parts.append("not is_plot and nullif(btrim(location_key), '') is not null")
        parts.append("upper(coalesce(development_status, '')) <> 'CANCELLED' and upper(coalesce(status_group, '')) <> 'CANCELLED'")
        if filters.get("catalog_keys"):
            parts.append("key = any(%s)")
            params.append(list(filters["catalog_keys"]))
    if filters.get("key"):
        parts.append("key = %s")
        params.append(filters["key"])
    area_targets = filters.get("catalog_area_targets") or ()
    communities = _expanded(filters.get("communities"))
    if communities:
        level = filters.get("catalog_place_level")
        if area_targets or level in {"master", "area"}:
            exact_groups = {}
            for label, target_level in area_targets:
                if target_level not in {"master", "area"}:
                    return [], 0
                exact_groups.setdefault(target_level, []).append(label)
            if not area_targets:
                exact_groups[level] = communities
            clauses = []
            for target_level, labels in exact_groups.items():
                keys = asked_keys(_expanded(labels) if area_targets else labels)
                aliases = [
                    f"{name.upper()} ({alias.upper()})" for alias, name in ALIASES.items()
                    if alias.isalpha() and len(alias) <= 5 and name.upper() in keys
                ]
                column = "coalesce(nullif(btrim(master_project), ''), area)" if target_level == "master" else "area"
                clauses.append(f"upper(btrim({column})) = any(%s::text[])")
                params.append(keys + aliases)
            parts.append("(" + " or ".join(clauses) + ")" if area_targets else clauses[0])
        else:
            clause, extra = contains_place_sql(["master_project", "area", "name"], communities)
            parts.append(clause)
            params.extend(extra)
    developers = [str(name).strip() for name in (filters.get("developers") or []) if str(name).strip()]
    strict_developer = bool(developers and filters.get("strict_developer"))
    if strict_developer:
        parts.append("upper(btrim(developer_group)) = any(%s::text[]) and nullif(btrim(developer), '') is not null")
        params.append([developer.upper() for developer in developers])
    elif developers:
        parts.append("(developer ilike any(%s::text[]) or developer_group ilike any(%s::text[]))")
        params.extend([_likes(developers)] * 2)
    name = str(filters.get("name") or "").strip()
    tokens = [token for token in re.findall(r"[a-z0-9]+", name.lower()) if token not in {"by", "at", "the", "of", "in", "and", "a"}]
    for token in tokens:
        parts.append("name ilike %s")
        params.append(_likes([token])[0])
    sale_filters = _browse_sale_filters(filters)
    if filters.get("handover_year") is not None:
        parts.append("extract(year from end_date) = %s")
        params.append(int(filters["handover_year"]))
    if filters.get("offplan_only") and not filters.get("ready_only"):
        parts.append("upper(coalesce(development_status, '')) = any(%s)")
        params.append(list(_OFF_PLAN_STATUSES))
        parts.append("coalesce(offplan_status,'') not ilike '%%ready%%' and coalesce(status_group,'') <> 'Completed'")
    prefer_waterfront = filters.get("waterfront") == "preferred"
    if filters.get("waterfront"):
        # Require evidence on the actual residential project. A developer's
        # portfolio or a matching community name does not establish the feature.
        waterfront_keys = """select p.key from public.propai_projects p join rag.chunks c using (location_key)
            where p.usage = 'Residential' and c.chunk_type in ('description','highlights')
            and c.tsv @@ plainto_tsquery('english','waterfront')
            and c.text ~* '\\mwaterfront[ -]+(living|residen|villa|home|apartment|development|project|location|property|tower|community)'
        """
        if not prefer_waterfront:
            parts.append(f"key in ({waterfront_keys})")
        if filters.get("offplan_only") and not prefer_waterfront:
            parts.append("end_date >= current_date")
    first, last = filters.get("handover_year_min"), filters.get("handover_year_max")
    if first is not None or last is not None:
        # end_date 0001-01-01 is a placeholder, not a handover.
        parts.append("end_date >= make_date(%s, 1, 1)")
        params.append(int(first) if first is not None else 1990)
        if last is not None:
            parts.append("end_date < make_date(%s, 1, 1)")
            params.append(int(last) + 1)
    if filters.get("ready_only") and verify_scope:
        parts.append(
            "(status_group = 'Completed' or development_status = 'FINISHED' "
            "or development_status ilike '%%complet%%' or development_status ilike '%%exist%%' "
            "or offplan_status ilike '%%ready%%')"
        )
        parts.append("coalesce(offplan_status, '') !~* 'off[ -]?plan'")
    elif filters.get("ready_only"):
        # Ready = already completed / handed over — not only rows whose status
        # text happens to contain "ready" (most JVC towers use other labels).
        # Escape % for psycopg (%% → literal %).
        parts.append(
            "("
            "("
            "offplan_status ilike '%%ready%%' "
            "and offplan_status not ilike '%%off-plan%%'"
            ") or ("
            "status_group = 'Completed' or development_status = 'FINISHED'"
            " or development_status ilike '%%complet%%'"
            " or development_status ilike '%%exist%%'"
            ") or ("
            "end_date is not null and end_date::date <= current_date"
            " and coalesce(offplan_status, '') not ilike '%%off-plan%%'"
            ")"
            ")"
        )
    where = " and ".join(parts)
    if sort not in _PROJECT_SORTS:
        sort = DEFAULT_PROJECT_SORT
    # Ready / budget browses must surface present sales activity, not old end_dates.
    if (
        sort == DEFAULT_PROJECT_SORT
        and (filters.get("ready_only") or filters.get("max_price") is not None)
    ):
        sort = "most_recent_sale"
    if name:
        ranked = "lower(name) = lower(%s) desc, length(name), name"
    elif sort in {"latest_handover", "more"}:
        ranked = "end_date desc nulls last, name"
    elif sort == "earliest_handover":
        ranked = "end_date asc nulls last, name"
    else:
        # most_recent_sale / cheapest / etc. re-ranked after sale facts attach.
        ranked = "name"
    query_params = [*params, name] if name else list(params)
    # A price filter (min / max) is decided in SQL from each project's recent median sale price, so it looks at every
    # project. Without this the 200 candidates were the first 200 by name and everything after "Ag..." was never seen.
    band_join, band_params, band_select = "", [], ""
    lo, hi = filters.get("min_price"), filters.get("max_price")
    exclusive_max = filters.get("exclusive_max_price", False)
    if lo is not None or hi is not None or sale_filters or verify_scope:
        median = "percentile_cont(0.5) within group (order by sale_price)"
        band_where = [
            CLEAN_SALE, "coalesce(project_name_prop_ai, '') <> ''",
            "nullif(btrim(location_key_project), '') is not null",
            f"instance_date >= current_date - interval '{int(RECENT_SALE_MONTHS)} months'",
            *sale_filters,
        ]
        having = []
        if filters.get("bedrooms") is not None:
            band_where.append("bedrooms = %s")
            band_params.append(int(float(filters["bedrooms"])))
        if lo is not None:
            having.append(f"{median} >= %s")
            band_params.append(lo)
        if hi is not None:
            having.append(f"{median} {'<' if exclusive_max else '<='} %s")
            band_params.append(hi)
        # Project names can repeat across communities. Use the same identity for
        # the eligibility join, count and displayed sale facts.
        band_having = f"having {' and '.join(having)}" if having else ""
        band_join = (
            # materialized: otherwise a narrow project filter (one handover year) recomputes these medians per project, for minutes
            f"join (with b as materialized (select upper(location_key_project) as band_key, {median} as band_price from propai_sales "
            f"where {' and '.join(band_where)} group by 1 {band_having}) select * from b) band "
            "on band.band_key = upper(propai_projects.location_key)"
        )
        band_select = ", band_price"
        if sort == "priciest":
            ranked = "band_price desc nulls last, name"
        elif sort == "cheapest":
            ranked = "band_price asc nulls last, name"
    distinct_project = "upper(location_key)" if area_targets else "upper(name)"
    # Python eligibility checks must see the entire candidate set. For a plain
    # catalog browse, keep the bounded fetch but make room for prior pages.
    filter_after_fetch = bool(communities or area_targets or verify_scope or filters.get("ready_only")
                              or filters.get("bedrooms") is not None or lo is not None or hi is not None)
    sort_features = filters.get("metro") or filters.get("near_area") or prefer_waterfront
    fetch_limit = None if filter_after_fetch or sort_features else max(200, limit + len(skip_names or ()))
    limit_sql = "" if fetch_limit is None else "limit %s"
    if fetch_limit is not None:
        query_params.append(fetch_limit)
    if area_targets:
        ranked += ", location_key"
    # Sale availability and construction completion are different catalogue fields.
    # Carry the existing readiness proof to review without altering public card data.
    completion_fields = ("status_group, development_status,"
                         if filters.get("offplan_only") or (
                             filters.get("ready_only") and (verify_scope or filters.get("strict_budget"))) else "")
    rows = fetch(
        f"""
        select key, location_key, name, developer, area, master_project, offplan_status, end_date, description,
               {completion_fields} agent_price_from, agent_bed_min, agent_bed_max, agent_handover
        from (
            select distinct on ({distinct_project})
                   key, location_key, name, developer, area, master_project, offplan_status, end_date,
                   {completion_fields} left(description, 400) as description,
                   agent_price_from, agent_bed_min, agent_bed_max, agent_handover{band_select}
            from {_UNIFIED_CATALOG_FROM}
            {band_join}
            where {where}
            order by {distinct_project},
                     (key like 'agent_project_%%' or exists (select 1 from propai_project_images i where i.project_key = propai_projects.key)) desc,
                     (developer is not null) desc, name
        ) unique_projects
        order by {ranked}
        {limit_sql}
        """,
        tuple([*band_params, *query_params]),
    )
    if not rows:
        return [], 0
    projects = []
    for row in rows:
        agent_price = row.get("agent_price_from")
        asking_price = int(round(float(agent_price))) if agent_price is not None else None
        projects.append({
            "id": row["key"],
            "name": row.get("name"),
            "developer_name": row.get("developer"),
            "community": row.get("master_project") or row.get("area"),
            "sub_community": row.get("area"),
            "city": "Dubai",
            "price": asking_price,
            "price_kind": "asking" if asking_price is not None else None,
            "bedroom_min": row.get("agent_bed_min"),
            "bedroom_max": row.get("agent_bed_max"),
            "status": row.get("offplan_status"),
            "project_status": row.get("offplan_status"),
            "handover_time": _handover(row.get("end_date")) or row.get("agent_handover"),
            "description": row.get("description"),
            "photos": [],
            "source": "agent_listing" if str(row["key"]).startswith("agent_project_") else "propai",
            "size_min": None,
            "size_max": None,
            "property_types": None,
            "brochure_url": None,
        })
    bedrooms = filters.get("bedrooms")
    scoped = verify_scope or strict_developer or bool(sale_filters)
    for project, row in zip(projects, rows):
        key = row.get("location_key")
        project["location_key"] = key if key and key.strip() else None
        if scoped:
            project["sale_evidence_scoped"] = True
    _add_sale_facts(projects, bedrooms=bedrooms, by_location=True, sale_filters=sale_filters)
    if verify_scope:
        # Certify the actual recorded-sales cohort, including the bedroom category;
        # missing statistics from the catalog enrichment are not eligible.
        projects = [
            row for row in projects if row.get("price_kind") == "recent_sale" and row.get("price")
            and (row.get("last_sold_on") or row.get("last_sale"))
            and (bedrooms is None or row.get("bedroom_min") == row.get("bedroom_max") == int(bedrooms))
        ]
    if communities:
        projects = drop_numbered_siblings(projects, communities)
        # Soft reject only: drop rows that clearly name a *different* marketing
        # place (e.g. Dubai South on a JVC ask). Do not require the marketing
        # name inside DLD area codes — that emptied real JVC/Marina lists.
        allowed = set(asked_keys(_expanded(communities)))
        checked_official = False
        rivals = {
            asked_keys([proper])[0]
            for proper in _static_dubai_names().values()
            if proper and asked_keys([proper])
        }
        rivals -= allowed
        # Ignore short tokens (JLT, DIFC) — too many false conflicts.
        rivals = {key for key in rivals if len(key) >= 10}
        if rivals:
            kept = []
            for project in projects:
                blob_n = " ".join(
                    str(project.get(field) or "")
                    for field in ("community", "sub_community", "name")
                ).upper()
                blob_n = " ".join(blob_n.split())
                if any(key in blob_n for key in allowed if len(key) >= 5):
                    kept.append(project)
                    continue
                # Official aliases can only rescue a row we would otherwise drop.
                # Resolve them once on the first potential conflict.
                if not any(rival in blob_n for rival in rivals):
                    kept.append(project)
                    continue
                if not checked_official:
                    allowed.update(asked_keys(_official_areas(communities)))
                    rivals -= allowed
                    checked_official = True
                    if any(key in blob_n for key in allowed if len(key) >= 5):
                        kept.append(project)
            projects = kept
    if bedrooms is not None:
        wanted = int(bedrooms)
        projects = [
            project for project in projects
            if project.get("bedroom_min") is not None
            and float(project["bedroom_min"]) <= wanted <= float(project.get("bedroom_max") or wanted)
        ]
    if filters.get("min_price") is not None or filters.get("max_price") is not None:
        lo = filters.get("min_price")
        hi = filters.get("max_price")
        projects = [
            project for project in projects
            if project.get("price")
            and (lo is None or project["price"] >= lo)
            and (hi is None or project["price"] < hi or (not exclusive_max and project["price"] == hi))
            # Budget answers only from recent recorded sales — never stale catalog.
            and (project.get("last_sold_on") or project.get("last_sale"))
        ]
    elif filters.get("ready_only"):
        # Ready list without budget: still prefer projects with present-window sales.
        with_sales = [
            project for project in projects
            if project.get("last_sold_on") or project.get("last_sale")
        ]
        if with_sales:
            projects = with_sales
    if filters.get("metro"):
        from app.retrieval.metro import nearest

        pins = fetch("""select key, latitude, longitude from public.propai_projects
                        where key = any(%s) and latitude between 24.6 and 25.5
                        and longitude between 54.8 and 55.8""", ([p["id"] for p in projects],))
        stations = {p["key"]: nearest(float(p["latitude"]), float(p["longitude"]), 1)[0] for p in pins}
        if filters["metro"] != "preferred":
            projects = [p for p in projects if p["id"] in stations]
        for project in projects:
            if project["id"] in stations:
                project["metro_station"] = stations[project["id"]]
    # Count after eligibility, before excluding previously displayed projects.
    total = len(projects)
    if fetch_limit is not None and len(rows) == fetch_limit:
        count = fetch(
            f"select count(distinct {distinct_project})::int as n from {_UNIFIED_CATALOG_FROM} {band_join} where {where}",
            tuple([*band_params, *params]),
        )
        total = count[0]["n"] if count else total
    for project in projects:
        for key in ("bedroom_min", "bedroom_max"):
            if project.get(key) is not None:
                project[key] = int(float(project[key]))

    near_area = (filters.get("near_area") or "").casefold()
    projects = _order_projects(
        projects,
        sort,
        len(projects) if sort_features else limit,
        skip_names=skip_names,
        prefer_bedrooms=filters.get("bedrooms"),
        skip_field="location_key" if area_targets else "name",
    )
    if near_area:
        projects.sort(key=lambda p: (p.get("community") or "").casefold() != near_area)
    if prefer_waterfront:
        waterfront = {r["key"] for r in fetch(waterfront_keys)}
        projects.sort(key=lambda p: p["id"] not in waterfront)
    if filters.get("metro"):
        projects.sort(key=lambda p: p.get("metro_station", {}).get("km", float("inf")))
    if sort_features:
        projects = projects[:limit]
    if filters.get("waterfront") or filters.get("metro") or filters.get("offplan_only"):
        from app.retrieval.evidence_capture import record_evidence

        record_evidence("catalog_project_features", {
            "off_plan": bool(filters.get("offplan_only")),
            "waterfront": "Residential project description or highlights describe a waterfront development"
                          if filters.get("waterfront") and not prefer_waterfront else None,
            "handover_basis": "Estimated project dates, not guaranteed delivery",
            "distance_basis": "Approximate straight-line km from project pin to nearest mapped station, not walking distance"
                              if filters.get("metro") else None,
            "projects": [{"key": p["id"], "name": p["name"], "community": p["community"],
                          "status": p["project_status"], "station": p.get("metro_station"),
                          "estimated_handover": p["handover_time"]} for p in projects[:15]],
        })
    # Rental facts are display evidence, never a catalog sort or filter input.
    if verify_scope and filters.get("match_rental_type"):
        _add_rent_yield(projects, bedrooms=bedrooms, property_type=filters["property_type"])
    elif not scoped or verify_scope:
        _add_rent_yield(projects, bedrooms=bedrooms)
    if photos:
        _attach_photos(projects)
    _attach_brochures(projects)
    if completion_fields and projects:
        from app.retrieval.evidence_capture import record_evidence

        selected = {p["id"] for p in projects[:15]}
        status = {r["key"]: r for r in rows if r["key"] in selected}
        record_evidence("catalog_project_completion", [
            {field: status[p["id"]].get(field) for field in
             ("key", "name", "status_group", "development_status", "offplan_status")}
            for p in projects[:15] if p["id"] in status
        ])
    for project in projects:
        # The app's project page is keyed by the catalog key; the agent id is a one-way hash of it.
        if not scoped and not area_targets:
            project.pop("location_key", None)
        project["key"] = project["id"]
        project["id"] = _agent_id(str(project["id"]))
    return projects, total


def recent_sales(name, limit: int = 8, per_project: int = 5, offset: int = 0, *, months=None, year=None, month=None, bedrooms=None) -> dict:
    """Recent recorded sales for the named projects.

    Newest sale first overall (bi-daily loads stay on top). Each project still
    contributes its own newest page so one active project cannot crowd others out.
    """
    raw = name if isinstance(name, (list, tuple)) else [name]
    projects = []
    for item in raw:
        text = " ".join(str(item or "").split())
        if len(text) < 3:
            continue
        for key in (text,):
            upper = key.upper()
            if upper not in projects:
                projects.append(upper)
        # Catalog titles like "The Woods at Sobha Sanctuary" are stored as
        # short sale names ("THE WOODS") under the same master.
        row = _exact_project_row(text)
        if row:
            short = _short_project_sale_alias(row.get("name"))
            if short and short.upper() not in projects:
                projects.append(short.upper())
        if len(projects) >= max(limit * 2, 8):
            break
    if not projects:
        return {"count": 0, "sales": []}
    per = max(1, min(int(per_project or 5), 8))
    start = max(0, int(offset or 0))
    window_parts, window_params = _sale_date_window(months, year, month)
    if bedrooms is not None:
        window_parts.append("bedrooms = %s")
        window_params = (*window_params, bedrooms)
    window_sql = " and " + " and ".join(window_parts) if window_parts else ""
    rows = fetch(
        f"""
        select project, sold_on, price, bedrooms, size_sqft, property_type
        from (
            select project_name_prop_ai as project,
                   instance_date as sold_on,
                   sale_price::bigint as price,
                   bedrooms,
                   round(procedure_area_sqft)::int as size_sqft,
                   property_type_en as property_type,
                   row_number() over (
                       partition by upper(project_name_prop_ai)
                       order by instance_date desc nulls last
                   ) as rn
            from propai_sales
            where {CLEAN_SALE}
              and upper(project_name_prop_ai) = any(%s){window_sql}
        ) ranked
        where rn > %s and rn <= %s
        order by sold_on desc nulls last
        """,
        (projects, *window_params, start, start + per),
    )
    sales = []
    for row in rows or []:
        sold = row.get("sold_on")
        sales.append({
            "project": row.get("project"),
            "date": sold.isoformat() if hasattr(sold, "isoformat") else (str(sold)[:10] if sold else None),
            "price": None if row.get("price") is None else int(row["price"]),
            "bedrooms": None if row.get("bedrooms") is None else int(float(row["bedrooms"])),
            "size_sqft": None if row.get("size_sqft") is None else int(row["size_sqft"]),
            "property_type": row.get("property_type"),
        })
    # Defense in depth if the driver drops the outer order.
    sales.sort(key=lambda sale: str(sale.get("date") or ""), reverse=True)
    return {"count": len(sales), "sales": sales}


def _exact_project_row(place: str | None) -> dict | None:
    """Catalog project row when `place` matches one Prop-AI project name."""
    text = str(place or "").strip()
    if len(text) < 2:
        return None
    try:
        rows = fetch(
            """
            select name, master_project
            from propai_projects
            where coalesce(name, '') <> ''
              and upper(btrim(name)) = upper(btrim(%s))
            limit 1
            """,
            (text,),
        )
    except Exception:
        return None
    if rows and rows[0].get("name"):
        return {
            "name": str(rows[0]["name"]).strip(),
            "master_project": (
                str(rows[0].get("master_project") or "").strip() or None
            ),
        }
    return None


def _short_project_sale_alias(name: str | None) -> str | None:
    """'The Woods at Sobha Sanctuary' → 'The Woods' (sale-table short title)."""
    text = str(name or "").strip()
    lowered = text.lower()
    for sep in (" at ", " by ", " - ", " – "):
        idx = lowered.find(sep)
        if idx >= 3:
            short = text[:idx].strip()
            if len(short) >= 3:
                return short
    return None


def _named_project_sales_clause(project_row: dict) -> tuple[str, list]:
    """Match catalog project sales, including short sale-table aliases + master."""
    name = str(project_row.get("name") or "").strip()
    master = str(project_row.get("master_project") or "").strip()
    short = _short_project_sale_alias(name)
    if short and master and short.lower() != name.lower():
        return (
            "("
            "upper(btrim(project_name_prop_ai)) = upper(btrim(%s))"
            " or ("
            "upper(btrim(project_name_prop_ai)) = upper(btrim(%s))"
            " and upper(btrim(coalesce(master_project_prop_ai, ''))) = upper(btrim(%s))"
            ")"
            ")",
            [name, short, master],
        )
    return ("upper(btrim(project_name_prop_ai)) = upper(btrim(%s))", [name])


def _sale_date_window(months=None, year=None, month=None):
    parts, params = [], []
    if year is not None:
        parts.append("extract(year from instance_date) = %s")
        params.append(int(year))
        if month is not None:
            parts.append("extract(month from instance_date) = %s")
            params.append(int(month))
    elif months is not None:
        parts.append(f"instance_date >= {DUBAI_TODAY_SQL} - (%s * interval '1 month')")
        params.append(max(1, min(int(months), 1200)))
    from app.retrieval.evidence_capture import record_evidence

    # The window is a bound parameter, invisible in the SQL text the answer check sees.
    record_evidence("sale_date_window", {"year": year, "month": month, "last_months": params[-1] if months is not None and year is None else None,
                                         "date_column": "instance_date (registration date)"})
    return parts, params


def _cohort_sales_scope(scope: dict, place, *, catalog_place_level=None) -> tuple[list, list]:
    """Reuse the exact dated cohort filters when listing its records."""
    parts, params = [], []
    registered_master = _REGISTERED_SALE_MASTERS.get(str(place or "").strip().casefold())
    if registered_master:
        parts.append("upper(btrim(master_project_prop_ai)) = %s")
        params.append(registered_master)
    elif place and catalog_place_level == "master":
        clause, values = sales_place_sql(_expanded([place]))
        parts.append(clause)
        params.extend(values)
    elif place and catalog_place_level == "area":
        parts.append("upper(btrim(area_name_prop_ai)) = any(%s::text[])")
        params.append(asked_keys(_expanded([place])))
    elif place and str(place).casefold() != "dubai":
        parts.append("(upper(area_name_prop_ai) = upper(%s) or upper(master_project_prop_ai) = any(%s::text[]))")
        params.extend([place, [str(place).upper(), *master_siblings(place)]])
    if scope.get("date_from"):
        parts.append("instance_date >= %s")
        params.append(scope["date_from"])
    if scope.get("date_to"):
        parts.append("instance_date < %s")
        params.append(scope["date_to"])
    if scope.get("apartments"):
        parts.append("property_sub_type_en = 'Flat'")
    if scope.get("status") in {"Existing", "Off-Plan"}:
        parts.append("development_status = %s")
        params.append(scope["status"])
    if scope.get("repeat_sales") is True:
        # Existing repeat-sale evidence fields, not a developer/status proxy.
        parts.extend(("num_times_sold >= 2", "last_sale_date < instance_date"))
    parts.append("price_per_sqft > 0" if scope.get("metric") == "psf" else "sale_price > 0")
    return parts, params


def _named_townhouse_development(table: str) -> str:
    """Link generic Villa records only to catalog projects designated as townhouses: by name, or by the
    official DLD project description ("492 Townhouses (G+1)"). DLD registers townhouse sales as Villa."""
    return f"""exists (
        select 1 from propai_projects townhouse
        where townhouse.location_key = {table}.location_key_project
          and not townhouse.is_plot
          and (townhouse.name ~* '\\mtownhouses?\\M' or townhouse.description ~* '\\mtownhouses?\\M')
    )"""


# One definition of each home type over recorded sales, shared by search, statistics and recommendations.
VILLA_SALE_SQL = ("(property_sub_type_en = 'Villa' or "
                  "(property_type_en = 'Villa' and nullif(btrim(property_sub_type_en), '') is null))")


def townhouse_sale_sql(table: str = "propai_sales") -> str:
    """Townhouse sales: explicitly typed, or villa records of a development designated as townhouses."""
    return (f"(property_sub_type_en ilike '%%townhouse%%' or lower(btrim(property_type)) = 'townhouse'"
            f" or ({VILLA_SALE_SQL} and {_named_townhouse_development(table)}))")


def latest_sales(
    place=None,
    limit: int = 8,
    offset: int = 0,
    bedrooms=None,
    year: int | None = None,
    month: int | None = None,
    *,
    catalog_place_level: str | None = None,
    sales_scope: dict | None = None,
    months: int | None = None,
    project_key: str | None = None,
    max_price: int | None = None,
    exclusive_max_price: bool = False,
    property_type: str | None = None,
    count_only: bool = False,
    statistic: str | None = None,
    statistics: tuple[str, ...] = (),
    price_extreme: str | None = None,
    order: str | None = None,
    include_record_identity: bool = False,
    building_name: str | None = None,
    sales_group_by: str | None = None,
) -> dict:
    """Newest recorded sales, optionally limited to one Dubai area or project name."""
    cap = max(1, min(int(limit or 8), 15))
    start = max(0, int(offset or 0))
    parts = [
        CLEAN_SALE,
        "instance_date is not null",
    ]
    if not (catalog_place_level or project_key or property_type or count_only or statistic or str(place or "").casefold() == "dubai"):
        parts.append("coalesce(project_name_prop_ai, '') <> ''")
    params: list = []
    text = str(place or "").strip()
    if text.casefold() == "dubai":
        text = ""
    registered_master = _REGISTERED_SALE_MASTERS.get(text.casefold())
    project_row = _exact_project_row(text) if text and not catalog_place_level and not project_key and not registered_master else None
    if project_row and project_row.get("master_project") and (
        " ".join(project_row["name"].upper().split()) == " ".join(project_row["master_project"].upper().split())
    ):
        # A record named like its own community ("Dubai Marina" inside the Dubai Marina master project) is the
        # community's namesake, not one building: the sales wanted are the whole community's.
        project_row = None
    if project_key:
        parts.extend(["location_key_project = %s", _SITE_LAND])
        params.extend([project_key, project_key])
        building_name = building_name or (sales_scope or {}).get("building_name")
        if building_name:
            parts.append("upper(btrim(building_name_prop_ai)) = %s")
            params.append(building_name)
        if sales_scope:
            extra_parts, extra_params = _cohort_sales_scope(sales_scope, None)
            parts.extend(extra_parts)
            params.extend(extra_params)
    elif sales_scope:
        extra_parts, extra_params = _cohort_sales_scope(sales_scope, text, catalog_place_level=catalog_place_level)
        parts.extend(extra_parts)
        params.extend(extra_params)
    elif registered_master:
        parts.append("upper(btrim(master_project_prop_ai)) = %s")
        params.append(registered_master)
    elif project_row:
        # Named project (AC3 / The Woods at Sobha Sanctuary): keep building/plot
        # sales and resolve short sale-table titles under the same master.
        clause, extra = _named_project_sales_clause(project_row)
        parts.append(clause)
        params.extend(extra)
    else:
        parts.append(
            "(procedure_area_sqft is null or procedure_area_sqft between 50 and 100000)"
        )
        if text and catalog_place_level == "master":
            clause, extra = sales_place_sql(_expanded([text]))
            parts.append(clause)
            params.extend(extra)
        elif text and catalog_place_level == "area":
            parts.append("upper(btrim(area_name_prop_ai)) = any(%s::text[])")
            params.append(asked_keys(_expanded([text])))
        elif text:
            clause, extra = contains_place_sql(
                ["area_name_prop_ai", "master_project_prop_ai", "project_name_prop_ai"],
                _expanded([text]),
            )
            parts.append(clause)
            params.extend(extra)
    if bedrooms is not None and bedrooms != "":
        try:
            parts.append("bedrooms = %s")
            params.append(int(float(bedrooms)))
        except (OverflowError, TypeError, ValueError):
            pass
    if type(max_price) is int and max_price > 0:
        parts.append("sale_price < %s" if exclusive_max_price else "sale_price <= %s")
        params.append(max_price)
    if property_type == "townhouse" and (sales_scope or {}).get("townhouse_catalog_scope"):
        parts.append(townhouse_sale_sql("propai_sales"))
    elif property_type in {"villa", "townhouse"}:
        parts.extend(_browse_sale_filters({"property_types": [property_type]}))
    elif property_type == "apartment":
        parts.append("property_sub_type_en = 'Flat'")
    elif property_type is not None:
        raise ValueError("Unsupported transaction property type")
    if year is not None and month is not None:
        parts.append("extract(year from instance_date) = %s")
        parts.append("extract(month from instance_date) = %s")
        params.extend([int(year), int(month)])
    elif year is not None:
        parts.append("extract(year from instance_date) = %s")
        params.append(int(year))
    if year is None and months is not None:
        window_parts, window_params = _sale_date_window(months)
        parts.extend(window_parts)
        params.extend(window_params)
    if count_only or statistic or statistics:
        measures = {
            "median": "percentile_cont(0.5) within group (order by sale_price)",
            "median_floor_area": "percentile_cont(0.5) within group (order by procedure_area_sqft)",
            "median_price_per_sqft": "percentile_cont(0.5) within group (order by sale_price::numeric / nullif(procedure_area_sqft, 0))",
            "mean": "avg(sale_price)",
            "highest": "max(sale_price)",
            "cheapest": "min(sale_price)",
        }
        if {statistic, *statistics} & {"median_price_per_sqft", "median_floor_area"}:
            parts.append("procedure_area_sqft > 0")
        measure = f", {measures[statistic]} as value" if statistic else ""
        extra = {name: measures[name] for name in dict.fromkeys(statistics)}
        measure += "".join(f", {expression} as stat_{name}" for name, expression in extra.items())
        if sales_group_by is not None:
            if sales_group_by not in ("month", "quarter", "year") or statistic != "median" or statistics:
                raise ValueError("Unsupported grouped sale measure")
            # One statement keeps the overall median and every bucket on the same snapshot.
            grouped = fetch(
                "select date_trunc(%s, instance_date)::date as period, count(*)::bigint as n"
                + measure + ", max(instance_date)::date as last_sale, min(instance_date)::date as first_sale "
                "from propai_sales where " + " and ".join(parts)
                + " group by grouping sets ((), (1)) order by 1 nulls first",
                (sales_group_by, *params),
            )
            total, *series = grouped
            return {"count": int(total["n"]), "value": total["value"], "first_sale": total["first_sale"],
                    "last_sale": total["last_sale"], "periods": series}
        rows = fetch(
            "select count(*)::bigint as n, min(instance_date)::date as first_sale, "
            "max(instance_date)::date as last_sale" + measure + " from propai_sales where " + " and ".join(parts),
            tuple(params),
        )
        row = rows[0] if rows else {}
        return {"count": int(row.get("n") or 0), "first_sale": row.get("first_sale"),
                "last_sale": row.get("last_sale"), **({"value": row.get("value")} if statistic else {}),
                **({"statistics": {name: row.get(f"stat_{name}") for name in extra}} if extra else {})}
    ordering = order or {None: "newest", "cheapest": "price_asc", "highest": "price_desc"}[price_extreme]
    price_order = {"newest": "", "price_asc": "sale_price asc, ", "price_desc": "sale_price desc, "}[ordering]
    identity = ", transaction_id::text as transaction_id, development_status" if include_record_identity else ""
    rows = fetch(
        f"""
        select project_name_prop_ai as project,
               instance_date as sold_on,
               sale_price::bigint as price,
               bedrooms,
               procedure_area_sqft as size_sqft,
               property_type_en as property_type{identity}
        from propai_sales
        where {' and '.join(parts)}
        order by {price_order}instance_date desc nulls last, transaction_id desc nulls last,
                 project_name_prop_ai, sale_price, bedrooms, procedure_area_sqft, property_type_en
        limit %s offset %s
        """,
        tuple([*params, cap, start]),
    )
    sales = []
    for row in rows or []:
        sold = row.get("sold_on")
        size = row.get("size_sqft")
        try:
            size_sqft = int(round(float(size))) if size is not None else None
        except (OverflowError, TypeError, ValueError):
            size_sqft = None
        beds = row.get("bedrooms")
        try:
            bedrooms = int(float(beds)) if beds is not None else None
        except (OverflowError, TypeError, ValueError):
            bedrooms = None
        sales.append({
            "project": row.get("project"),
            "date": sold.isoformat() if hasattr(sold, "isoformat") else (str(sold)[:10] if sold else None),
            "price": None if row.get("price") is None else int(row["price"]),
            "bedrooms": bedrooms,
            "size_sqft": size_sqft,
            "property_type": row.get("property_type"),
            **({"transaction_id": row.get("transaction_id"), "development_status": row.get("development_status")} if include_record_identity else {}),
        })
    return {"count": len(sales), "sales": sales}


_MONTH_NUMBERS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_YEAR = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"[a-z]*\s+(20\d{2})\b",
    re.I,
)
_LAST_MONTHS = re.compile(r"\b(?:last|past)\s+(\d{1,2})\s+months?\b", re.I)
_PROJECT_HINT_FILLER = re.compile(
    r"\b(?:what|is|the|a|an|cheapest|lowest|highest|most\s+expensive|sale|sales|"
    r"sold|bedroom|bedrooms|bed|beds|studio|studios|apartment|apartments|"
    r"in|at|for|of|last|past|months?|years?|year|during|this|with|and|"
    r"dubai|date|price|prices)\b",
    re.I,
)


def parse_sale_month_year(question: str | None) -> tuple[int | None, int | None]:
    match = _MONTH_YEAR.search(question or "")
    if not match:
        return None, None
    month = _MONTH_NUMBERS.get(match.group(1).lower())
    try:
        year = int(match.group(2))
    except (TypeError, ValueError):
        return month, None
    return month, year


def parse_lookback_months(question: str | None, default: int | None = None) -> int | None:
    match = _LAST_MONTHS.search(question or "")
    if match:
        return max(1, min(int(match.group(1)), 60))
    if re.search(r"\blast\s+(?:one\s+)?year\b|\bpast\s+year\b|\b12\s+months\b", question or "", re.I):
        return 12
    return default


def project_named_in_question(question: str | None) -> str | None:
    """Project name left after stripping communities and sale filler (e.g. Hanover Square)."""
    text = question or ""
    # Prefer a project name that literally appears in the ask (longest match).
    rows = fetch(
        """
        select name as project
        from propai_projects
        where coalesce(name, '') <> ''
          and length(name) >= 5
          and position(upper(name) in upper(%s)) > 0
        order by length(name) desc
        limit 1
        """,
        (text,),
    )
    if rows:
        return rows[0].get("project")

    text = _MONTH_YEAR.sub(" ", text)
    text = _LAST_MONTHS.sub(" ", text)
    text = re.sub(r"\b20\d{2}\b", " ", text)
    text = re.sub(r"\blast\s+(?:one\s+)?year\b|\bpast\s+year\b", " ", text, flags=re.I)
    text = re.sub(
        r"\b(?:studio|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s*-?\s*"
        r"(?:bed(?:room)?s?|br)\b",
        " ",
        text,
        flags=re.I,
    )
    for key in sorted(ALIASES, key=len, reverse=True):
        text = re.sub(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", " ", text, flags=re.I)
    for label in sorted({str(v) for v in ALIASES.values() if v}, key=len, reverse=True):
        text = re.sub(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", " ", text, flags=re.I)
    text = _PROJECT_HINT_FILLER.sub(" ", text)
    text = re.sub(r"[^a-z0-9\s@&'.-]", " ", text, flags=re.I)
    hint = " ".join(text.split()).strip(" .?-")
    hint = re.sub(r"^\d+\s*-?\s*", "", hint).strip(" .?-")
    if len(hint) < 3:
        return None
    names = _sale_project_names()
    wanted = hint.upper()
    exact = next((name for name in names if name.upper() == wanted), None)
    if exact:
        return exact
    # Shortest name containing the hint (was LIKE '%hint%' over 1.4M rows: ~4 s per question).
    return min((name for name in names if wanted in name.upper()), key=len, default=None)


_SALE_PROJECT_NAMES: tuple[float, list[str]] | None = None


def _sale_project_names() -> list[str]:
    """Distinct project names in recorded sales (~4k), loaded once and kept for 6 hours."""
    # ponytail: per-process copy refreshed every 6 h; new names after a data refresh show up within that window.
    global _SALE_PROJECT_NAMES
    if _SALE_PROJECT_NAMES is None or time.time() - _SALE_PROJECT_NAMES[0] > 6 * 3600:
        rows = fetch(
            "select distinct project_name_prop_ai as project from propai_sales "
            "where deleted_at is null and coalesce(project_name_prop_ai, '') <> ''"
        )
        _SALE_PROJECT_NAMES = (time.time(), [row["project"] for row in rows if row.get("project")])
    return _SALE_PROJECT_NAMES[1]


def count_sales(
    place=None,
    bedrooms=None,
    year: int | None = None,
    month: int | None = None,
    *,
    sales_scope: dict | None = None,
    months: int | None = None,
) -> dict:
    """How many recorded sales match place / beds / calendar month."""
    parts = [
        CLEAN_SALE,
        "instance_date is not null",
        "coalesce(project_name_prop_ai, '') <> ''",
    ]
    params: list = []
    text = str(place or "").strip()
    if text.casefold() == "dubai":
        text = ""
    if sales_scope:
        extra_parts, extra_params = _cohort_sales_scope(sales_scope, text)
        parts.extend(extra_parts)
        params.extend(extra_params)
    elif registered_master := _REGISTERED_SALE_MASTERS.get(text.casefold()):
        parts.append("upper(btrim(master_project_prop_ai)) = %s")
        params.append(registered_master)
    elif text:
        clause, extra = contains_place_sql(
            ["area_name_prop_ai", "master_project_prop_ai", "project_name_prop_ai"],
            _expanded([text]),
        )
        parts.append(clause)
        params.extend(extra)
    if bedrooms is not None and bedrooms != "":
        parts.append("bedrooms = %s")
        params.append(int(float(bedrooms)))
    if year is not None and month is not None:
        parts.append("extract(year from instance_date) = %s")
        parts.append("extract(month from instance_date) = %s")
        params.extend([int(year), int(month)])
    elif year is not None:
        parts.append("extract(year from instance_date) = %s")
        params.append(int(year))
    if year is None and months is not None:
        window_parts, window_params = _sale_date_window(months)
        parts.extend(window_parts)
        params.extend(window_params)
    rows = fetch(
        f"""
        select count(*)::int as n,
               min(instance_date)::date as first_sale,
               max(instance_date)::date as last_sale
        from propai_sales
        where {' and '.join(parts)}
        """,
        tuple(params),
    )
    row = rows[0] if rows else {}
    return {
        "count": int(row.get("n") or 0),
        "first_sale": row.get("first_sale"),
        "last_sale": row.get("last_sale"),
    }


def sale_window_stats(
    project=None,
    place=None,
    bedrooms=None,
    months: int | None = 12,
    *,
    year: int | None = None,
    month: int | None = None,
    include_mean: bool = False,
) -> dict:
    """Evidence behind a cheapest/highest answer: how many sales, min/median/max price.

    Uses the same outlier filters as cheapest_sale so the numbers agree.
    """
    parts = [
        CLEAN_SALE,
        "(procedure_area_sqft is null or procedure_area_sqft between 200 and 100000)",
        "instance_date is not null",
        "coalesce(project_name_prop_ai, '') <> ''",
    ]
    params: list = []
    project_name = str(project or "").strip()
    if project_name:
        parts.append("upper(project_name_prop_ai) = upper(%s)")
        params.append(project_name)
    else:
        text = str(place or "").strip()
        if text:
            clause, extra = contains_place_sql(
                ["area_name_prop_ai", "master_project_prop_ai", "project_name_prop_ai"],
                _expanded([text]),
            )
            parts.append(clause)
            params.extend(extra)
    if bedrooms is not None and bedrooms != "":
        parts.append("bedrooms = %s")
        params.append(int(float(bedrooms)))
    if year is not None:
        start = date(year, month or 1, 1)
        end = date(year + (month in {None, 12}), 1 if month in {None, 12} else month + 1, 1)
        parts.append("instance_date >= %s and instance_date < %s")
        params.extend((start, end))
    elif months is not None:
        parts.append("instance_date >= current_date - (%s * interval '1 month')")
        params.append(int(months))
    rows = fetch(
        f"""
        select count(*)::int as n,
               min(sale_price)::bigint as low,
               max(sale_price)::bigint as high,
               percentile_cont(0.5) within group (order by sale_price)::bigint as median
               {", round(avg(sale_price))::bigint as mean" if include_mean else ""}
        from propai_sales
        where {' and '.join(parts)}
        """,
        tuple(params),
    )
    row = rows[0] if rows else {}
    return {
        "count": int(row.get("n") or 0),
        "low": None if row.get("low") is None else int(row["low"]),
        "high": None if row.get("high") is None else int(row["high"]),
        "median": None if row.get("median") is None else int(row["median"]),
        **({"mean": None if row.get("mean") is None else int(row["mean"])} if include_mean else {}),
    }


def cheapest_sale(
    project=None,
    place=None,
    bedrooms=None,
    months: int | None = 12,
    highest: bool = False,
) -> dict | None:
    """Lowest (or, with highest=True, highest) non-outlier sale for a project or place."""
    parts = [
        CLEAN_SALE,
        # Tiny areas are usually bad rows, not livable 1-beds.
        "(procedure_area_sqft is null or procedure_area_sqft between 200 and 100000)",
        "instance_date is not null",
        "coalesce(project_name_prop_ai, '') <> ''",
    ]
    params: list = []
    project_name = str(project or "").strip()
    if project_name:
        project_row = _exact_project_row(project_name) or {"name": project_name}
        clause, extra = _named_project_sales_clause(project_row)
        parts.append(clause)
        params.extend(extra)
    else:
        text = str(place or "").strip()
        if text:
            project_row = _exact_project_row(text)
            if project_row:
                clause, extra = _named_project_sales_clause(project_row)
                parts.append(clause)
                params.extend(extra)
            else:
                clause, extra = contains_place_sql(
                    ["area_name_prop_ai", "master_project_prop_ai", "project_name_prop_ai"],
                    _expanded([text]),
                )
                parts.append(clause)
                params.extend(extra)
    if bedrooms is not None and bedrooms != "":
        parts.append("bedrooms = %s")
        params.append(int(float(bedrooms)))
    if months is not None:
        parts.append("instance_date >= current_date - (%s * interval '1 month')")
        params.append(int(months))
    rows = fetch(
        f"""
        select project_name_prop_ai as project,
               instance_date as sold_on,
               sale_price::bigint as price,
               bedrooms,
               procedure_area_sqft as size_sqft,
               property_type_en as property_type
        from propai_sales
        where {' and '.join(parts)}
        order by sale_price {'desc' if highest else 'asc'}, instance_date desc nulls last
        limit 1
        """,
        tuple(params),
    )
    if not rows:
        return None
    row = rows[0]
    sold = row.get("sold_on")
    size = row.get("size_sqft")
    try:
        size_sqft = int(round(float(size))) if size is not None else None
    except (OverflowError, TypeError, ValueError):
        size_sqft = None
    beds = row.get("bedrooms")
    try:
        bed_n = int(float(beds)) if beds is not None else None
    except (OverflowError, TypeError, ValueError):
        bed_n = None
    return {
        "project": row.get("project"),
        "date": sold.isoformat() if hasattr(sold, "isoformat") else (str(sold)[:10] if sold else None),
        "price": None if row.get("price") is None else int(row["price"]),
        "bedrooms": bed_n,
        "size_sqft": size_sqft,
        "property_type": row.get("property_type"),
    }


def top_developers_by_value(limit: int = 5, months: int = 12) -> list[dict]:
    """Developers ranked by total recorded sale value."""
    cap = max(1, min(int(limit or 5), 20))
    lookback = max(1, min(int(months or 12), 60))
    rows = fetch(
        f"""
        select developer_group as developer,
               count(*)::int as sales,
               sum(sale_price)::bigint as value
        from propai_sales
        where {CLEAN_SALE}
          and instance_date >= current_date - (%s * interval '1 month')
          and coalesce(developer_group, '') <> ''
        group by 1
        order by value desc nulls last
        limit %s
        """,
        (lookback, cap),
    )
    out = []
    for row in rows or []:
        out.append({
            "developer": row.get("developer"),
            "sales": int(row.get("sales") or 0),
            "value": int(row.get("value") or 0),
        })
    return out


_OFF_PLAN_STATUSES = ("ACTIVE", "PENDING", "NOT_STARTED", "CONDITIONAL_ACTIVATING")


_GENERIC_BRAND = {"dubai", "al", "the", "gulf", "new", "arabian", "prestige", "diamond", "union", "select", "object",
                  "tiger", "jumeirah", "beyond", "majid", "mag", "h&h", "gfs", "real", "first", "iman"}
_DEVELOPER_CUE = (r"(?:\b(?:by|from|developer|developed by|built by)\s+{b}\b|\b{b}(?:[\s-]+only)\b|\bonly\s+{b}\b|"
                  r"\b{b}\s+(?:has\s+|have\s+|had\s+)?(?:built|developed|delivered|launched|completed)\b|"
                  r"\b{b}(?:'s)?\s+(?:\d\s*-?\s*beds?\b|\d\s*-?\s*bedrooms?\b|studios?\b|projects?\b|apartments?\b|"
                  r"villas?\b|townhouses?\b|homes?\b|propert(?:y|ies)\b|units?\b|launch(?:es)?\b))")
# Groups that are also a place or an everyday word: "Dubai South homes" is an area ask.
_PLACE_OR_WORD_BRAND = {"dubai south", "dubai sports city", "jumeirah golf estates", "time", "seven", "vision"}
_developer_brands: dict[str, str] | None = None


def developers_in_question(text: str | None) -> list[str]:
    """Developer brands the buyer filtered on: "Emaar-only 2-beds", "projects by Damac" (ACOT QA AI-012, R07).
    A bare place name such as "Damac Hills" or "Emaar South" is not a developer filter."""
    global _developer_brands
    lowered = (text or "").lower()
    if not lowered:
        return []
    if _developer_brands is None:
        try:
            # shortcut: only groups with 10+ projects; small groups with everyday names ("City", "Creek") misfire.
            rows = fetch(
                "select btrim(developer_group) as g from propai_projects where coalesce(developer_group, '') <> '' "
                "group by 1 having count(*) >= 10"
            )
        except Exception:
            return []
        brands: dict[str, str] = {}
        for row in rows:
            group = str(row["g"]).lower()
            first = group.split()[0]
            brand = group if first in _GENERIC_BRAND or len(first) < 4 else first
            if brand in _PLACE_OR_WORD_BRAND:
                continue
            brands.setdefault(brand, row["g"])
        _developer_brands = brands
    found = []
    for brand, group in _developer_brands.items():
        if brand in lowered and re.search(_DEVELOPER_CUE.format(b=re.escape(brand)), lowered):
            found.append(group)
    return found


def developer_inventory_evidence(developers, bedrooms, budget, *, inclusive=False, place=None, home_type=None):
    """Dated developer layout prices and completed repeat sales for the same filters."""
    ceiling = "<=" if inclusive else "<"
    place_filter = ""
    place_args = ()
    if place:
        label, level = place
        column = "coalesce(nullif(btrim(master_project), ''), area)" if level == "master" else "area"
        place_filter = f"and upper(btrim({column})) = %s"
        place_args = (label.upper(),)
    groups = [name.upper().strip() for name in developers]
    return fetch(
        rf"""
        with projects as (
            select distinct on (location_key) location_key, name, offplan_status,
                   coalesce(nullif(btrim(master_project), ''), area) as community
            from propai_projects
            where upper(btrim(developer_group)) = any(%s::text[])
              and not is_plot and nullif(btrim(name), '') is not null
              and nullif(btrim(developer), '') is not null
              and coalesce(development_status, '') <> 'CANCELLED' {place_filter}
            order by location_key, (offplan_status = 'On Sale') desc nulls last, key
        ), developer_prices as (
            select p.name, p.community, min(layout.price) as price, d.fetched_at::date as date,
                   'developer' as kind
            from projects p join propai_project_details d on d.location_key = p.location_key
            cross join lateral jsonb_array_elements(
                case when jsonb_typeof(d.payload->'layouts') = 'array'
                     then d.payload->'layouts' else '[]'::jsonb end
            ) as entry(value)
            cross join lateral (
                select case when entry.value->>'starting_price_from' ~ '^[0-9]+(\.[0-9]+)?$'
                            then (entry.value->>'starting_price_from')::numeric end as price
            ) layout
            where p.offplan_status = 'On Sale' and d.fetched_at::date <= current_date
              and case when entry.value->>'Number of Bedrooms' ~ '^[0-9]+(\.0+)?$'
                       then (entry.value->>'Number of Bedrooms')::numeric end = %s
              and layout.price > 0 and layout.price {ceiling} %s
              and (%s::text is null or lower(entry.value->>'property_type_prop-ai') = %s)
            group by p.location_key, p.name, p.community, d.fetched_at::date
            order by price, p.name limit 6
        ), repeat_sales as (
            select p.name, p.community, s.sale_price as price, s.instance_date as date, 'recorded' as kind
            from projects p join propai_sales s on s.location_key_project = p.location_key
            where {CLEAN_SALE} and s.trans_group_en = 'Sales'
              and upper(btrim(s.developer_group)) = any(%s::text[])
              and s.num_times_sold >= 2 and s.last_sale_date < s.instance_date
              and s.instance_date >= current_date - interval '12 months'
              and s.bedrooms = %s and s.sale_price {ceiling} %s
              and (%s::text is null or lower(s.property_sub_type_en) = %s)
            order by s.instance_date desc, s.transaction_id desc, s.source limit 5
        )
        select * from (
            select * from developer_prices union all select * from repeat_sales
        ) evidence
        order by kind, case when kind = 'developer' then price end, date desc, name, price
        """,
        (groups, *place_args, bedrooms, budget, home_type, home_type,
         groups, bedrooms, budget, home_type, "flat" if home_type == "apartment" else home_type),
    )


def count_projects(place: str | None = None, developer: str | None = None, status: str | None = None) -> int:
    """Distinct residential project names, counted the way the site's project list counts them
    (no land plots, no cancelled projects). Optional place, developer and status (off_plan / ready)."""
    parts = [
        "coalesce(name, '') <> ''", "not is_plot",
        "coalesce(development_status, '') <> 'CANCELLED'", "lower(coalesce(usage, '')) = 'residential'",
    ]
    params: list = []
    if place and str(place).strip().lower() != "dubai":
        clause, extra = contains_place_sql(["master_project", "area", "name"], _expanded([str(place)]))
        parts.append(clause)
        params.extend(extra)
    if developer:
        parts.append("(developer ilike %s or developer_group ilike %s)")
        params.extend([f"%{developer}%"] * 2)
    if status == "off_plan":
        parts.append("development_status = any(%s)")
        params.append(list(_OFF_PLAN_STATUSES))
    elif status == "ready":
        parts.append("development_status = 'FINISHED'")
    rows = fetch(
        f"select count(distinct upper(name))::int as n from propai_projects where {' and '.join(parts)}",
        tuple(params),
    )
    return int(rows[0]["n"]) if rows else 0


def handover_projects(
    when: str = "recent", place: str | None = None, limit: int = 10, year: int | None = None
) -> list[dict]:
    """Residential projects ranked by handover.

    recent: DLD status FINISHED, newest completion date first (a past planned date alone is not a handover:
    many such projects are still 0% built). upcoming: under construction, nearest planned handover first.
    """
    parts = [
        "coalesce(name, '') <> ''", "not is_plot", "lower(coalesce(usage, '')) = 'residential'",
    ]
    params: list = []
    if when == "upcoming":
        parts += ["development_status = 'ACTIVE'", "end_date::date > current_date"]
        order, date_col = "end_date::date asc", "end_date"
    else:
        parts += ["development_status = 'FINISHED'", "completion_date <= current_date"]
        order, date_col = "completion_date desc", "completion_date"
    if year:
        # A named year: every project due (or completed) that year, in date order.
        parts.append(f"extract(year from {date_col}) = %s")
        params.append(int(year))
    if place and str(place).strip().lower() != "dubai":
        clause, extra = contains_place_sql(["master_project", "area", "name"], _expanded([str(place)]))
        parts.append(clause)
        params.extend(extra)
    rows = fetch(
        f"""
        select * from (
          select distinct on (upper(name)) key, name, area, master_project, developer, developer_group,
                 percent_completed, {date_col}::date as handover_on
          from propai_projects
          where {' and '.join(parts)}
          order by upper(name), {date_col} desc
        ) one_per_name
        order by handover_on {'asc' if when == 'upcoming' else 'desc'}, name
        limit %s
        """,
        (*params, max(1, min(int(limit), 20))),
    )
    return [{
        "id": row["key"],
        "name": row.get("name"),
        "developer_name": str(row.get("developer_group") or row.get("developer") or "").title() or None,
        "community": row.get("master_project") or row.get("area"),
        "sub_community": row.get("area"),
        "city": "Dubai",
        "handover_time": _handover(row.get("handover_on")),
        "handover_on": row.get("handover_on"),
        "percent_completed": float(row["percent_completed"]) if row.get("percent_completed") is not None else None,
        "source": "propai",
    } for row in rows]


def _place_label(value) -> str:
    text = str(value or "").strip()
    return text.title() if text.isupper() else text


def area_ranking(metric: str, beds: int | None = None, limit: int = 8, *,
                 purchase_scope: dict | None = None, ready_cap: tuple[int, bool] | None = None) -> list[dict]:
    """Dubai areas ranked over the last 12 months, apartments unless a purchase scope specifies another type.

    cheapest_rent / priciest_rent: median yearly rent (registered contracts).
    cheapest_buy / priciest_buy: median sale price (recorded sales).
    best_yield: match ready apartment sales and leases by project and bedrooms for the citywide ranking.
    Areas need at least 200 rents / 100 sales so one odd building cannot top the list.
    """
    place = master_group_sql()  # one row per community, even when DLD files it under two master labels
    bed_sql, bed_params = ("and bedrooms = %s", [int(beds)]) if beds is not None else ("", [])
    if ready_cap is not None and (metric != "best_yield" or purchase_scope is not None):
        raise ValueError("Ready price caps require matched apartment yields")
    if metric == "best_yield" and purchase_scope is None:
        cap_sql, cap_params = "", []
        if ready_cap is not None:
            amount, exclusive = ready_cap
            if type(amount) is not int or amount <= 0 or type(exclusive) is not bool:
                raise ValueError("Invalid ready apartment price cap")
            # Screen the complete group's median, never truncate individual sales.
            cap_sql = "and price < %s" if exclusive else "and price <= %s"
            cap_params.append(amount)
        # Same matching and minimum group size as _matched_yield_evidence, in
        # one citywide query. Apply the existing area floors after matching.
        sql = f"""
            with sale_rows as (
                select {place} as place, location_key_project, bedrooms, sale_price, procedure_area_sqft,
                       {_SALE_PSF} as price_psf
                from propai_sales
                where {CLEAN_SALE} and property_sub_type_en = 'Flat' and development_status = 'Existing'
                  and instance_date between current_date - 365 and current_date
                  and procedure_area_sqft > 0 and {_SALE_PSF} > 0
                  and bedrooms is not null and nullif(btrim(location_key_project), '') is not null {bed_sql}
            ), sized as (
                select location_key_project, bedrooms, count(*) as n,
                       percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size
                from sale_rows group by 1, 2
            ), ready as (
                select s.place, s.location_key_project, s.bedrooms, count(*) as sales,
                       percentile_cont(0.5) within group (order by s.sale_price) as price,
                       percentile_cont(0.5) within group (order by s.price_psf) as price_psf
                from sale_rows s join sized z using (location_key_project, bedrooms)
                where z.n < 5 or s.procedure_area_sqft >= {_FULL_SIZE_SHARE} * z.typical_size
                group by 1, 2, 3 having count(*) >= 3
            ), leases as (
                select {place} as place, location_key_project, bedrooms, count(*) as rents,
                       percentile_cont(0.5) within group (order by annual_amount) as rent,
                       percentile_cont(0.5) within group (order by {_RENT_PSF}) as rent_psf
                from propai_rents
                where deleted_at is null and lower(coalesce(outlier_flag, '')) not in ('true','1')
                  and property_type = 'Apartment' and annual_amount > 0 and {_RENT_PSF} > 0
                  and contract_months between 11 and 13 and units_in_contract = 1
                  and contract_start_date between current_date - 365 and current_date
                  and bedrooms is not null and nullif(btrim(location_key_project), '') is not null {bed_sql}
                group by 1, 2, 3 having count(*) >= 3
            )
            select place, sum(sales)::int as sales, sum(rents)::int as rents,
                   count(distinct location_key_project)::int as projects,
                   percentile_cont(0.5) within group (order by price)::bigint as price,
                   percentile_cont(0.5) within group (order by rent)::bigint as rent,
                   round((percentile_cont(0.5) within group (order by 100.0 * rent_psf / price_psf))::numeric, 2) as yield_pct
            from ready join leases using (place, location_key_project, bedrooms)
            where btrim(place) <> '' and place !~* 'industrial' {cap_sql}
            group by place having sum(sales) >= 100 and sum(rents) >= 200
               and count(distinct location_key_project) >= 2
            order by yield_pct desc, place limit %s"""
        params = (*bed_params, *bed_params, *cap_params, max(1, min(int(limit), 15)))
        return [{**row, "place": _place_label(row["place"])} for row in fetch(sql, params)]
    # For purchase shortlists compare the same type of completed home across
    # communities. Screen full medians, never medians of price-capped sales.
    sale_type = "property_sub_type_en = 'Flat'"
    rent_type, rent_params = "property_type = 'Apartment'", []
    price_filter, price_params = "", []
    if purchase_scope is not None:
        home = purchase_scope["home_type"]
        if home not in {"apartment", "villa", "townhouse"}:
            raise ValueError("Unsupported community property type")
        sale_type = _browse_sale_filters({"property_types": [home], "verify_apartment_type": True})[0]
        rent_type, rent_params = "lower(btrim(property_type)) = %s", [home]
        if purchase_scope.get("budget_aed"):
            op = "<" if purchase_scope.get("exclusive") else "<="
            price_filter = f"where price {op} %s"
            price_params = [purchase_scope["budget_aed"]]
    rents = f"""
        select {place} as place, count(*) as rents,
               percentile_cont(0.5) within group (order by annual_amount) as rent,
               percentile_cont(0.5) within group (order by {_RENT_PSF}) as rent_psf
        from propai_rents
        where deleted_at is null and coalesce(outlier_flag, '') <> 'True' and annual_amount > 0
          and {_RENT_PSF} > 0
          and {rent_type} and contract_start_date between current_date - 365 and current_date
          {bed_sql}
        group by 1 having count(*) >= 200"""
    # ponytail: name filter; labour-camp "apartments" in industrial zones are not homes people compare.
    rents = f"select * from ({rents}) all_rents where place !~* 'industrial'"
    # Yield compares rents with ready homes: off-plan launch prices are not what a rented flat costs.
    ready_sql = "and development_status = 'Existing'" if metric == "best_yield" or purchase_scope is not None else ""
    if purchase_scope is not None:
        ready_sql += " and instance_date <= current_date"
    sales = f"""
        select {place} as place, count(*) as sales,
               percentile_cont(0.5) within group (order by sale_price) as price,
               percentile_cont(0.5) within group (order by {_SALE_PSF}) as price_psf
        from propai_sales
        where {CLEAN_SALE} and {sale_type} and instance_date >= current_date - 365
          and procedure_area_sqft > 0 and {_SALE_PSF} > 0
          {ready_sql} {bed_sql}
        group by 1 having count(*) >= 100"""
    sales = f"select * from ({sales}) all_sales where place !~* 'industrial'"
    cap = max(1, min(int(limit), 15))
    if purchase_scope is not None and metric == "ready_sales":
        sql = f"""select place, sales, price::bigint as price from ({sales}) s
                  {price_filter} order by sales desc, place limit %s"""
        params = (*bed_params, *price_params, cap)
    elif metric in ("cheapest_rent", "priciest_rent"):
        sql = f"select place, rents, rent::bigint as rent from ({rents}) r order by rent {'desc' if metric == 'priciest_rent' else 'asc'} limit %s"
        params = (*rent_params, *bed_params, cap)
    elif metric in ("cheapest_buy", "priciest_buy"):
        sql = f"select place, sales, price::bigint as price from ({sales}) s order by price {'desc' if metric == 'priciest_buy' else 'asc'} limit %s"
        params = (*bed_params, cap)
    else:
        sql = f"""select r.place, r.rents, s.sales, r.rent::bigint as rent, s.price::bigint as price,
                         round((100 * r.rent_psf / s.price_psf)::numeric, 1)::float as yield_pct
                  from ({rents}) r join ({sales}) s using (place)
                  {price_filter} order by yield_pct desc{', r.place' if purchase_scope is not None else ''} limit %s"""
        params = (*rent_params, *bed_params, *bed_params, *price_params, cap)
    return [{**row, "place": _place_label(row["place"])} for row in fetch(sql, params)]


def top_projects_by_sales(
    place: str | None = None, year: int | None = None, months: int = 12, limit: int = 10
) -> list[dict]:
    """Projects ranked by number of recorded sales: a calendar year when given, else the last N months."""
    parts, params = [CLEAN_SALE, "coalesce(project_name_prop_ai, '') <> ''"], []
    if year:
        parts.append("extract(year from instance_date) = %s")
        params.append(int(year))
    else:
        parts.append("instance_date >= current_date - (%s * interval '1 month')")
        params.append(max(1, min(int(months or 12), 60)))
    if place and str(place).strip().lower() != "dubai":
        clause, extra = contains_place_sql(
            ["area_name_prop_ai", "master_project_prop_ai", "project_name_prop_ai"], _expanded([str(place)])
        )
        parts.append(clause)
        params.extend(extra)
    rows = fetch(
        f"""
        select project_name_prop_ai as name,
               max(coalesce(nullif(btrim(master_project_prop_ai), ''), area_name_prop_ai)) as community,
               max(developer_group) as developer,
               count(*)::int as sales,
               percentile_cont(0.5) within group (order by sale_price)::bigint as median_price
        from propai_sales
        where {' and '.join(parts)}
        group by 1
        order by sales desc, name
        limit %s
        """,
        (*params, max(1, min(int(limit), 15))),
    )
    return [{**row, "name": _place_label(row["name"]), "community": _place_label(row["community"]),
             "developer": _place_label(row["developer"])} for row in rows]


def agent_by_id(agent_id: str) -> dict | None:
    if str(agent_id).startswith("agent_project_"):
        rows, _ = agent_projects({"key": agent_id}, limit=1)
        return rows[0] if rows else None
    key = _id_index().get(agent_id)
    if not key:
        key = _id_index(refresh=True).get(agent_id)
    if not key:
        return None
    rows, _ = agent_projects({"key": key}, limit=1)
    return rows[0] if rows else None


def rent_summary(areas, beds_min=None, beds_max=None) -> dict | None:
    """Median registered rent for a place. None when the question did not name a place."""
    asked = _expanded(areas)
    if not asked:
        return None
    lock, lock_params = sales_place_sql(asked, _official_areas(asked))
    clauses = [
        "deleted_at is null",
        "annual_amount > 0",
        "contract_start_date >= date '2025-09-01'",
        lock,
    ]
    params: list = list(lock_params)
    if beds_min is not None:
        clauses.append("bedrooms >= %s")
        params.append(beds_min)
    if beds_max is not None:
        clauses.append("bedrooms <= %s")
        params.append(beds_max)
    try:
        row = fetch(
            f"""
            select count(*)::int as n,
                   percentile_cont(0.5) within group (order by annual_amount)::bigint as median
            from propai_rents
            where {' and '.join(clauses)}
            """,
            tuple(params),
        )[0]
    except Exception:
        return None
    if not row.get("n"):
        return None
    median = row.get("median")
    return {
        "contracts": row["n"],
        "median_annual_rent_aed": None if median is None else int(median),
        "note": "Registered Prop-AI rents since September 2025 (propai_rents).",
    }


def _rent_row_public(row: dict) -> dict:
    """Card-shaped rent contract from propai_rents."""
    annual = row.get("annual_amount")
    try:
        annual_i = int(round(float(annual))) if annual is not None else None
    except (TypeError, ValueError):
        annual_i = None
    beds = row.get("bedrooms")
    try:
        beds_i = int(float(beds)) if beds is not None else None
    except (TypeError, ValueError):
        beds_i = None
    size = row.get("actual_area_sqft")
    try:
        size_i = int(round(float(size))) if size is not None else None
    except (TypeError, ValueError):
        size_i = None
    start = row.get("contract_start_date")
    title_bits = [
        str(row.get("building_name_prop_ai") or row.get("project_name_prop_ai") or "").strip(),
        f"{beds_i} bed" if beds_i is not None else None,
        str(row.get("property_type") or "").strip() or None,
    ]
    title = " · ".join(bit for bit in title_bits if bit) or "Registered rent"
    contract_id = str(row.get("pai_contract_id") or "").strip()
    return {
        "listing_id": contract_id or None,
        "title": title,
        "property_type": row.get("property_type"),
        "beds": beds_i,
        "baths": None,
        "size_sqft": size_i,
        "furnishing": None,
        "community": row.get("area_name_prop_ai") or row.get("master_project_prop_ai"),
        "sub_community": row.get("master_project_prop_ai"),
        "agency_name": None,
        "price_aed": annual_i,
        "annual_rent_aed": annual_i,
        "monthly_rent_aed": None if annual_i is None else int(round(annual_i / 12)),
        "rent_frequency": "yearly",
        "contract_start": start.isoformat() if hasattr(start, "isoformat") else (str(start)[:10] if start else None),
        "project": row.get("project_name_prop_ai"),
        "building": row.get("building_name_prop_ai"),
        "source": "propai_rents",
        "entity_type": "listing",
    }


REGISTERED_RENT_START = "2025-09-01"


def list_rents(
    areas=None,
    beds_min=None,
    beds_max=None,
    *,
    limit: int = 8,
    sort: str = "newest",
    annual_min: float | None = None,
    annual_max: float | None = None,
    exclusive_max: bool = False,
    raise_on_error: bool = False,
    include_median: bool = False,
    property_types: list[str] | None = None,
    min_sqft: float | None = None,
    max_sqft: float | None = None,
    contract_from=None,
    contract_before=None,
    exact_location: bool = False,
) -> dict:
    """Browse registered rents from propai_rents (not Bayut listings).

    Default newest contracts first (bi-daily loads). Pass sort='cheapest' /
    'priciest' when the user asks for price extremes.
    """
    asked = _expanded(areas)
    if not asked:
        return {"matching_listings": 0, "listings": [], "note": "Name a Dubai area to search Prop-AI rents."}
    if exact_location:
        # Use the same verified area/master distinction as lease comparisons.
        # A sibling's official area alone does not establish community identity.
        resolved = exact_sales_area(asked[0])
        if resolved and resolved[1] == "area":
            lock, lock_params = "upper(btrim(area_name_prop_ai)) = any(%s::text[])", [asked_keys(asked)]
        else:
            lock, lock_params = sales_place_sql(asked)
    else:
        lock, lock_params = sales_place_sql(asked, _official_areas(asked))
    clauses = [
        "deleted_at is null",
        "annual_amount > 0",
        f"contract_start_date >= date '{REGISTERED_RENT_START}'",
        "contract_start_date <= current_date",
        "lower(coalesce(outlier_flag, '')) not in ('1', 'true')",
        lock,
    ]
    params: list = list(lock_params)
    for bound, clause in ((contract_from, "contract_start_date >= %s"),
                          (contract_before, "contract_start_date < %s")):
        if bound is not None:
            clauses.append(clause)
            params.append(bound)
    if beds_min is not None:
        clauses.append("bedrooms >= %s")
        params.append(beds_min)
    if beds_max is not None:
        clauses.append("bedrooms <= %s")
        params.append(beds_max)
    for value, clause in ((annual_min, "annual_amount >= %s"), (min_sqft, "actual_area_sqft >= %s"),
                          (max_sqft, "actual_area_sqft <= %s")):
        if value is not None:
            clauses.append(clause)
            params.append(value)
    if annual_max is not None:
        clauses.append("annual_amount < %s" if exclusive_max else "annual_amount <= %s")
        params.append(annual_max)
    if property_types:
        clauses.append("lower(btrim(property_type)) = any(%s::text[])")
        params.append([value.lower() for value in property_types])
    sort_key = str(sort or "newest").lower()
    order = {
        "cheapest": "annual_amount asc nulls last, contract_start_date desc nulls last",
        "priciest": "annual_amount desc nulls last, contract_start_date desc nulls last",
        "largest": "actual_area_sqft desc nulls last, contract_start_date desc nulls last",
        "best_value": "annual_amount / nullif(actual_area_sqft, 0) asc nulls last, contract_start_date desc nulls last",
        "newest": "contract_start_date desc nulls last, annual_amount asc nulls last",
    }.get(sort_key, "contract_start_date desc nulls last, annual_amount asc nulls last")
    cap = max(1, min(int(limit or 8), 20))
    where = " and ".join(clauses)
    cohort = f"""with registered_units as (
        select distinct on (pai_contract_id, unit_seq)
               pai_contract_id, unit_seq, property_type, bedrooms, actual_area_sqft, annual_amount,
               contract_start_date, area_name_prop_ai, master_project_prop_ai, project_name_prop_ai, building_name_prop_ai
        from propai_rents where {where}
        order by pai_contract_id, unit_seq, updated_at desc nulls last, contract_start_date desc
    )"""
    try:
        median_sql = ", percentile_cont(0.5) within group (order by annual_amount)::bigint as median" if include_median else ""
        summary = fetch(
            f"{cohort} select count(*)::int as n{median_sql} from registered_units",
            tuple(params),
        )[0]
        rows = fetch(
            f"""
            {cohort}
            select * from registered_units
            order by {order}
            limit %s
            """,
            tuple([*params, cap]),
        )
    except Exception:
        if raise_on_error:
            raise
        return {"matching_listings": 0, "listings": [], "note": "Prop-AI rent search failed."}
    listings = [_rent_row_public(row) for row in (rows or [])]
    result = {
        "matching_listings": int(summary["n"] or 0),
        "showing": len(listings),
        "sorted_by": sort,
        "listings": listings,
        "note": "Registered Prop-AI rents (propai_rents), not advertised Bayut listings.",
    }
    if include_median:
        result.update(median_annual_rent_aed=summary.get("median"), coverage_start=REGISTERED_RENT_START)
    return result


def project_lease_comparison(project_keys, *, bedrooms, date_from, date_to, property_type=None):
    """Aggregate the same dated lease cohort for each verified project identity."""
    rows = _lease_comparison("location_key_project", "location_key_project = any(%s::text[])", [project_keys],
                             bedrooms, date_from, date_to, property_type)
    return {row["key"]: row for row in rows}


def area_lease_comparison(place, level, *, bedrooms, date_from, date_to, property_type=None):
    """Read registered leases for one verified area at the same level as the sales cohort."""
    names = _expanded([place])
    if level == "master":
        clause, params = sales_place_sql(names)
    elif level == "area":
        clause, params = "upper(btrim(area_name_prop_ai)) = any(%s::text[])", [asked_keys(names)]
    else:
        raise ValueError("Unverified lease comparison location level")
    rows = _lease_comparison("%s::text", clause, params, bedrooms, date_from, date_to, property_type,
                             key_values=[place])
    return rows[0] if rows else {"count": 0, "median": None, "latest": None}


def building_lease_comparison(project_key, building_name, *, bedrooms, date_from, date_to, property_type=None):
    rows = _lease_comparison("location_key_project", "location_key_project = %s and upper(btrim(building_name_prop_ai)) = %s",
                             [project_key, building_name], bedrooms, date_from, date_to, property_type)
    return rows[0] if rows else {}


def _lease_comparison(key, location_clause, location_values, bedrooms, date_from, date_to, property_type, *, key_values=()):
    townhouse_clause = (f" or (lower(btrim(property_type)) = 'villa' and {_named_townhouse_development('propai_rents')})"
                        if property_type == "townhouse" else "")
    rows = fetch(
        f"""
        with scoped as (
            select {key} as cohort, pai_contract_id, annual_amount, contract_start_date, updated_at
            from propai_rents where {location_clause} and deleted_at is null
              and pai_contract_id is not null and units_in_contract = 1 and annual_amount > 0
              and lower(coalesce(outlier_flag, '')) not in ('1', 'true')
              and (%s::int is null or bedrooms = %s)
              and (%s::text is null or lower(btrim(property_type)) = %s{townhouse_clause})
              and contract_start_date >= %s and contract_start_date < %s
              and contract_start_date <= {DUBAI_TODAY_SQL}
        ), leases as (
            select distinct on (cohort, pai_contract_id) cohort, annual_amount, contract_start_date
            from scoped order by cohort, pai_contract_id, updated_at desc nulls last, contract_start_date desc
        )
        select cohort as key, count(*)::int as count,
               percentile_cont(0.5) within group (order by annual_amount) as median,
               max(contract_start_date)::date as latest
        from leases group by cohort
        """,
        (*key_values, *location_values, bedrooms, bedrooms, property_type, property_type, date_from, date_to),
    )
    return rows or []


def rent_stats(areas=None, beds_min=None, beds_max=None) -> dict | None:
    """Aggregate Prop-AI rents for an area."""
    asked = _expanded(areas)
    if not asked:
        return None
    lock, lock_params = sales_place_sql(asked, _official_areas(asked))
    clauses = [
        "deleted_at is null",
        # Under AED 10k a year is a typo or a parking/storage contract (a "2-bed" at AED 125 was the lowest).
        "coalesce(outlier_flag, '') <> 'True'",
        "annual_amount >= 10000",
        "contract_start_date >= date '2025-09-01'",
        lock,
    ]
    params: list = list(lock_params)
    if beds_min is not None:
        clauses.append("bedrooms >= %s")
        params.append(beds_min)
    if beds_max is not None:
        clauses.append("bedrooms <= %s")
        params.append(beds_max)
    try:
        row = fetch(
            f"""
            select count(*)::int as n,
                   round(avg(annual_amount))::bigint as avg_annual,
                   percentile_cont(0.5) within group (order by annual_amount)::bigint as median_annual,
                   percentile_cont(0.25) within group (order by annual_amount)::bigint as p25,
                   percentile_cont(0.75) within group (order by annual_amount)::bigint as p75,
                   min(annual_amount)::bigint as min_annual,
                   max(annual_amount)::bigint as max_annual
            from propai_rents
            where {' and '.join(clauses)}
            """,
            tuple(params),
        )[0]
    except Exception:
        return None
    if not row.get("n"):
        return None
    return {
        "listings": int(row["n"]),
        "avg_annual_rent_aed": None if row.get("avg_annual") is None else int(row["avg_annual"]),
        "median_annual_rent_aed": None if row.get("median_annual") is None else int(row["median_annual"]),
        "typical_range_annual_aed": [
            None if row.get("p25") is None else int(row["p25"]),
            None if row.get("p75") is None else int(row["p75"]),
        ],
        "min_annual_rent_aed": None if row.get("min_annual") is None else int(row["min_annual"]),
        "max_annual_rent_aed": None if row.get("max_annual") is None else int(row["max_annual"]),
        "note": "Registered Prop-AI rents (propai_rents).",
    }


def project_payment_plans(project_key: str | None = None, name: str | None = None) -> dict | None:
    """Payment plans from propai_project_plans for a project key or name."""
    key = str(project_key or "").strip()
    needle = str(name or "").strip()
    row = None
    try:
        if key:
            found = fetch(
                "select location_key, payment_plans, property_types "
                "from propai_project_plans where location_key = %s limit 1",
                (key,),
            )
            row = found[0] if found else None
        if row is None and needle:
            found = fetch(
                """
                select p.location_key, p.payment_plans, p.property_types, pr.name
                from propai_project_plans p
                join propai_projects pr on pr.key = p.location_key
                where pr.name ilike %s
                order by jsonb_array_length(coalesce(p.payment_plans, '[]'::jsonb)) desc
                limit 1
                """,
                (f"%{needle}%",),
            )
            row = found[0] if found else None
    except Exception:
        return None
    if not row:
        return None
    plans = row.get("payment_plans") or []
    if isinstance(plans, str):
        try:
            import json
            plans = json.loads(plans)
        except Exception:
            plans = []
    if not isinstance(plans, list) or not plans:
        return {
            "location_key": row.get("location_key"),
            "name": row.get("name"),
            "payment_plans": [],
            "property_types": row.get("property_types"),
            "note": "No payment plan recorded for this project in Prop-AI.",
        }
    return {
        "location_key": row.get("location_key"),
        "name": row.get("name"),
        "payment_plans": plans,
        "property_types": row.get("property_types"),
        "note": "From propai_project_plans.",
    }


_BROKER_COLUMNS = (
    "brn, name_en, agency_name, card_rank, card_rank_id, orn, license_number, "
    "awards_count, card_expiry_date, photo_url, office_rank"
)
_BROKER_PUBLIC = (
    "id", "brn", "name", "name_en", "agency_name", "card_rank", "orn",
    "license_number", "awards_count", "card_expiry_date", "photo_url", "office_rank",
)


def _public_broker(row: dict) -> dict:
    """Customer-facing broker fields. Email and phone stay out."""
    expiry = row.get("card_expiry_date")
    expiry_text = str(expiry)[:10] if expiry else None
    name = str(row.get("name_en") or "").strip() or None
    brn = str(row.get("brn") or "").strip()
    awards = row.get("awards_count")
    return {
        "id": brn,
        "brn": brn,
        "name": name,
        "name_en": name,
        "agency_name": str(row.get("agency_name") or "").strip() or None,
        "card_rank": str(row.get("card_rank") or "").strip() or None,
        "orn": str(row.get("orn") or "").strip() or None,
        "license_number": str(row.get("license_number") or "").strip() or None,
        "awards_count": None if awards is None else int(awards),
        "card_expiry_date": expiry_text,
        "photo_url": str(row.get("photo_url") or "").strip() or None,
        "office_rank": str(row.get("office_rank") or "").strip() or None,
    }


_BROKER_POOL = 80


def _broker_rows(name=None, brn=None, brns=None, ranks=None, limit: int = 8) -> list[dict]:
    parts = ["coalesce(name_en, '') <> ''", "(card_expiry_date is null or card_expiry_date >= current_date)"]
    params: list = []
    wanted = str(brn or "").strip()
    if wanted:
        parts.append("brn = %s")
        params.append(wanted)
    elif brns:
        ids = [str(item).strip() for item in brns if str(item).strip()]
        if not ids:
            return []
        parts.append("brn = any(%s)")
        params.append(ids)
    else:
        text = str(name or "").strip()
        if text:
            if re.fullmatch(r"\d{3,12}", text):
                parts.append("brn = %s")
                params.append(text)
            else:
                parts.append("(name_en ilike %s or agency_name ilike %s)")
                like = f"%{text}%"
                params.extend([like, like])
        if ranks == "top":
            parts.append("lower(coalesce(card_rank, '')) like %s")
            params.append("%five%star%")
        elif ranks == "mid":
            parts.append(
                "(lower(coalesce(card_rank, '')) like %s "
                "or lower(coalesce(card_rank, '')) like %s)"
            )
            params.extend(["%four%star%", "%three%star%"])
    rows = fetch(
        f"""
        select {_BROKER_COLUMNS}
        from propai_brokers
        where {' and '.join(parts)}
        order by card_rank_id desc nulls last, awards_count desc nulls last, brn
        limit %s
        """,
        tuple([*params, limit]),
    )
    return rows or []


def _place_seed(place: str) -> int:
    return int(hashlib.sha256((place or "").strip().lower().encode()).hexdigest(), 16)


_WHOLE_MARKET = {
    "dubai",
    "uae",
    "u.a.e",
    "u.a.e.",
    "united arab emirates",
    "emirate of dubai",
    "dubai uae",
    "dubai, uae",
}
# Cities and emirates ACOT does not cover. Checked before any DLD lookup so a
# foreign name can never be used as a seed for Dubai licensed agents.
_OUTSIDE_DUBAI = {
    "chennai", "mumbai", "delhi", "new delhi", "bangalore", "bengaluru",
    "hyderabad", "kolkata", "calcutta", "pune", "ahmedabad", "kochi", "goa",
    "anantapur", "vijayawada", "visakhapatnam", "tirupati", "warangal",
    "coimbatore", "madurai", "mysore", "mysuru", "nagpur", "jaipur", "lucknow",
    "london", "manchester", "birmingham", "paris", "berlin", "rome", "madrid",
    "new york", "nyc", "los angeles", "toronto", "singapore", "hong kong",
    "tokyo", "sydney", "melbourne", "cairo", "istanbul", "moscow",
    "doha", "riyadh", "jeddah", "kuwait", "bahrain", "muscat",
    "abu dhabi", "abudhabi", "sharjah", "ajman", "fujairah",
    "ras al khaimah", "rak", "umm al quwain", "al ain",
}
def _normalize_place(place) -> str:
    text = re.sub(r"\s+", " ", str(place or "").strip(" .?!,;:'\""))
    text = re.sub(r"^(?:the|in|at|for)\s+", "", text, flags=re.I)
    # Chip / spoken aliases: "Jumeirah Village Circle (JVC)" → community name.
    # Leaving "(JVC)" made resolve_dubai_place fuzzy-match unrelated projects.
    text = re.sub(r"\s*\([^)]{1,40}\)", "", text)
    # Drop budget tails so "Dubai starting above AED 5 million" → "Dubai".
    text = re.sub(
        r"\b(?:starting(?:\s+(?:above|from|at))?|above|over|under|below|up\s+to|"
        r"around|about|budget|max(?:imum)?|min(?:imum)?|price|prices|"
        r"aed|dh|dhs)\b.*$",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\s+(?:area|community|city|emirate|details?|agents?|brokers?)$",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r",?\s*dubai$", "", text, flags=re.I).strip()
    return " ".join(text.split())


def _static_dubai_names() -> dict[str, str]:
    names = {key.lower(): ALIASES[key] for key in ALIASES}
    for proper in ALIASES.values():
        names[proper.lower()] = proper
    extras = (
        "Dubai Marina", "Business Bay", "Downtown Dubai", "Palm Jumeirah",
        "Jumeirah Village Circle", "Jumeirah Village Triangle",
        "Jumeirah Lake Towers", "Jumeirah Beach Residence", "Dubai Hills Estate",
        "Dubai Creek Harbour", "Dubai Silicon Oasis", "Dubai Sports City",
        "Dubai Investments Park", "Al Barsha", "Al Furjan", "Arabian Ranches",
        "Motor City", "Damac Hills", "Meydan", "City Walk", "DIFC",
        "Dubai Harbour", "Dubai South", "MBR City", "Mohammed Bin Rashid City",
        "International City", "Discovery Gardens", "Dubai Production City",
        "Dubai Studio City", "Jumeirah Islands", "Jumeirah Park", "The Springs",
        "The Meadows", "Emirates Hills", "The Lakes", "The Views", "Al Jaddaf",
        "Deira", "Bur Dubai", "Karama", "Mirdif", "Town Square", "Tilal Al Ghaf",
        "Emaar Beachfront", "Bluewaters", "Bluewaters Island", "Dubai Islands",
        "Port De La Mer", "La Mer", "Arjan",
    )
    for proper in extras:
        names.setdefault(proper.lower(), proper)
    # The data stores numbered master plans in Roman numerals (ARABIAN RANCHES III);
    # "Arabian Ranches 3" must stay on that master, not the original.
    for number, roman in (("2", "II"), ("3", "III")):
        proper = f"Arabian Ranches {roman}"
        names[proper.lower()] = proper
        names[f"arabian ranches {number}"] = proper
        names[f"arabian ranches-{number}"] = proper
    return {**names, **_AREA_ALIASES}


def canonical_area_name(label: str, *, aliases=None) -> str:
    """Expand verified spellings without changing a supplied project or numbered phase."""
    name = " ".join(label.split()).strip(" .?!")
    return (aliases if aliases is not None else _static_dubai_names()).get(name.casefold(), name)


def is_outside_dubai(place) -> bool:
    """True for a named city or emirate that is not Dubai."""
    return outside_dubai_city(place) is not None


def outside_dubai_city(text) -> str | None:
    """The foreign city/emirate named in this text, if any."""
    blob = str(text or "").lower()
    if not blob:
        return None
    if known_dubai_label(text):
        return None
    for city in sorted(_OUTSIDE_DUBAI, key=len, reverse=True):
        if re.search(rf"\b{re.escape(city)}\b", blob):
            return " ".join(part.capitalize() for part in city.split())
    return None


def _compact_place(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _outside_compacts() -> set[str]:
    return {_compact_place(city) for city in _OUTSIDE_DUBAI}


def _fuzzy_dubai_label(compact: str, known: dict[str, str]) -> str | None:
    """One known Dubai name within 1–2 letter edits. Ties stay unmatched."""
    from app.retrieval.hybrid.question_text import _edit_distance

    scored: dict[str, int] = {}
    for name, proper in known.items():
        name_compact = _compact_place(name)
        if abs(len(compact) - len(name_compact)) > 2:
            continue
        dist = _edit_distance(compact, name_compact)
        if dist > 2:
            continue
        previous = scored.get(proper)
        if previous is None or dist < previous:
            scored[proper] = dist
    if not scored:
        return None
    best = min(scored.values())
    winners = [proper for proper, dist in scored.items() if dist == best]
    if len(winners) != 1:
        return None
    return winners[0]


def known_dubai_label(place) -> str | None:
    """Whole-market or a known Dubai community from the static list. Does not query the database."""
    known = _static_dubai_names()
    exact = " ".join(str(place or "").strip(" .?!,;:'\"").lower().split())
    if exact in known:
        return known[exact]
    raw = _normalize_place(place)
    if not raw:
        whole = re.sub(r"\s+", " ", str(place or "").strip(" .?!,;:'\"")).lower()
        if whole in _WHOLE_MARKET or re.sub(r",?\s*dubai$", "", whole).strip() == "":
            return "Dubai"
        return None
    key = raw.lower()
    if key in _WHOLE_MARKET:
        return "Dubai"
    if key in known:
        return known[key]
    compact = _compact_place(key)
    if len(compact) < 4:
        return None
    for name, proper in known.items():
        if _compact_place(name) == compact:
            return proper
    if key in _OUTSIDE_DUBAI or compact in _outside_compacts():
        return None
    if len(compact) < 5:
        return None
    return _fuzzy_dubai_label(compact, known)


def resolve_dubai_place(place) -> str | None:
    """Canonical Dubai area/project name, 'Dubai' for the whole market, or None if out of coverage."""
    if is_outside_dubai(place):
        return None
    known = known_dubai_label(place)
    if known:
        return known
    raw = _normalize_place(place)
    key = raw.lower()
    if len(key) < 3:
        return None
    like = "%" + re.sub(r"([%_\\])", r"\\\1", key) + "%"
    try:
        rows = fetch(
            """
            select label, area, master, 1 as weight
            from propai_places
            where level in ('area', 'master')
              and (
                lower(btrim(coalesce(label, ''))) = %s
                or lower(btrim(coalesce(area, ''))) = %s
                or lower(btrim(coalesce(master, ''))) = %s
                or (length(%s) >= 5 and (
                    lower(label) like %s
                    or lower(area) like %s
                    or lower(coalesce(master, '')) like %s
                ))
              )
            union all
            select name as label, area, master_project as master, 2 as weight
            from propai_projects
            where coalesce(name, '') <> ''
              and (
                lower(btrim(name)) = %s
                or lower(btrim(coalesce(area, ''))) = %s
                or lower(btrim(coalesce(master_project, ''))) = %s
                or (length(%s) >= 5 and (
                    lower(name) like %s
                    or lower(area) like %s
                    or lower(coalesce(master_project, '')) like %s
                ))
              )
            order by weight
            limit 5
            """,
            (key, key, key, key, like, like, like, key, key, key, key, like, like, like),
        )
    except Exception:
        return None
    if not rows:
        return None
    row = rows[0]
    return (
        str(row.get("label") or row.get("master") or row.get("area") or "").strip()
        or None
    )


def seeded_broker_pick(rows: list[dict], place: str | None, limit: int, shuffle: bool) -> list[dict]:
    """Stable per place: same community keeps the same slice, another community shifts."""
    public = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "name_en" in row or "card_rank_id" in row:
            public.append(_public_broker(row))
        else:
            public.append(dict(row))
    if not public:
        return []
    cap = max(1, min(int(limit or 5), 10))
    seed = _place_seed(place or "")
    if shuffle:
        picked = list(public)
        random.Random(seed).shuffle(picked)
        return picked[:cap]
    if len(public) <= cap:
        return public
    start = seed % (len(public) - cap + 1)
    return public[start:start + cap]


def list_brokers(name=None, brn=None, limit: int = 8, place=None, band=None) -> list[dict]:
    """Named lookup, or a place-seeded slice of Five Star (top) / 3-4 star (mid) brokers."""
    cap = max(1, min(int(limit or 8), 10))
    if (place and is_outside_dubai(place)) or (name and not brn and is_outside_dubai(name)):
        return []
    if name or brn:
        rows = _broker_rows(name=name, brn=brn, limit=cap)
        if rows or not str(name or "").strip() or brn:
            return [_public_broker(row) for row in rows]
        try:
            from app.retrieval.propai_vector_search import search_propai
            hits = search_propai(str(name).strip(), table="brokers", limit=cap)
        except Exception:
            return []
        ids = [str(hit.get("brn") or "").strip() for hit in hits if hit.get("brn")]
        if not ids:
            return []
        found = [_public_broker(row) for row in _broker_rows(brns=ids, limit=cap)]
        by_id = {row["brn"]: row for row in found}
        return [by_id[item] for item in ids if item in by_id][:cap]

    pool = max(_BROKER_POOL, cap)
    if band == "mid":
        rows = _broker_rows(ranks="mid", limit=pool)
        if not rows:
            all_rows = _broker_rows(limit=pool)
            rows = all_rows[len(all_rows) // 2:] or all_rows
        return seeded_broker_pick(rows, place, cap, shuffle=True)
    if band == "top" or place:
        rows = _broker_rows(ranks="top", limit=pool)
        if not rows:
            rows = _broker_rows(limit=pool)
        return seeded_broker_pick(rows, place, cap, shuffle=False)
    return [_public_broker(row) for row in _broker_rows(limit=cap)]


def sale_summary(communities) -> dict | None:
    """Project count and median recent sale for a place in the new data."""
    asked = _expanded(communities)
    if not asked:
        return None
    official = _official_areas(asked)
    project_lock, project_params = contains_place_sql(["master_project", "area", "name"], asked)
    sales_lock, sales_params = sales_place_sql(asked, official)
    try:
        projects = fetch(
            f"""
            select count(*)::int as n
            from propai_projects
            where coalesce(name, '') <> ''
              and {project_lock}
            """,
            tuple(project_params),
        )[0]["n"]
        sales = fetch(
            f"""
            select count(*)::int as n,
                   percentile_cont(0.5) within group (order by sale_price)::bigint as median
            from propai_sales
            where {CLEAN_SALE}
              and instance_date >= current_date - interval '{int(RECENT_SALE_MONTHS)} months'
              and {sales_lock}
            """,
            tuple(sales_params),
        )[0]
    except Exception:
        return None
    if not projects and not sales.get("n"):
        return None
    median = sales.get("median")
    return {
        "projects": projects,
        "sales": sales.get("n") or 0,
        "median_recent_sale_aed": None if median is None else int(median),
        "note": (
            f"Recorded sales from the last {int(RECENT_SALE_MONTHS)} months in the new data. "
            "Prefer this price over an older starting price."
        ),
    }


# ---------------------------------------------------------------------------
# Named project: everything on record for one project (details, sales, rents)
# ---------------------------------------------------------------------------

_NAME_LEAD_WORDS = {
    "a", "an", "the", "of", "in", "at", "on", "for", "from", "to", "about", "is", "are", "was", "and", "or", "vs",
    "versus", "with", "near", "me", "show", "tell", "give", "send", "find", "get", "compare", "does", "do", "did",
    "where", "what", "when", "who", "which", "how", "whats", "s", "buy", "rent", "like", "called", "named", "project",
    "building", "tower", "units", "apartments", "villas", "flats", "price", "prices", "sales", "brochure", "details",
    "info", "detail", "by", "than", "into", "inside", "between", "any", "all", "my", "your", "our", "this", "that",
}


_NAME_TAIL_WORDS = _NAME_LEAD_WORDS | {
    "brochure", "brochures", "floor", "floorplan", "floorplans", "plan", "plans", "pdf", "pls", "plz", "please",
    "located", "location", "developer", "completion", "completing", "handover", "amenities", "payment", "off",
    "ready", "launch", "layout", "layouts", "photos", "pics", "sales", "transactions", "rent", "rents", "yield",
}


def project_mention_candidates(question: str | None) -> list[dict]:
    """Resolve whole project names while retaining duplicate names for clarification.

    Never a community/area name, so "projects in Dubai Sports City" stays a browse.
    """
    text = question or ""
    if len(text.strip()) < 3:
        return []
    rows = fetch(
        """
        select name, location_key as key, key as catalog_key, master_project, area,
               developer, end_date, offplan_status, status_group, left(description, 3600) as description
        from propai_projects
        where (length(name) >= 5 or name ~ '^[A-Za-z]{1,4}[0-9]{1,3}$') and not is_plot
          and location_key is not null
          and position(upper(name) in upper(%s)) > 0
        order by length(name) desc, name, location_key
        limit 32
        """,
        (text,),
    )
    matches = []
    for row in rows or []:
        name = str(row.get("name") or "")
        match = re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text, re.I)
        if not match or known_dubai_label(name):
            continue
        if any(start <= match.start() and match.end() <= end and (start, end) != match.span()
               for start, end, _ in matches):
            continue  # A complete phase name wins over a name inside it.
        if re.match(r"\s+(?:phase\s+|tower\s+|building\s+)?(?:[1-9]\d?|II|III|IV|V)\b(?![.,]\d|\s*[- ]?(?:bed|br|bhk|million|m\b|k\b))", text[match.end():], re.I):
            continue  # A missing numbered phase cannot silently become its namesake.
        before = re.search(r"([a-z]+)\W*$", text[:match.start()], re.I)
        if " " not in name.strip() and before and before[1].lower() not in _NAME_LEAD_WORDS:
            continue  # "ambergate vista" is an unknown name, not the project "Vista" (100-question run, 8 Dec).
        if not any(existing["key"] == row["key"] for _, _, existing in matches):
            matches.append((*match.span(), row))
    return [row for _, _, row in matches]


def exact_project_candidates(subject: str) -> list[dict]:
    """Find the whole project name when the buyer explicitly asks for a named fact."""
    normalized = re.sub(r"[^A-Z0-9]", "", subject.upper())
    if not normalized:
        return []
    def lookup(name_expression):
        return fetch(f"""
        select distinct on (location_key) name, location_key as key, key as catalog_key,
               master_project, area, coalesce(nullif(btrim(developer), ''), developer_group) as developer, end_date, offplan_status, status_group
        from propai_projects
        where not is_plot and location_key is not null
          and regexp_replace(upper({name_expression}), '[^A-Z0-9]', '', 'g') = %s
        order by location_key, key limit 8
        """, (normalized,)) or []

    candidates = lookup("name")
    if candidates or len(normalized) < 6:
        return candidates
    # The catalog sometimes prefixes the registered label with a development description.
    # Match the entire remaining name, preserving phase and tower numbers.
    return lookup("regexp_replace(name, '^(the )?residences at[[:space:]]+', '', 'i')")


def comparison_building_candidates(subject: str) -> list[dict]:
    """Find a registered building identity without substituting its parent project's records."""
    words = re.findall(r"[A-Z0-9]+", subject.upper())
    if not words:
        return []
    label = " ".join(words)
    pattern = "^[[:space:]]*" + "[[:space:][:punct:]]+".join(words)
    suffix = "(-[0-9]+)?" if words[-1].isdigit() else ""
    rows = fetch(
        f"""
        select distinct key, building_name, project_name, master_project, area
        from (
            select location_key_project as key, upper(btrim(building_name_prop_ai)) as building_name,
                   upper(btrim(project_name_prop_ai)) as project_name,
                   upper(btrim(master_project_prop_ai)) as master_project, upper(btrim(area_name_prop_ai)) as area
            from propai_sales
            where {CLEAN_SALE} and location_key_project is not null
              and upper(building_name_prop_ai) ~ %s
            union all
            select location_key_project, upper(btrim(building_name_prop_ai)), upper(btrim(project_name_prop_ai)),
                   upper(btrim(master_project_prop_ai)), upper(btrim(area_name_prop_ai))
            from propai_rents
            where deleted_at is null and location_key_project is not null
              and upper(building_name_prop_ai) ~ %s
        ) candidates
        """,
        (pattern + suffix + "[[:space:]]*$",) * 2,
    )
    exact = [row for row in rows if " ".join(re.findall(r"[A-Z0-9]+", row["building_name"])) == label]
    selected = exact or [row for row in rows if row["project_name"] == " ".join(words[:-1])]
    unique = {}
    for row in selected:
        name = subject if row in exact else _place_label(row["building_name"])
        unique.setdefault((row["key"], row["building_name"]), {**row, "name": name})
    return list(unique.values())


def catalog_only_project_candidates(subject: str) -> list[dict]:
    """Find exact catalog records that have no verified transaction identity."""
    normalized = re.sub(r"[^A-Z0-9]", "", subject.upper())
    if not normalized:
        return []
    return fetch(
        """
        select name, key as catalog_key, master_project, area, coalesce(nullif(btrim(developer), ''), developer_group) as developer,
               usage, status_group, development_status
        from propai_projects
        where not is_plot and nullif(btrim(location_key), '') is null
          and regexp_replace(upper(name), '[^A-Z0-9]', '', 'g') = %s
        order by key limit 8
        """,
        (normalized,),
    ) or []


def community_qualified_project_candidates(subject: str) -> list[dict]:
    """Find separately listed projects whose names add a verified geographic qualifier."""
    words = re.findall(r"[a-z0-9]+", subject.lower())
    if not 2 <= len(words) <= 8:
        return []
    gap = r"(?: [a-z]+){1,3} "
    patterns = [" ".join(words[:i]) + gap + " ".join(words[i:]) for i in range(1, len(words))]
    rows = fetch(
        """
        select distinct on (location_key) name, key as catalog_key, location_key,
               master_project, area, developer, status_group, completion_date::date as completion_date
        from propai_projects
        where not is_plot and nullif(btrim(location_key), '') is not null
          and upper(coalesce(development_status, '')) <> 'CANCELLED'
          and btrim(regexp_replace(lower(name), '[^a-z0-9]+', ' ', 'g')) ~ %s
        order by location_key, key limit 12
        """,
        ("^(?:" + "|".join(patterns) + ")$",),
    ) or []
    candidates = []
    for row in rows:
        name_words = re.findall(r"[a-z0-9]+", row["name"].lower())
        extra = len(name_words) - len(words)
        places = [" " + " ".join(re.findall(r"[a-z0-9]+", (row.get(field) or "").lower())) + " "
                  for field in ("master_project", "area")]
        if 1 <= extra <= 3 and any(
            name_words[:i] + name_words[i + extra:] == words
            and any(" " + " ".join(name_words[i:i + extra]) + " " in place for place in places)
            for i in range(1, len(words))
        ):
            candidates.append(row)
    return candidates


def project_in_question(question: str | None) -> dict | None:
    projects = project_mention_candidates(question)
    return projects[0] if len(projects) == 1 else None


def _live_project_details(key: str) -> dict:
    """Return Prop-AI details even when the local cache is read-only."""
    import json
    import logging
    import urllib.parse

    import httpx

    try:
        resp = httpx.get(
            os.getenv("PROPAI_BASE_URL", "https://api.prop-ai.com").rstrip("/")
            + "/data/projects/details/" + urllib.parse.quote(key, safe=""),
            headers={"x-api-key": os.getenv("PROPAI_API_KEY", "")},
            timeout=20,
        )
        if resp.status_code not in (200, 404):
            return {}
        data = resp.json() if resp.status_code == 200 else {}
        data = data.get("data", data) if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"live project details failed for {key}: {exc}")
        return {}

    try:
        from app.database.postgres import execute

        execute(
            "insert into propai_project_details(location_key, payload) values (%s, %s) "
            "on conflict (location_key) do update set payload = excluded.payload, fetched_at = now() "
            "where excluded.payload <> '{}'::jsonb",  # an empty answer never wipes the details already saved
            (key, json.dumps(data)),
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("Project details cache write failed (%s)", type(exc).__name__)
    return data


def project_details(key: str) -> dict:
    """Saved Prop-AI project details (amenities, highlights, layouts, payment plans, documents),
    plus amenities from the developer's official site when Prop-AI has none."""
    try:
        rows = fetch(
            "select payload, web_amenities, official_url from propai_project_details where location_key = %s",
            (key,),
        )
    except Exception:
        rows = []
    if not rows:
        return _live_project_details(key)
    row = rows[0]
    payload = dict(row.get("payload") or {})
    if row.get("web_amenities") and not payload.get("amenities_1"):
        payload["web_amenities"] = row["web_amenities"]
        payload["amenities_source"] = row.get("official_url")
    return payload


def _numbered(payload: dict, prefix: str) -> list[str]:
    items = []
    for n in range(1, 80):
        value = payload.get(f"{prefix}_{n}")
        if value is None:
            if n > 3 and payload.get(f"{prefix}_{n + 1}") is None:
                break
            continue
        value = str(value).strip()
        if value and value.lower() not in ("none", "null", "not found"):
            items.append(value)
    return items


# A few Land sales among a project's unit sales are the developer buying the site, not homes sold (same rule as its page).
# Takes the project key as its one parameter.
_SITE_LAND = """(property_type is distinct from 'Land' or (
    select count(*) filter (where x.property_type = 'Land') > count(*) filter (where x.property_type is distinct from 'Land')
    from propai_sales x where x.location_key_project = %s and x.deleted_at is null))"""


def project_fact_sheet(key: str) -> dict:
    """Features, amenities, layouts, payment plans, sales, building specs and rents for one project key."""
    d = project_details(key) or {}
    proj = {}
    try:
        rows = fetch(
            """
            select name, area, master_project, coalesce(nullif(btrim(developer), ''), developer_group) as developer, usage, status_group, development_status,
                   offplan_status, offplan_completion_year, completion_date::text as completion_date,
                   percent_completed::float8 as percent_completed, project_number, description
            from propai_projects
            where key = %s or location_key = %s
            limit 1
            """,
            (key, key),
        )
        proj = rows[0] if rows else {}
    except Exception as exc:
        print(f"project base facts failed: {exc}")
    layouts = [
        {k: v for k, v in row.items() if v not in (None, "") and "http" not in str(v) and k != "floorplan_name"}
        for row in (d.get("layouts") or []) if isinstance(row, dict)
    ]
    docs = {}
    for k in ("docs_brochure", "docs_floorplans"):
        links = [u for u in (d.get(k) or []) if isinstance(u, str)]
        if links:
            docs[k.removeprefix("docs_")] = len(links)
    facts = {
        "name": proj.get("name"),
        "area": proj.get("area"),
        "master_project": proj.get("master_project"),
        "developer": proj.get("developer"),
        "usage": proj.get("usage"),
        "status_group": proj.get("status_group"),
        "development_status": proj.get("development_status"),
        "percent_completed": proj.get("percent_completed"),
        "completion_date": proj.get("completion_date"),
        "building_description": proj.get("description"),
        "executive_summary": d.get("executive_summary"),
        "project_details": d.get("project_details"),
        "amenities": _numbered(d, "amenities") or list(d.get("web_amenities") or []),
        "amenities_source": d.get("amenities_source") and f"developer website {d['amenities_source']}",
        "highlights": _numbered(d, "highlight"),
        "value_propositions": _numbered(d, "value_proposition"),
        "floors": d.get("building_floors_developer"),
        "property_types": d.get("property_types"),
        "layouts": layouts,
        "payment_plans": [p for p in (d.get("payment_plan_details") or [])
                          if isinstance(p, dict) and p.get("payment_plan") not in (None, "Not Found")],
        "service_charges_with_ac": d.get("service_charges_with_ac"),
        "developer_details": d.get("developer_details"),
        "delivery_status": d.get("delivery_status"),
        "offplan_status": d.get("offplan_status") or proj.get("offplan_status"),
        "offplan_completion": d.get("offplan_completion_year") or proj.get("offplan_completion_year"),
        "propai_estimated_completion": d.get("propai_estimated_completion"),
        "documents_on_file": docs,
    }
    try:
        sales = fetch(
            f"""
            select count(*)::int as all_time, min(instance_date) as first_sale,
                   percentile_cont(0.5) within group (order by sale_price)::bigint as median_all_time,
                   min(sale_price)::bigint as min_all_time, max(sale_price)::bigint as max_all_time,
                   round(percentile_cont(0.5) within group (order by price_per_sqft))::int as median_psf_all_time,
                   count(*) filter (where instance_date >= now() - interval '12 months')::int as last_12m,
                   percentile_cont(0.5) within group (order by sale_price)
                       filter (where instance_date >= now() - interval '12 months')::bigint as median_12m,
                   min(sale_price) filter (where instance_date >= now() - interval '12 months')::bigint as min_12m,
                   max(sale_price) filter (where instance_date >= now() - interval '12 months')::bigint as max_12m,
                   round(avg(price_per_sqft) filter (where instance_date >= now() - interval '12 months'))::int as avg_psf_12m,
                   min(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as min_sqft,
                   max(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as max_sqft,
                   max(instance_date) as latest
            from propai_sales
            where deleted_at is null and sale_price > 0 and location_key_project = %s and {CLEAN_SALE} and {_SITE_LAND}
            """,
            (key, key),
        )[0]
        by_year = fetch(
            f"""
            select extract(year from instance_date)::int as year, count(*)::int as n,
                   percentile_cont(0.5) within group (order by sale_price)::bigint as median,
                   round(percentile_cont(0.5) within group (order by price_per_sqft))::int as median_psf
            from propai_sales
            where deleted_at is null and sale_price > 0 and location_key_project = %s and {CLEAN_SALE} and {_SITE_LAND}
            group by 1 order by 1
            """,
            (key, key),
        )
        by_beds = fetch(
            f"""
            select bedrooms, count(*)::int as n,
                   percentile_cont(0.5) within group (order by sale_price)::bigint as median,
                   min(sale_price)::bigint as min,
                   max(sale_price)::bigint as max,
                   round(avg(price_per_sqft))::int as avg_psf,
                   min(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as min_sqft,
                   max(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as max_sqft,
                   round(percentile_cont(0.5) within group (order by procedure_area_sqft)
                       filter (where procedure_area_sqft > 0))::int as median_sqft
            from propai_sales
            where deleted_at is null and sale_price > 0 and location_key_project = %s and {CLEAN_SALE} and {_SITE_LAND}
              and instance_date >= now() - interval '12 months'
            group by bedrooms order by bedrooms nulls last
            """,
            (key, key),
        )
        by_beds_all = fetch(
            f"""
            select bedrooms, count(*)::int as n,
                   percentile_cont(0.5) within group (order by sale_price)::bigint as median,
                   min(sale_price)::bigint as min,
                   max(sale_price)::bigint as max,
                   min(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as min_sqft,
                   max(round(procedure_area_sqft)) filter (where procedure_area_sqft > 0)::int as max_sqft
            from propai_sales
            where deleted_at is null and sale_price > 0 and location_key_project = %s and {CLEAN_SALE} and {_SITE_LAND}
            group by bedrooms order by bedrooms nulls last
            """,
            (key, key),
        )
        recent = fetch(
            f"""
            select instance_date as date, sale_price::bigint as price, bedrooms,
                   round(procedure_area_sqft)::int as size_sqft, trans_group_en as type
            from propai_sales
            where location_key_project = %s and {CLEAN_SALE} and {_SITE_LAND}
            order by instance_date desc nulls last limit 6
            """,
            (key, key),
        )
    except Exception as exc:
        print(f"project sales facts failed: {exc}")
        sales, by_year, by_beds, by_beds_all, recent = {}, [], [], [], []
    try:
        rents_all = fetch(
            """
            select count(*)::int as contracts, min(contract_start_date) as first_contract,
                   percentile_cont(0.5) within group (order by annual_amount)::bigint as median_annual
            from propai_rents where deleted_at is null and annual_amount > 0 and location_key_project = %s
            """,
            (key,),
        )[0]
        rents = fetch(
            """
            select count(*)::int as contracts,
                   percentile_cont(0.5) within group (order by annual_amount)::bigint as median_annual,
                   min(annual_amount)::bigint as min_annual, max(annual_amount)::bigint as max_annual,
                   max(contract_start_date) as latest
            from propai_rents
            where deleted_at is null and annual_amount > 0 and location_key_project = %s
              and contract_start_date >= now() - interval '12 months'
            """,
            (key,),
        )[0]
        rent_beds = fetch(
            """
            select bedrooms, count(*)::int as n,
                   percentile_cont(0.5) within group (order by annual_amount)::bigint as median_annual
            from propai_rents
            where deleted_at is null and annual_amount > 0 and location_key_project = %s
              and contract_start_date >= now() - interval '12 months'
            group by bedrooms order by bedrooms nulls last
            """,
            (key,),
        )
    except Exception as exc:
        print(f"project rent facts failed: {exc}")
        rents, rents_all, rent_beds = {}, {}, []
    facts["sales"] = {
        **(sales or {}),
        "by_bedrooms_12m": by_beds,
        "by_bedrooms_all_time": by_beds_all,
        "by_year": by_year,
        "most_recent": recent,
    }
    facts["rents"] = {**(rents or {}), "by_bedrooms_12m": rent_beds, "all_time": rents_all}
    return {k: v for k, v in facts.items() if v not in (None, "", [], {})}


_DOC_KINDS = (("docs_brochure", "Official brochure"), ("docs_floorplans", "Floor plans"), ("docs_masterplan", "Masterplan"))


def _doc_links(value) -> list[str]:
    """Prop-AI stores document links as a list, or as the text of a Python-style list."""
    import json

    if isinstance(value, list):
        return [str(v) for v in value if str(v).startswith("http")]
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            return [str(v) for v in json.loads(value.replace("'", '"')) if str(v).startswith("http")]
        except ValueError:
            return re.findall(r"https://[^'\"\]\s,]+", value)
    return [value] if isinstance(value, str) and value.startswith("http") else []


def project_documents_for_question(question: str | None, *, exact_name: str | None = None) -> dict | None:
    """The named project's official documents (brochure, floor plans, masterplan) with fresh links, or None.

    ACOT QA R06 / AI-013: the brochure is on file for 1,400+ projects but was never shown. Prop-AI links are signed
    for one hour, so they are fetched live; "Creek Beach Surf" must match "Creek Beach - Surf".
    """
    text = re.sub(r"[^A-Z0-9]", "", re.sub(r"^\s*THE\s+", "", (exact_name or question or "").upper()))
    if len(text) < 5:
        return None
    # "the aspirz" must find "Aspirz by Danube": the name without its "by <developer>" part also matches (5+ chars).
    rows = fetch(
        """
        select name, location_key as key, master_project, area, developer
        from (select *, regexp_replace(upper(name), '[^A-Z0-9]', '', 'g') as full_key,
                     regexp_replace(regexp_replace(upper(name), '\\s+BY\\s+.*$', ''), '[^A-Z0-9]', '', 'g') as core_key
              from propai_projects
              where coalesce(name, '') <> '' and length(name) >= 5 and not is_plot) p
        where case when %s then %s in (full_key, core_key)
                   else position(full_key in %s) > 0
                        or (length(core_key) >= 5 and core_key <> full_key and position(core_key in %s) > 0) end
        order by greatest(case when position(full_key in %s) > 0 then length(full_key) else 0 end,
                          case when length(core_key) >= 5 and position(core_key in %s) > 0 then length(core_key) else 0 end) desc,
                 length(name) desc, location_key is null limit 5
        """,
        (bool(exact_name), text, text, text, text, text),
    )
    def whole_name(name: str) -> bool:
        """"coral lantern residences" is an unknown project, not "Residences" nor "Coral By Vision"."""
        core = re.sub(r"\s+by\s+.*$", "", name.strip(), flags=re.I)
        if exact_name or " " in core:
            return True
        found = re.search(rf"(?:([a-z]+)\W+)?{re.escape(core)}(?:\W+([a-z]+))?", question or "", re.I)
        if not found:
            return True  # matched only with punctuation removed; leave it
        before, after = (found[1] or "").lower(), (found[2] or "").lower()
        return (not before or before in _NAME_LEAD_WORDS) and (not after or after in _NAME_TAIL_WORDS)

    row = next((r for r in rows or [] if not known_dubai_label(r.get("name")) and whole_name(r["name"])), None)
    if not row:
        return None
    details = (_live_project_details(row["key"]) if row["key"] else None) or {}  # 390 rows have no Prop-AI key
    docs = []
    for field, label in _DOC_KINDS:
        links = _doc_links(details.get(field) or (details.get("dosc_masterplan") if field == "docs_masterplan" else None))
        for i, url in enumerate(links[:6], 1):
            name = re.sub(r"\.pdf$", "", url.split("?")[0].rsplit("/", 1)[-1], flags=re.I).replace("_", " ")
            docs.append({"kind": label, "url": url, "file": name, "n": i, "of": len(links[:6])})
    return {"project": row["name"], "community": row.get("master_project") or row.get("area"),
            "developer": row.get("developer"), "status": details.get("offplan_status"),
            "completion": details.get("offplan_completion_year"), "documents": docs}


def _link_still_works(url: str) -> bool:
    """Whether a signed Prop-AI link has more than five minutes left."""
    from datetime import datetime, timedelta, timezone

    signed, lasts = re.search(r"X-Amz-Date=(\d{8}T\d{6}Z)", url), re.search(r"X-Amz-Expires=(\d+)", url)
    if not (signed and lasts):
        return False
    start = datetime.strptime(signed[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < start + timedelta(seconds=int(lasts[1]) - 300)


def project_document_link(key: str, file: str) -> str | None:
    """A working link to one of a project's files. Prop-AI is asked (one metered request) only for a file on record
    whose saved link has run out; its answer is saved, so the project's other files then open without asking again."""
    def find(details: dict) -> str | None:
        links = (u for field in ("docs_brochure", "docs_floorplans", "docs_payment_plan", "docs_masterplan", "dosc_masterplan")
                 for u in _doc_links(details.get(field)))
        return next((u for u in links if u.split("?")[0].rsplit("/", 1)[-1] == file), None)

    rows = fetch("select payload from propai_project_details where location_key = %s", (key,))
    saved = find((rows[0].get("payload") if rows else None) or {})
    if not saved or _link_still_works(saved):
        return saved
    return find(_live_project_details(key))


def latest_sale_record(project_name: str | None) -> dict | None:
    """The project's most recent clean DLD sale as one record (date, price, beds, size, transaction number), so chat,
    card and project page quote the same row (ACOT QA R01: one sale's date was paired with another amount)."""
    if not project_name:
        return None
    rows = fetch(
        f"select instance_date, sale_price, bedrooms, procedure_area_sqft, transaction_id from propai_sales "
        f"where {CLEAN_SALE} and upper(project_name_prop_ai) = upper(%s) order by instance_date desc, transaction_id desc limit 1",
        (project_name,),
    )
    return rows[0] if rows else None


def sales_on_project_dates(project_key: str, dates: list) -> list[dict]:
    """Return transaction fields together for a project-card correction."""
    return fetch(
        f"""
        select distinct instance_date::date as sold_on, sale_price::bigint as price, bedrooms,
               transaction_id
        from propai_sales
        where {CLEAN_SALE} and location_key_project = %s and instance_date::date = any(%s::date[])
        order by sold_on desc, price desc, transaction_id
        """,
        (project_key, dates),
    )
