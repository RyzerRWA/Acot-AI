"""
"Compare Dubai Marina and Business Bay": a side-by-side table of two areas, built from the database.

The comparison uses recorded market figures from the same queries as the agent's tools.
"""
from __future__ import annotations

import re
from difflib import get_close_matches

from app.database.postgres import CLEAN_SALE, fetch
from app.listings.tools import ALIASES, area_stats, market_stats

_COMPARE = (
    re.compile(r"^\s*(?:please\s+)?(?:can you\s+)?compar(?:e|ed|ing|ative|ison(?:\s+of)?)(?:\s+between)?\s+(.+?)\s+(?:and|with|to|vs\.?|versus|&)\s+(.+?)\s*[?.!]*$", re.I),
    re.compile(r"^\s*(?:what(?:'s| is)\s+)?(?:the\s+)?difference between\s+(.+?)\s+and\s+(.+?)\s*[?.!]*$", re.I),
    re.compile(r"^\s*(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*[?.!]*$", re.I),
)
# Spoken openers before the real question: "Uh, compare…", "Okay so, Marina vs JVC".
_FILLER = re.compile(r"^\W*(?:(?:uh+|um+|erm|hmm+|ah|so|okay|ok|well|hey|hi|acot|now|and|also|right)\b[\s,.!]*)+", re.I)
_COMPARE_WORD = re.compile(r"\b(?:compar\w*|vs|versus|difference between|better|best|or|rank\w*)\b", re.I)
# Speech-to-text slips for short names that the speech hints don't always fix.
_SPOKEN_SLIPS = {"jbc": "Jumeirah Village Circle"}
# Everyday names whose DLD label differs (ACOT QA AI-005, AI-010: Dubai South and JLT were not recognised).
_PLAIN_NAMES = {"jlt": "jumeirah lakes towers", "jumeirah lake towers": "jumeirah lakes towers",
                "creek harbour": "dubai creek harbour", "creek harbor": "dubai creek harbour",
                "dubai south": "dubai south residential district"}


_COMPARE_STRICT = re.compile(r"\b(?:compar\w*|vs|versus|difference between)\b", re.I)


def looks_like_comparison(question: str) -> bool:
    """"Compare…", "A vs B", or two areas named: the question weighs places against each other."""
    return bool(_COMPARE_STRICT.search(question or "")) or len(areas_in(question)) >= 2
_TRAILING = re.compile(r"\s+(?:for|in terms of|regarding|as|when it comes to|on)\s+.*$", re.I)

_names: dict[str, str] | None = None


def _known_areas() -> dict[str, str]:
    """lower-case name -> proper name, for every community that has projects or rentals."""
    global _names
    if _names is None:
        rows = fetch(
            "select btrim(label) as n from propai_places where level in ('area', 'master')"
        )
        _names = {r["n"].lower(): r["n"] for r in rows if r.get("n")}
    return _names


def _resolve(text: str) -> str | None:
    text = re.sub(r"\s+", " ", _TRAILING.sub("", text or "")).strip(" ?.!,'\"")
    # Speech-to-text can add commas inside a name ("Dubai, Marina").
    text = re.sub(r"\s*,\s*", " ", text)
    text = re.sub(r"^the\s+", "", text, flags=re.I)
    text = re.sub(r"\s+(?:area|community|neighbourhood|neighborhood)$", "", text, flags=re.I)
    known = _known_areas()
    from app.retrieval.propai_catalog import canonical_area_name

    for candidate in (text, re.sub(r",?\s*dubai$", "", text, flags=re.I)):
        key = candidate.lower().strip()
        if not key or len(key) > 60:
            continue
        alias = ALIASES.get(key)
        for name in (canonical_area_name(key).casefold(), _PLAIN_NAMES.get(key),
                     alias.lower() if alias else None, key, f"dubai {key}"):
            if name and name in known:
                return known[name]
    # Speech-to-text slips: "business way" for Business Bay. Only near-identical names count.
    close = get_close_matches(text.lower().strip(), list(known), n=1, cutoff=0.88)
    return known[close[0]] if close else None


def areas_in(question: str) -> list[str]:
    """Known areas named in a question, in the order they appear; a name inside a longer one doesn't count."""
    text = f" {re.sub(r'[^a-z0-9]+', ' ', (question or '').lower())} "
    known = _known_areas()
    keys = {**known, **{alias: known[proper.lower()] for alias, proper in {**ALIASES, **_SPOKEN_SLIPS}.items()
                        if proper.lower() in known},
            **{plain: known[label] for plain, label in _PLAIN_NAMES.items() if label in known}}
    spans = []
    for key, proper in keys.items():
        if len(key) > 2:
            for m in re.finditer(rf"(?<= ){re.escape(key)}(?= )", text):
                spans.append((m.start(), m.end(), proper))
    # "jumeirah village circle" also contains "jumeirah": keep the longest match only.
    kept = [s for s in spans if not any(o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0]) for o in spans)]
    ordered = []
    for _, _, proper in sorted(kept):
        if proper not in ordered:
            ordered.append(proper)
    return ordered


def mentioned_area(question: str) -> str | None:
    """The one known area a question names ("tell me about JVC"), else None."""
    hits = areas_in(question)
    return hits[0] if len(hits) == 1 else None


_official: dict[str, str | None] = {}


def _siblings(label: str, level: str) -> list[str]:
    """A master's other stored DLD label (DUBAI HILLS ESTATE also files sales as DUBAI HILLS)."""
    from app.retrieval.propai_catalog import master_siblings

    return master_siblings(label) if level == "master" else []


def _match(label: str, level: str) -> str:
    return "= any(%s::text[])" if _siblings(label, level) else "= upper(%s)"


def _param(label: str, level: str):
    siblings = _siblings(label, level)
    return [str(label).upper(), *siblings] if siblings else label


def official_area(name: str) -> str | None:
    """The sales-data area for a popular name: Dubai Marina -> MARSA DUBAI, JVC -> AL BARSHA SOUTH FOURTH."""
    # shortcut: cached per process, about 1.5 s on first use of a name; precompute the map if it gets slow.
    if name not in _official:
        rows = fetch(
            "select coalesce((select area from public.propai_area_stats where upper(area) = upper(%s)),"
            " (select area_name_prop_ai from public.propai_sales where upper(master_project_prop_ai) = upper(%s)"
            " group by 1 order by count(*) desc limit 1)) as area",
            (name, name),
        )
        _official[name] = rows[0]["area"] if rows else None
    return _official[name]


def community_market_signals(place: str) -> dict | None:
    """Keep the requested geographic level for both sides of a market summary."""
    from app.retrieval.propai_catalog import canonical_area_name, exact_sales_area

    scope = exact_sales_area(place)
    if not scope:
        # Some catalogue keys append the registered abbreviation to the full name.
        # Only accept a full catalogue match, never a suffix alone.
        canonical = canonical_area_name(place)
        for short, full in ALIASES.items():
            if len(short) <= 4 and full.casefold() == canonical.casefold():
                match = exact_sales_area(f"{canonical} - {short}")
                if match and match[1] == "master":
                    scope = match
                    break
    return market_signals(scope)


def market_signals(official: str | tuple[str, str] | None) -> dict | None:
    """Accept a resolved catalogue scope or a legacy explicit registry district."""
    from app.retrieval.propai_catalog import _CATALOG_LABELS, _REGISTERED_SALE_MASTERS

    if not official:
        return None
    label, level = (official, "area") if isinstance(official, str) else official
    column = {"master": "master_project_prop_ai", "area": "area_name_prop_ai"}.get(level)
    if not column:
        return None
    mapped = _CATALOG_LABELS.get(label.casefold())
    if mapped and mapped[1] == level:
        label = mapped[0]
    sale_label = _REGISTERED_SALE_MASTERS.get(label.casefold(), label) if level == "master" else label
    rows = fetch(
        f"""
        with sales as (
            select instance_date, sale_price, price_per_sqft, property_sub_type_en, development_status
            from public.propai_sales
            where upper({column}) {_match(sale_label, level)} and {CLEAN_SALE}
              and instance_date >= current_date - interval '48 months'
        ), recent as (
            select * from sales where instance_date >= current_date - interval '12 months'
        ), previous as (
            select * from sales where instance_date >= current_date - interval '24 months'
              and instance_date < current_date - interval '12 months'
        ), growth_sample as (
            select price_per_sqft, instance_date >= current_date - interval '12 months' as current_window
            from sales
            where property_sub_type_en = 'Flat' and price_per_sqft > 0
              and (instance_date >= current_date - interval '12 months'
                   or instance_date < current_date - interval '36 months')
        )
        select
            (select count(*)::int from recent) as sales,
            (select count(*)::int from previous) as prev_sales,
            (select percentile_cont(0.5) within group (order by price_per_sqft)::float8
             from recent where price_per_sqft > 0) as psf,
            (select percentile_cont(0.5) within group (order by price_per_sqft)::float8
             from previous where price_per_sqft > 0) as prev_psf,
            (select percentile_cont(0.5) within group (order by sale_price)::float8 from recent
             where property_sub_type_en = 'Flat' and development_status = 'Existing'
             having count(*) >= 30) as median_price,
            (select percentile_cont(0.5) within group (order by price_per_sqft)::float8 from recent
             where property_sub_type_en = 'Flat' and development_status = 'Existing' and price_per_sqft > 0
             having count(*) >= 30) as median_price_psf,
            (select percentile_cont(0.5) within group (order by annual_amount)::float8
             from public.propai_rents
             where upper({column}) {_match(label, level)} and property_type = 'Apartment'
               and deleted_at is null and coalesce(outlier_flag, '') <> 'True' and annual_amount > 0
               and contract_start_date between current_date - interval '12 months' and current_date
             having count(*) >= 30) as median_rent,
            (select percentile_cont(0.5) within group (order by rent_per_sqft)::float8
             from public.propai_rents
             where upper({column}) {_match(label, level)} and property_type = 'Apartment'
               and deleted_at is null and coalesce(outlier_flag, '') <> 'True' and annual_amount > 0
               and rent_per_sqft > 0
               and contract_months between 11 and 13 and units_in_contract = 1
               and contract_start_date between current_date - interval '12 months' and current_date
             having count(*) >= 30) as median_rent_psf,
            (select percentile_cont(0.5) within group (order by price_per_sqft)::float8
             from growth_sample where current_window having count(*) >= 30) as current_flat_psf,
            (select percentile_cont(0.5) within group (order by price_per_sqft)::float8
             from growth_sample where not current_window having count(*) >= 30) as old_flat_psf,
            extract(year from current_date)::int as current_year
        """,
        (_param(sale_label, level), _param(label, level), _param(label, level)),
    )
    row = rows[0] if rows else {}
    if not row.get("sales"):
        return None

    def change(now, before):
        return round(100 * (now / before - 1), 1) if now and before else None

    rent, price = row.get("median_rent"), row.get("median_price")
    rent_psf, price_psf = row.get("median_rent_psf"), row.get("median_price_psf")
    current, old = row.get("current_flat_psf"), row.get("old_flat_psf")
    growth = round(100 * ((current / old) ** (1 / 3) - 1), 1) if current and old else None
    year = row["current_year"]
    return {
        "price_psf": round(row["psf"]) if row.get("psf") else None,
        "price_psf_change_pct": change(row.get("psf"), row.get("prev_psf")),
        "sales_12m": row["sales"],
        "sales_change_pct": change(row["sales"], row.get("prev_sales")),
        "gross_yield_pct": round(100 * rent_psf / price_psf, 1) if rent_psf and price_psf else None,
        "growth_3y_pct": growth,
        "growth_years": (year - 3, year) if growth is not None else None,
    }


def appreciation_evidence(place: str) -> dict:
    """Compare the same completed-apartment price measure over two equal windows."""
    from app.retrieval.propai_catalog import exact_catalog_area

    cohort = exact_catalog_area(place)
    if not cohort:
        return {"area": place, "lookup": "unresolved"}
    label, level = cohort
    column = {"master": "master_project_prop_ai", "area": "area_name_prop_ai"}.get(level)
    if column is None:
        return {"area": place, "lookup": "unresolved"}
    rows = fetch(
        f"""
        with sample as (
            select instance_date, price_per_sqft,
                   instance_date >= current_date - interval '12 months' as recent
            from public.propai_sales
            where upper(btrim({column})) {_match(label, level)} and {CLEAN_SALE}
              and property_sub_type_en = 'Flat' and development_status = 'Existing'
              and price_per_sqft > 0
              and instance_date between current_date - interval '24 months' and current_date
        )
        select
            count(*) filter (where recent) as recent_sales,
            count(*) filter (where not recent) as previous_sales,
            percentile_cont(0.5) within group (order by price_per_sqft) filter (where recent) as recent_median,
            percentile_cont(0.5) within group (order by price_per_sqft) filter (where not recent) as previous_median,
            max(instance_date)::date as latest_sale,
            current_date::date as window_end
        from sample
        """,
        (_param(label, level),),
    )
    row = rows[0] if rows else {}
    current, previous = row.get("recent_median"), row.get("previous_median")
    current_count, previous_count = (row.get(key) or 0 for key in ("recent_sales", "previous_sales"))
    enough = min(current_count, previous_count) >= 30 and current and previous
    return {
        "area": place, "catalog_label": label, "location_level": level, "lookup": "completed",
        "measure": "median AED per sq ft for recorded completed-apartment sales",
        "windows": "trailing 12 months versus the preceding 12 months", "window_end": row.get("window_end"),
        "recent_sales": current_count, "previous_sales": previous_count, "latest_sale": row.get("latest_sale"),
        "recent_psf": round(current) if current and current_count >= 30 else None,
        "previous_psf": round(previous) if previous and previous_count >= 30 else None,
        "change_pct": round(100 * (current / previous - 1), 1) if enough else None,
    }


def parse_area_comparison(question: str) -> tuple[str, str] | None:
    """The two area names when the question compares two known areas, else None (the agent handles it)."""
    question = _FILLER.sub("", question or "")
    for pattern in _COMPARE:
        match = pattern.match(question)
        if match:
            first, second = _resolve(match.group(1)), _resolve(match.group(2))
            if first and second and first != second:
                return first, second
            break
    # Spoken questions add words around the names: "compare those 2 like Dubai Marina and Business Bay".
    if _COMPARE_WORD.search(question):
        named = areas_in(question)
        if len(named) == 2:
            return named[0], named[1]
    return None


# ----------------------------------------------------------------------------- numbers

def _aed(value) -> str:
    return f"AED {int(round(value)):,}"


def _facts(area: str) -> dict:
    projects = market_stats({"communities": [area]}).output
    rentals = area_stats({"areas": [area]}).output
    prow = (projects.get("rows") or [{}])[0]
    rrow = (rentals.get("rows") or [{}])[0]
    years = projects.get("handover_years") or []
    top_year = max(years, key=lambda y: y["projects"]) if years else None
    beds = prow.get("bedrooms_offered") or []
    return {
        "projects": int(prow.get("projects") or 0),
        "min_price": prow.get("min_starting_price_aed"),
        "median_price": prow.get("median_starting_price_aed"),
        "beds": beds if len(beds) == 2 else None,
        "top_year": top_year,
        "listings": int(rrow.get("listings") or 0),
        "rent_median": rrow.get("median_annual_rent_aed"),
        "rent_range": rrow.get("typical_range_annual_aed"),
        "rent_psf": rrow.get("avg_rent_per_sqft_per_year_aed"),
    }


def _beds_text(beds) -> str:
    if not beds:
        return "n/a"
    low, high = beds
    if low == high:
        return "Studios" if low == 0 else f"{low} bedroom" + ("s" if low != 1 else "")
    return f"Studios to {high} bedrooms" if low == 0 else f"{low} to {high} bedrooms"


def _cells(f: dict) -> list[tuple[str, str]]:
    price = "n/a"
    if f["min_price"]:
        price = f"from {_aed(f['min_price'])}"
        if f["median_price"] and f["projects"] >= 3:
            price += f" (median {_aed(f['median_price'])})"
    handover = "n/a"
    if f["top_year"] and f["projects"]:
        handover = f"mostly {f['top_year']['year']} ({f['top_year']['projects']} of {f['projects']})" \
            if f["projects"] > 1 else str(f["top_year"]["year"])
    rent = "n/a"
    if f["rent_median"]:
        rent = f"median {_aed(f['rent_median'])}"
        if f["rent_range"]:
            rent += f", typically {_aed(f['rent_range'][0])} to {_aed(f['rent_range'][1])}"
    return [
        ("Projects for sale (off-plan)", str(f["projects"])),
        ("Starting prices", price),
        ("Bedrooms offered", _beds_text(f["beds"])),
        ("Handover", handover),
        ("Registered rental contracts", str(f["listings"])),
        ("Yearly rent", rent),
        ("Rent per sqft / year", _aed(f["rent_psf"]) if f["rent_psf"] else "n/a"),
    ]


def _conclusion(a: str, b: str, fa: dict, fb: dict) -> list[str]:
    lines = []
    wins: dict[str, list[str]] = {a: [], b: []}
    if fa["projects"] != fb["projects"]:
        wins[a if fa["projects"] > fb["projects"] else b].append(
            f"more projects for sale ({max(fa['projects'], fb['projects'])} against "
            f"{min(fa['projects'], fb['projects'])})")
    if fa["min_price"] and fb["min_price"] and fa["min_price"] != fb["min_price"]:
        wins[a if fa["min_price"] < fb["min_price"] else b].append("the lower starting price")
    if fa["rent_median"] and fb["rent_median"] and fa["rent_median"] != fb["rent_median"]:
        wins[a if fa["rent_median"] < fb["rent_median"] else b].append("the lower typical rent")
    if fa["listings"] != fb["listings"]:
        wins[a if fa["listings"] > fb["listings"] else b].append("more registered rental contracts")
    parts = [f"**{name}** has {' and '.join(items)}" for name, items in wins.items() if items]
    if parts:
        lines.append(". ".join(parts) + ".")
    thin = [n for n, f in ((a, fa), (b, fb)) if f["projects"] < 3 and f["listings"] < 5]
    if thin:
        lines.append(f"The available figures for {' and '.join(thin)} cover few projects and rental contracts.")
    lines.append("The better choice depends on your budget, whether you want to buy off-plan or rent, "
                 "and your investment strategy. These are historical market figures.")
    return lines


def build_area_comparison(a: str, b: str) -> str:
    fa, fb = _facts(a), _facts(b)
    rows = list(zip(_cells(fa), _cells(fb)))

    findings = _conclusion(a, b, fa, fb)
    lead = findings.pop(0) if findings and findings[0].startswith("**") else f"Here is how **{a}** and **{b}** compare on the available figures."
    out = [lead, "", f"| Factor | {a} | {b} |", "| --- | --- | --- |"]
    for (label, left), (_, right) in rows:
        cells = ["Unavailable" if value == "n/a" else f"**{value}**" if label in {"Starting prices", "Yearly rent"} else value
                 for value in (left, right)]
        out.append(f"| {label} | {cells[0]} | {cells[1]} |")
    out.extend(["", *(f"- {finding}" for finding in findings)])
    return "\n".join(out)
