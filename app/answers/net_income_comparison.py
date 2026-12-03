"""Compare rental income for the requested unit type using matching recorded evidence."""

import logging
import re

from app.answers.area_comparison import parse_area_comparison
from app.answers.intent_route import parse_bedrooms, parse_budget_aed
from app.database.postgres import CLEAN_SALE, fetch
from app.retrieval.evidence_capture import record_evidence
from app.retrieval.place_lock import sales_place_sql


_LOG = logging.getLogger(__name__)
_NET_INCOME = re.compile(
    r"\b(?:noi|net\s+(?:(?:rental|operating)\s+)?(?:income|rent|yield|returns?)|"
    r"(?:income|rent|yield|return)\s+after\s+(?:all\s+)?(?:costs|expenses|fees|charges))\b",
    re.I,
)
_HARD_CAP = re.compile(
    r"\b(?:under|below|up to|at most|less than|maximum|max|(?:all-in|hard) cap|budget cap|budget is|budget of)"
    r"\s+(?:of\s+)?(?:aed\s*)?[\d,.]+",
    re.I,
)
_RUNNING_COSTS = re.compile(r"\b(?:running|operating|owner)\s+(?:costs?|charges?|expenses?)\b|\bservice charges?\b", re.I)
_RENT = re.compile(r"\b(?:rents?|rental income)\b", re.I)
_RANKING_CHANGE = re.compile(r"\b(?:overturn|reverse|change|flip)\b.{0,40}\b(?:ranking|lead|result)\b", re.I)


def _evidence(area: str, beds: int, low: int, high: int) -> dict:
    names = [area]
    if area.casefold() == "jumeirah village circle":
        names.append("Jumeirah Village Circle (JVC)")
    where, params = sales_place_sql(names)
    rows = fetch(
        f"""
        with sales as (
            select location_key_project, count(*) as n, max(instance_date)::date as latest
            from propai_sales
            where {where} and {CLEAN_SALE}
              and development_status = 'Existing' and property_sub_type_en = 'Flat'
              and bedrooms = %s and sale_price between %s and %s
              and instance_date >= current_date - interval '12 months'
            group by location_key_project
        ), rents as (
            select r.location_key_project, count(*) as n, max(contract_start_date)::date as latest,
                   percentile_cont(0.5) within group (order by annual_amount)::numeric as median_rent
            from propai_rents r join sales s using (location_key_project)
            where r.deleted_at is null and coalesce(r.outlier_flag, '') <> '1'
              and r.property_type = 'Apartment' and r.bedrooms = %s and r.annual_amount > 0
              and r.contract_months between 11 and 13 and r.units_in_contract = 1
              and r.contract_start_date between current_date - interval '12 months' and current_date
            group by r.location_key_project
        )
        select coalesce(sum(s.n), 0)::int as sales, max(s.latest) as latest_sale,
               coalesce(sum(r.n), 0)::int as rents, max(r.latest) as latest_rent,
               count(r.n)::int as matched_projects,
               round(percentile_cont(0.5) within group (order by r.median_rent)::numeric)::int as rent,
               count(*) filter (where r.n is not null
                   and coalesce(d.payload->>'service_charges_with_ac', '') ~ '[1-9]')::int as charge_entries
        from sales s
        left join rents r using (location_key_project)
        left join propai_project_details d on d.location_key = s.location_key_project
        """,
        (*params, beds, low, high, beds),
    )
    return rows[0]


def _aed(amount: int) -> str:
    return f"AED {amount:,}"


def _running_cost_conclusion(areas, evidence):
    if any(row["rent"] is None for row in evidence):
        return ("At least one area lacks matching rental evidence in this price band, so the records "
                "cannot establish a rent lead or a break-even amount.")
    difference = evidence[0]["rent"] - evidence[1]["rent"]
    if not difference:
        return ("The sample medians are equal. The unit with the lower combined vacancy loss and "
                "owner costs would earn more net income.")
    leader, other = areas if difference > 0 else areas[::-1]
    return (
        f"**{leader} leads the matched sample on gross rent by {_aed(abs(difference))} a year.** "
        f"At full occupancy, {other} would earn more net income if {leader}’s annual owner costs exceeded "
        f"{other}’s by more than {_aed(abs(difference))}. With different vacancy, use the gap in collected rent instead."
    )


def _comparison_answer(areas: tuple[str, str], beds: int, budget: int, low: int, high: int, evidence: list[dict]) -> str:
    unit = "studio" if beds == 0 else f"{beds}-bedroom apartment"
    lines = [
        f"**For a {unit} at {_aed(budget)}, the matched sales and rentals support a gross-rent comparison. A net-income ranking needs verified building costs.**",
        "",
        f"I matched ready apartment sales from {_aed(low)} to {_aed(high)} with registered rents for the same bedroom count and project, using the past 12 months.",
        "",
        "| Area | Qualifying sales | Matched projects | Registered rents | Median annual rent¹ | Projects with a charge entry² |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for area, row in zip(areas, evidence):
        rent = _aed(row["rent"]) if row["rent"] is not None else "Unavailable"
        lines.append(f"| {area} | {row['sales']} | {row['matched_projects']} | {row['rents']} | {rent} | {row['charge_entries']} |")

    lines += [
        "",
        "¹ Median of project-level rents, with each matched project weighted equally. The contracts and sales were matched at project level.",
        "² The project record has a service-charge field containing a number. The rate, billing period, and the unit’s chargeable area still need verification.",
    ]
    for area, row in zip(areas, evidence):
        if row["latest_sale"]:
            dates = f"latest qualifying sale on {row['latest_sale']}"
            if row["latest_rent"]:
                dates += f" and latest matched rental contract start on {row['latest_rent']}"
            lines.append(f"- **{area}** had its {dates}.")
    lines += ["", _running_cost_conclusion(areas, evidence)]

    thin = [area for area, row in zip(areas, evidence) if 0 < row["matched_projects"] < 3]
    if thin:
        lines += ["", f"The matched sample is small in {' and '.join(thin)}. Treat the rent figures as an indication from these projects."]
    lines += [
        "",
        "Compare each building’s annual service charge (rate × chargeable area), owner-paid cooling where billed separately, management fees, and maintenance. "
        "Subtract vacancy from annual rent before deducting those costs. Use the selected unit’s charges and rent to calculate its net income.",
    ]
    return "\n".join(lines)


def answer_net_income_comparison(question: str, memory=None, *, areas=None) -> str | None:
    """Handle comparisons with a declared budget and a single apartment size."""
    scope = question
    followup = bool(areas is None and _RUNNING_COSTS.search(question) and _RANKING_CHANGE.search(question)
                    and not parse_area_comparison(question))
    if followup:
        scope = getattr(memory, "last_user_question", None) or ""
    if areas is None and not (_NET_INCOME.search(scope) or (_RUNNING_COSTS.search(scope) and _RENT.search(scope))):
        return None
    beds = parse_bedrooms(scope)
    budget = parse_budget_aed(scope)
    if len(beds) != 1 or budget is None:
        return None
    areas = areas or parse_area_comparison(scope)
    if areas is None:
        return None
    areas = tuple(area.title() if area.isupper() and len(area) > 4 else area for area in areas)
    # A target price uses comparable transactions around the target. Respect a hard cap.
    low = max(1, budget - 50_000)
    high = budget if _HARD_CAP.search(scope) else budget + 50_000
    try:
        evidence = [_evidence(area, beds[0], low, high) for area in areas]
    except Exception:
        _LOG.warning("Net income comparison data was unavailable", exc_info=True)
        return "I couldn’t load the matching sales and rent records for this comparison. Please try again."
    record_evidence("net_income_comparison", {
        "bedrooms": beds[0], "price_low": low, "price_high": high, "months": 12,
        "sale_scope": "recorded sales of existing apartments",
        "lease_scope": "registered annual leases joined to sales by project key and bedroom count",
        "rent_statistic": "median of each matched project's median annual rent; each project has equal weight",
        "net_income_verified": False,
        "rows": [{"area": area, **row} for area, row in zip(areas, evidence)],
    })
    if followup:
        return (
            f"For the {_aed(budget)} comparison between **{areas[0]}** and **{areas[1]}**, "
            + _running_cost_conclusion(areas, evidence)
            + "\n\nFor each building, verify the annual service charge on the unit’s chargeable area, "
              "owner-paid cooling, management and maintenance. Subtract any vacancy loss from rent before comparing."
        )
    return _comparison_answer(areas, beds[0], budget, low, high, evidence)
