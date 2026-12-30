"""Scope and evidence for contextual area comparisons. No model or live-listing inference.

Keep the comparison subjects and common filters separate from a one-area browse.
Only the current, verified numerical result may be used for an implicit chart.
"""
from __future__ import annotations

from copy import deepcopy
from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal
import math
import re

SALES_ACTIONS = {"sales_count", "sales_stat"}
SALES_METRICS = {None, "", "sale_statistics", "sales_statistics", "sale_count", "sales_count",
                 "sale_volume", "transaction_count", "recorded_sale_price", "sale_price",
                 "median_sale_price", "median_price", "average_sale_price", "sales", "recent_sales", "market_activity"}
NET_METRICS = {"net_income", "net_rental_income", "net_operating_income", "net_yield", "annual_net_income", "annual_net_rental_income"}
AREA_SALE_COMPARISON_METRICS = {
    "sale_statistics", "sales_statistics", "sale_count", "sales_count", "sale_volume", "transaction_count",
    "recorded_sale_price", "sale_price", "median_sale_price", "median_price",
}
AREA_RENT_COMPARISON_METRICS = {
    "registered_rent", "median_rent", "median_annual_rent", "annual_median_rent",
    "rental_contract_count", "rent_count", "latest_lease_date",
}
AREA_INVESTMENT_METRICS = {"investment_performance", "investment_comparison", "investment", "gross_yield", "gross_rental_yield"}
SALE_COMPARISON_FIELDS = AREA_SALE_COMPARISON_METRICS - {None, ""} | {
    "mean_sale_price", "latest_sale_date", "sale_statistics", "sales_statistics",
}
RENT_COMPARISON_FIELDS = AREA_RENT_COMPARISON_METRICS | {"annual_rent", "registered_annual_rent", "lease_count"}


def comparison_bedrooms(question):
    """Handle coordinated counts that share one bedroom suffix, including 'one- and two-bedroom'."""
    from app.answers.intent_route import _BED_NAMED_VALUES, parse_bedrooms

    counts = parse_bedrooms(question)
    number = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
    coordinated = re.compile(
        rf"\b({number}(?:\s*-?\s*(?:,\s*(?:and\s+)?|\band\s+|&\s*){number})+)"
        r"\s*-?\s*(?:bed(?:room)?s?|br|bhk)\b", re.I,
    )
    for match in coordinated.finditer(question or ""):
        leading = [_BED_NAMED_VALUES.get(value, int(value) if value.isdecimal() else -1)
                   for value in re.findall(number, match[1].casefold())]
        counts = list(dict.fromkeys([*(value for value in leading if 0 <= value <= 20), *counts]))
    return counts


def coalesce_area_comparison(decision):
    """Keep one plan when a single subaction repeats the primary community comparison."""
    if decision.get("requested_action") != "area_comparison":
        return decision
    secondary = decision.get("secondary_actions") or []
    actions = decision.get("actions") or []
    if any(action != "area_comparison" for action in secondary) or len(actions) != 1:
        return decision
    comparison = actions[0]
    if not isinstance(comparison, dict) or comparison.get("requested_action") != "area_comparison" or comparison.get("depends_on") is not None:
        return decision

    def fields(plan, field, keys):
        return {tuple(item.get(key) for key in keys) for item in plan.get(field) or []}

    if any(comparison.get(field) != decision.get(field) for field in (
        "information_source", "subject", "place", "requested_metric", "metric", "beds", "home_type", "budget_aed",
        "ready", "stat", "project", "developer", "task_relation",
    )):
        return decision
    if (fields(comparison, "entities", ("kind", "name", "role")) != fields(decision, "entities", ("kind", "name", "role"))
            or fields(comparison, "constraints", ("field", "operation", "value")) != fields(decision, "constraints", ("field", "operation", "value"))
            or set(comparison.get("requested_metrics") or []) != set(decision.get("requested_metrics") or [])
            or set(comparison.get("evidence_sources") or []) != set(decision.get("evidence_sources") or [])):
        return decision
    dates = {item["field"] for item in decision.get("constraints") or [] if item.get("operation") == "set"}
    if not {"from_date", "to_date"} <= dates and any(comparison.get(field) != decision.get(field) for field in ("year", "month", "months")):
        return decision
    if any(comparison.get(field) or decision.get(field) for field in ("qualifiers", "operands", "areas_add", "areas_remove")):
        return decision
    deliverables = list(decision.get("deliverables") or [])
    deliverables.extend(item for item in comparison.get("deliverables") or [] if item not in deliverables)
    return {**decision, "actions": [], "secondary_actions": [], "deliverables": deliverables}


def area_market_measures(decision, prior):
    """Opt in typed community requests for lease evidence or investment benchmarks."""
    if (decision.get("requested_action") != "area_comparison"
            or decision.get("information_source") != "market"
            or decision.get("subject") not in {None, "area", "unspecified"}
            or decision.get("project") or decision.get("developer")
            or decision.get("actions") or decision.get("secondary_actions")):
        return set()
    metrics = {decision.get("requested_metric"), *(decision.get("requested_metrics") or [])} - {None, ""}
    sources = set(decision.get("evidence_sources") or ())
    rent = bool(metrics & RENT_COMPARISON_FIELDS)
    investment = bool(metrics & AREA_INVESTMENT_METRICS)
    if metrics and metrics <= AREA_SALE_COMPARISON_METRICS and "leases" not in sources:
        return set()
    if decision.get("metric") == "unit_comparison" or metrics & NET_METRICS:
        return set()
    if decision.get("task_relation") == "continue" and prior and prior.get("market_measures") and not metrics:
        return set(prior["market_measures"])
    if not (rent or investment or "leases" in sources):
        return set()
    if not metrics <= RENT_COMPARISON_FIELDS | SALE_COMPARISON_FIELDS | AREA_INVESTMENT_METRICS | {
        "sales_and_rent", "sales_and_rental_data", "market_comparison", "market_performance",
        "median_sale_price_and_median_annual_rent", "median_sale_price_and_registered_annual_rent",
    }:
        return set()
    measures = {"leases"}
    if investment or "sales" in sources or metrics & (AREA_SALE_COMPARISON_METRICS | {"mean_sale_price"}):
        measures.add("sales")
    if investment:
        measures.add("yield")
    if metrics & {"mean_sale_price", "average_sale_price"} or decision.get("stat") in {"mean", "average"}:
        measures.add("mean")
    if "latest_lease_date" in metrics:
        measures.add("latest_lease")
    return measures


def coalesce_market_comparison(decision, actions):
    """Keep sale and lease aggregates together when all grounded clauses share the same scope."""
    if not decision or not actions or decision.get("requested_action") not in {"area_comparison", "project_comparison"}:
        return None
    fields = ("place", "project", "developer", "beds", "home_type", "budget_aed", "ready",
              "months", "month", "year", "result_positions", "result_page")
    valid_actions = {decision["requested_action"], "sales_stat", "sales_count", "registered_rents", "rent_stat"}
    if not set(decision.get("secondary_actions") or ()) <= valid_actions:
        return None
    metrics = set(decision.get("requested_metrics") or ())
    sources = set(decision.get("evidence_sources") or ())
    for item in actions:
        if (item.get("requested_action") not in valid_actions or item.get("depends_on") is not None
                or any(item.get(field) is not None and item[field] != decision.get(field)
                       for field in fields if field != "result_positions")
                or item.get("result_positions") and item["result_positions"] != decision.get("result_positions")
                or any(value not in (decision.get(field) or ()) for field in ("entities", "constraints", "qualifiers")
                       for value in item.get(field) or ())
                or item.get("requested_metric") and item["requested_metric"] not in
                SALE_COMPARISON_FIELDS | RENT_COMPARISON_FIELDS | {decision.get("requested_metric")}):
            return None
        metrics.update(item.get("requested_metrics") or ())
        sources.update(item.get("evidence_sources") or ())
    if not ("sales" in sources and "leases" in sources):
        return None
    return {**decision, "actions": [], "secondary_actions": [],
            "requested_metrics": sorted(metrics), "evidence_sources": sorted(sources)}


def comparison_bounds(scope, today):
    """Convert a shared comparison period to half-open SQL date bounds."""
    dates = scope.get("sales_scope") or {}
    if dates.get("date_from") and dates.get("date_to"):
        return dates["date_from"], dates["date_to"]
    if scope.get("year"):
        year, month = scope["year"], scope.get("month")
        start = date(year, month or 1, 1)
        month = month or 12
        end = date(year, month, monthrange(year, month)[1]) + timedelta(days=1)
    else:
        year, month = divmod(today.year * 12 + today.month - 1 - (scope.get("months") or 12), 12)
        start = date(year, month + 1, min(today.day, monthrange(year, month + 1)[1]))
        end = today + timedelta(days=1)
    return start.isoformat(), end.isoformat()


def area_median_yields(sales, leases):
    """Use one indicative method for every community when matched yields are incomplete."""
    if not sales or sales.keys() != leases.keys():
        return {}
    result = {}
    for name, sale in sales.items():
        price_psf = _number(sale.get("median_price_psf"))
        rent_psf = _number(leases[name].get("median_rent_psf"))
        if not price_psf or price_psf <= 0 or not rent_psf or rent_psf <= 0:
            return {}
        result[name] = {"yield": float(100 * Decimal(str(rent_psf)) / Decimal(str(price_psf)))}
    return result


def area_comparison_evidence(context):
    """Label SQL boundaries separately from the period shown to the customer."""
    evidence = {key: value for key, value in context.items() if key not in {"date_from", "date_to"}}
    if context.get("date_from") and context.get("date_to"):
        end = date.fromisoformat(context["date_to"])
        evidence["comparison_period"] = {
            "first_day_included": context["date_from"],
            "last_day_included": (end - timedelta(days=1)).isoformat(),
            "sql_end_exclusive": end.isoformat(),
        }
    return evidence


def render_area_market_comparison(context, *, explanation=False):
    scope = context["scope"]
    measures = set(context["market_measures"])
    sales = {row["area"]: row for row in context["sales_rows"]}
    leases = {row["area"]: row for row in context["rental_rows"]}
    yields = context["yield_rows"]
    median_ratio = (context.get("yield_method") or {}).get("reported_statistic") == "ratio of area medians"
    yield_precision = 2 if median_ratio else 1
    method = ("Indicative gross yield divides each area's median rent per sq ft by its median ready-home price per sq ft. "
              "Part-share sales are left out."
              if median_ratio else
              "The yield estimate matches ready sales and leases by project and bedroom count, then compares the middle of those ratios, each one rent per sq ft over price per sq ft.")
    names = [area["name"] for area in context["areas"]]
    def currency(value):
        return _sale_amount(value) if value is not None else "Unavailable"

    def count(row, field):
        return f"{row[field]:,}" if row.get(field) is not None else "Unavailable"

    columns = ["Community"]
    if "sales" in measures:
        columns += ["Recorded sales", "Median sale price"]
    if "mean" in measures:
        columns += ["Average sale price"]
    columns += ["Registered leases", "Median annual registered rent"]
    if "latest_lease" in measures:
        columns += ["Latest lease start"]
    if "yield" in measures:
        columns += ["Indicative gross yield"]
    contents = []
    for name in names:
        sale, lease = sales.get(name, {}), leases.get(name, {})
        cells = [name.replace("|", "\\|")]
        if "sales" in measures:
            cells += [count(sale, "sales_count"), currency(sale.get("median_sale_price"))]
        if "mean" in measures:
            cells += [currency(sale.get("mean_sale_price"))]
        cells += [count(lease, "lease_count"), currency(lease.get("median_annual_rent"))]
        if "latest_lease" in measures:
            cells += [str(lease.get("latest_lease") or "Unavailable")]
        if "yield" in measures:
            cells += [f"{yields[name]['yield']:.{yield_precision}f}%" if (yields.get(name) or {}).get("yield") is not None else "Unavailable"]
        contents.append(cells)
    complete_sale = len(sales) == len(names) and all(row.get("median_sale_price") is not None for row in sales.values())
    findings = [_sale_price_takeaway(list(sales.values()))] if complete_sale else []
    if len(leases) == len(names) and all(row.get("median_annual_rent") is not None for row in leases.values()):
        highest = max(row["median_annual_rent"] for row in leases.values())
        lowest = min(row["median_annual_rent"] for row in leases.values())
        leaders = " and ".join(name for name in names if leases[name]["median_annual_rent"] == highest)
        if highest > lowest:
            findings.append(f"**{leaders}** had the highest typical yearly rent (**{currency(highest)}**).")
        else:
            findings.append(f"The typical yearly rent was the same across these communities (**{currency(highest)}**).")
    if "yield" in measures and all((yields.get(name) or {}).get("yield") is not None for name in names):
        best = max(yields[name]["yield"] for name in names)
        shown_best = f"{best:.{yield_precision}f}"
        leaders = " and ".join(name for name in names if f"{yields[name]['yield']:.{yield_precision}f}" == shown_best)
        findings.insert(0, f"**{leaders}** led on indicative gross yield (**{shown_best}%**), before vacancy and costs.")
    if context.get("market_metric") in {"rental_contract_count", "rent_count"} and all(
        (leases.get(name) or {}).get("lease_count") is not None for name in names
    ):
        best = max(leases[name]["lease_count"] for name in names)
        leaders = " and ".join(name for name in names if leases[name]["lease_count"] == best)
        findings.insert(0, f"**{leaders}** recorded the most matching leases (**{best:,}**).")
    lead = findings[0] if findings else "Here’s what the recorded figures show for these communities."
    if explanation:
        if "yield" in measures:
            details = []
            if complete_sale:
                low = min(row["median_sale_price"] for row in sales.values())
                cheapest = " and ".join(name for name in names if sales[name]["median_sale_price"] == low)
                details.append(f"- **Lower entry price:** {cheapest} had the lowest median recorded sale price (**{currency(low)}**).")
            details.extend(f"- {item}" for item in findings if item != lead and not (
                complete_sale and "typical recorded sale price" in item
            ))
            details.append("- **Costs that could change the ranking:** Allow for purchase fees up front, then service charges, maintenance and management fees each year. Vacancy also reduces the rent you collect.")
            if any(row.get("yield") is not None for row in yields.values()):
                details.append(f"- **How to read the yield:** {method} The ranking is before costs and vacancy.")
            else:
                details.append("- **Yield:** The matched records did not establish a gross-yield ranking.")
            return "\n".join([lead, "", *details, "", f"Same filters: {scope_label(scope, rental=True)}."])
        return "\n".join([lead, "", *(f"- {item}" for item in findings[1:]), "",
                          "Use the sale figures to compare purchase budgets and the registered rents to compare income before costs. "
                          "Check actual unit prices, vacancy and running costs before deciding.", "",
                          f"Same filters: {scope_label(scope, rental=True)}."])
    table = ["| " + " | ".join(row) + " |" for row in [columns, ["---"] * len(columns), *contents]]
    limitations = ["The median is the middle recorded amount. Today’s asking prices and rents can differ."]
    if any(row.get("lease_count") == 0 for row in leases.values()):
        limitations.append("No matching leases means there is no registered rent to report for that group.")
    if any("Unavailable" in row for row in contents):
        limitations.append("Unavailable figures leave part of the comparison open. The figures shown still apply to the stated filters.")
    if context.get("townhouse_basis"):
        limitations.append("The townhouse figures include explicitly typed records and Villa-labelled records linked to developments designated as townhouses. Other Villa records were excluded, so this is only the identifiable part of the townhouse market.")
    if "yield" in measures:
        if any(row.get("yield") is not None for row in yields.values()):
            limitations.append(f"{method} It excludes vacancy, purchase fees and running costs.")
        else:
            limitations.append("The yield calculation found no qualifying groups with both ready sales and leases for the same project and bedroom count. "
                               "The separate sale and lease totals still apply.")
        limitations.append("Before buying, compare the asking price, service charges and likely vacancy for the specific homes. "
                           "These figures do not predict future price growth or net returns.")
    sales_scope = scope.get("sales_scope") or {}
    if "leases" in measures and (sales_scope.get("status") or sales_scope.get("repeat_sales") or scope.get("max_price")):
        limitations.append("Sale status, repeat-sale and purchase-price filters apply to sales. Leases keep the same area, unit type and dates.")
    sources = "Dubai Land Department sale records and registered Ejari leases" if "sales" in measures else "registered Ejari leases"
    return "\n".join([lead, "", f"Same filters: {scope_label(scope, rental=True)}.", "", *table, "",
                      *(f"- {item}" for item in [*findings[1:], *limitations]), "", f"Source: {sources}."])
REFERENCE = re.compile(r"\b(?:those|these|that|same|previous|earlier|them|both|it|there)\b", re.I)
COMPARE = re.compile(r"\b(?:compar\w*|versus|vs\.?|difference between)\b", re.I)


def active_analysis(state):
    value = state.get("analysis_context")
    return value if state.get("action") == "area_comparison" and isinstance(value, dict) else None


def _is_area_sales_comparison(decision):
    metrics = {decision.get("requested_metric"), *(decision.get("requested_metrics") or [])} - {None, ""}
    return (decision.get("requested_action") == "area_comparison"
            and decision.get("information_source") == "market"
            and decision.get("subject") not in {"named_project", "shown_projects"}
            and not (decision.get("project") or decision.get("developer") or decision.get("metric"))
            and not (decision.get("actions") or decision.get("secondary_actions"))
            and bool(metrics) and metrics <= AREA_SALE_COMPARISON_METRICS
            and decision.get("stat") not in {"average", "mean"}
            and set(decision.get("evidence_sources") or ()) <= {"sales", "catalog"})


def is_explicit_area_sales_comparison(decision):
    """Admit typed sale aggregates without requiring an earlier sales turn."""
    return decision.get("task_relation") == "new" and _is_area_sales_comparison(decision)


def is_saved_sales_filter_edit(decision, prior):
    """Apply a typed filter edit to the previous verified group of communities."""
    if not (prior and prior.get("latest_kind") == "sales" and prior.get("status") == "verified"
            and decision.get("task_relation") == "continue" and _is_area_sales_comparison(decision)):
        return False
    edits = [item for item in decision.get("constraints") or () if item["operation"] != "keep"]
    if (decision.get("areas_add") or decision.get("areas_remove") or any(item["field"] == "area" for item in edits)
            or decision.get("result_positions") or decision.get("result_page")
            or any(item.get("role") in {"replace", "exclude"} for item in decision.get("entities") or ())):
        return False
    return bool(decision.get("sales_group_by") or edits
                or (decision.get("beds") is not None and decision["beds"] != prior["scope"].get("bedrooms")))


def wants_scoped_comparison(question, state, decision):
    """Protect a comparison of an aggregate from a legacy single-area list route.

    Do not absorb unrelated comparisons, project comparisons or compound actions.
    A general comparison cue is only a fallback with an existing verified aggregate.
    """
    decision = decision or {}
    if state.get("action") not in SALES_ACTIONS or not state.get("place") or state.get("catalog_place_level") not in {"master", "area"}:
        return False
    if decision.get("actions") or decision.get("secondary_actions") or decision.get("information_source") in {"conversation", "both", "none"}:
        return False
    if decision.get("subject") in {"named_project", "shown_projects"} or decision.get("project") or decision.get("developer"):
        return False
    action = decision.get("requested_action")
    metric = decision.get("requested_metric")
    if metric not in SALES_METRICS or decision.get("metric") not in {None, ""}:
        return False
    if action == "area_comparison":
        return decision.get("task_relation") == "continue" or bool(REFERENCE.search(question))
    return action in {None, "sales_list", "sales_count", "sales_stat", "area_market"} and bool(COMPARE.search(question) and REFERENCE.search(question))


def scope_from_state(state):
    """The same filters consumed by the scoped sales list/count/statistic executor."""
    scope = {"bedrooms": state.get("beds"), "property_type": state.get("sale_property_type"),
             "max_price": state.get("budget_aed"), "exclusive_max_price": bool(state.get("strict_budget")),
             "year": state.get("year"), "month": state.get("month"),
             "months": (state.get("sales_window") or {}).get("months"),
             "sales_scope": deepcopy(state.get("sales_scope") or {})}
    if scope["sales_scope"].get("apartments") and not scope["property_type"]:
        scope["property_type"] = "apartment"
    if scope["year"] is not None or any(scope["sales_scope"].get(k) for k in ("date_from", "date_to")):
        scope["months"] = None
    return scope


def edited_scope(scope, decision):
    """Apply typed current-turn edits; reject unimplemented filters rather than drop them.

    `keep` retains prior values. A bare budget in a sale-filter comparison is a cap
    only when a cap operator is specified (or the inherited cap is unchanged).
    """
    result = deepcopy(scope)
    decision = decision or {}
    constraints = decision.get("constraints") or []
    permitted = {"area", "bedrooms", "property_type", "budget_aed", "months", "month", "year", "ready", "from_date", "to_date", "sale_segment"}
    if any(e.get("role") in {"exclude", "replace"} for e in decision.get("entities") or [] if isinstance(e, dict)):
        raise ValueError("Please confirm the communities after the requested exclusions or replacements.")
    for item in constraints:
        field, operation = item.get("field"), item.get("operation")
        if operation == "keep":
            continue
        if field not in permitted or operation not in {"set", "clear", "lt", "lte", "add"} or (operation == "add" and field != "area"):
            raise ValueError("I can compare matching sale records, but cannot apply that additional filter safely yet.")
        if operation in {"lt", "lte"} and field != "budget_aed":
            raise ValueError("Please confirm the exact comparison filters.")
    edits = {item["field"]: item for item in constraints if item.get("operation") != "keep"}
    for slot, key, field in (("beds", "bedrooms", "bedrooms"), ("home_type", "property_type", "property_type"),
                              ("months", "months", "months"), ("year", "year", "year"), ("month", "month", "month")):
        edit = edits.get(field, {})
        value = None if edit.get("operation") == "clear" else edit.get("value", decision.get(slot))
        if edit.get("operation") == "clear" or value is not None:
            if field != "property_type" and value is not None:
                value = int(value)
            if field == "property_type" and value is not None:
                from app.answers.buyer_context import property_type_value

                raw = str(value).strip().lower()
                value = "apartment" if raw == "studio" else property_type_value(raw)
                if value is None and raw != "any":
                    raise ValueError("I cannot verify that property type in the common sales cohort.")
            result[key] = value
    if edits.get("months") or decision.get("months") is not None:
        result["year"] = result["month"] = None
        for key in ("date_from", "date_to"):
            result["sales_scope"].pop(key, None)
    elif edits.get("year") or decision.get("year") is not None or edits.get("month") or decision.get("month") is not None:
        result["months"] = None
        for key in ("date_from", "date_to"):
            result["sales_scope"].pop(key, None)
    if edits.get("from_date") or edits.get("to_date"):
        for field, key in (("from_date", "date_from"), ("to_date", "date_to")):
            if field in edits:
                item = edits[field]
                if item.get("operation") == "clear":
                    result["sales_scope"].pop(key, None)
                else:
                    d = date.fromisoformat(item["value"])
                    result["sales_scope"][key] = (d + timedelta(days=1) if field == "to_date" else d).isoformat()
        result["year"] = result["month"] = result["months"] = None
    budget = edits.get("budget_aed", {})
    if budget.get("operation") == "clear":
        result["max_price"], result["exclusive_max_price"] = None, False
    elif budget.get("operation") in {"lt", "lte"}:
        result["max_price"], result["exclusive_max_price"] = int(budget["value"]), budget["operation"] == "lt"
    elif budget or (decision.get("budget_aed") is not None and decision["budget_aed"] != result["max_price"]):
        raise ValueError("Should that price be an upper limit or a target price? I will not silently change the comparison cohort.")
    segment = edits.get("sale_segment", {})
    if segment:
        if segment.get("operation") == "clear" or segment.get("value") == "all_sales":
            result["sales_scope"].pop("repeat_sales", None)
        elif segment.get("operation") == "set" and segment.get("value") == "repeat_sales":
            result["sales_scope"]["repeat_sales"] = True
        else:
            raise ValueError("I cannot verify that transaction segment in the comparison.")
    ready = edits.get("ready", {})
    if ready or decision.get("ready") is not None:
        value = ready.get("value", decision.get("ready"))
        if ready.get("operation") == "clear" or str(value).lower() == "false":
            result["sales_scope"].pop("status", None)
        elif str(value).lower() == "true":
            result["sales_scope"]["status"] = "Existing"
        else:
            raise ValueError("Please confirm whether only completed properties are required.")
    if result["bedrooms"] is not None and not 0 <= result["bedrooms"] <= 20:
        raise ValueError("Please confirm the bedroom count.")
    if result["months"] is not None and not 1 <= result["months"] <= 1200:
        raise ValueError("Please confirm the period.")
    if result["month"] is not None and (not result["year"] or not 1 <= result["month"] <= 12):
        raise ValueError("Please confirm the calendar month and year.")
    if result["max_price"] is not None and result["max_price"] <= 0:
        raise ValueError("Please confirm the price cap.")
    start, end = result["sales_scope"].get("date_from"), result["sales_scope"].get("date_to")
    if bool(start) != bool(end) or (start and date.fromisoformat(str(start)) >= date.fromisoformat(str(end))):
        raise ValueError("Please confirm both dates for the common comparison period.")
    if result["sales_scope"].get("metric") == "psf":
        raise ValueError("The previous cohort used price per square foot. Please confirm whether to compare that measure or total sale prices.")
    return result


def scope_label(scope, *, rental=False):
    beds, typ = scope.get("bedrooms"), scope.get("property_type")
    parts = ["studio" if beds == 0 else f"{beds}-bedroom" if beds is not None else "all bedroom counts", typ or "property types not restricted"]
    dates = scope.get("sales_scope") or {}
    if dates.get("date_from") and dates.get("date_to"):
        parts.append(f"{dates['date_from']} to {date.fromisoformat(str(dates['date_to'])) - timedelta(days=1)}")
    elif scope.get("year"):
        parts.append(f"{date(scope['year'], scope['month'], 1):%B %Y}" if scope.get("month") else str(scope["year"]))
    elif scope.get("months"):
        parts.append(f"last {scope['months']} months")
    else:
        parts.append("no date restriction")
    if dates.get("status") and not rental:
        parts.append("completed properties" if dates["status"] == "Existing" else dates["status"])
    if dates.get("repeat_sales") is True and not rental:
        parts.append("recorded repeat sales only")
    if scope.get("max_price"):
        parts.append(f"{'below' if scope.get('exclusive_max_price') else 'up to'} AED {scope['max_price']:,}")
    return ", ".join(parts)


def _number(value):
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _sale_amount(amount):
    return f"AED {Decimal(str(amount)).normalize():,f}"


def sales_comparison_rows(areas, scope, reader, *, period=None):
    """One aggregate query per area, same filters for count AND median; no page limit."""
    rows = []
    kwargs = {key: value for key, value in scope.items() if value is not None and (key != "sales_scope" or value)}
    if period:
        kwargs["sales_group_by"] = period
    for label, level in areas:
        result = reader(place=label, catalog_place_level=level, statistic="median", **kwargs)
        if not isinstance(result, dict) or type(result.get("count")) is not int or result["count"] < 0:
            raise ValueError("No verified aggregate result")
        rows.append({"area": label, "level": level, "sales_count": result["count"],
                     "median_sale_price": _number(result.get("value")),
                     "latest_sale": str(result["last_sale"]) if result.get("last_sale") else None})
        if period:
            buckets = {str(item["period"]): {"count": int(item["n"]), "median_price": _number(item["value"])}
                       for item in result["periods"] if item["period"] is not None}
            if sum(item["count"] for item in buckets.values()) != result["count"]:
                raise ValueError("Incomplete comparison period coverage")
            rows[-1]["periods"] = buckets
    return rows


def render_sales_comparison(rows, scope, *, include_source=True):
    findings = []
    lines = [f"Same filters: {scope_label(scope)}.", "",
             "| Community | Recorded sales | Median sale price |", "|---|---:|---:|"]
    for row in rows:
        price = row["median_sale_price"]
        lines.append(f"| {row['area']} | {row['sales_count']:,} | {f'**{_sale_amount(price)}**' if price is not None else 'Unavailable'} |")
    if len(rows) == 2:
        a, b = rows
        if a["sales_count"] != b["sales_count"]:
            leader = max(rows, key=lambda row: row["sales_count"])
            findings.append(f"**{leader['area']}** had more recorded sales under these filters.")
        if all(row["median_sale_price"] is not None for row in rows):
            leader = max(rows, key=lambda row: row["median_sale_price"])
            gap = abs(Decimal(str(a["median_sale_price"])) - Decimal(str(b["median_sale_price"])))
            if gap:
                findings.append(f"**{leader['area']}** had the higher median recorded price by **{_sale_amount(gap)}**.")
            else:
                findings.append("The two communities had the same median recorded sale price.")
    elif len(rows) > 2:
        findings.append(_sale_price_takeaway(rows))
    if any(row["median_sale_price"] is None for row in rows):
        lines += ["", "A price comparison is incomplete where a median sale price is unavailable."]
    if len({row["sales_count"] for row in rows}) > 1:
        lines += ["", "The sales count shows how many transactions were recorded. It does not tell you how quickly a home will sell."]
    if (scope.get("sales_scope") or {}).get("repeat_sales") is True:
        lines += ["", "Repeat sales require a recorded earlier sale and at least two sales in the record history; this is not a complete measure of owner resales or live listings."]
    lines += ["", "Counts include all recorded sales that matched the filters. The median is the middle sale price and can help you set a budget for similar homes. Check the current asking price for the specific apartment."]
    if include_source:
        lines += ["", "Source: Dubai Land Department sale records."]
    return "\n".join([" ".join(findings) or "Here are the recorded sales under the same filters.", "", *lines])


def make_analysis(areas, scope, rows, *, kind="sales", status="verified", rental_rows=None):
    return {"areas": [{"name": a, "level": l} for a, l in areas], "scope": deepcopy(scope),
            "sales_rows": deepcopy(rows), "latest_kind": kind, "status": status,
            "rental_rows": deepcopy(rental_rows or []),
            "sources": {"sales": "Dubai Land Department sale records"} | (
                {"leases": "Registered Ejari leases"} if rental_rows is not None else {}
            )}


def _sale_price_takeaway(rows):
    priced = [row for row in rows if row["median_sale_price"] is not None]
    lead = "The records don’t give a typical sale price for every community, so the full price comparison is incomplete."
    if len(priced) == len(rows):
        low = min(row["median_sale_price"] for row in priced)
        high = max(row["median_sale_price"] for row in priced)
        if low == high:
            lead = f"The typical recorded sale price was the same in all these communities: **{_sale_amount(low)}**."
        else:
            cheapest = " and ".join(row["area"] for row in priced if row["median_sale_price"] == low)
            highest = " and ".join(row["area"] for row in priced if row["median_sale_price"] == high)
            lead = (f"**{cheapest}** had the lowest typical recorded sale price (**{_sale_amount(low)}**). "
                    f"**{highest}** had the highest (**{_sale_amount(high)}**).")
    return lead


def explain_sales_comparison(context):
    """Explain the saved, same-filter results without retrieving or quoting a prior answer."""
    rows = context["sales_rows"]
    details = []
    for row in rows:
        price = row["median_sale_price"]
        value = f"**{_sale_amount(price)}**" if price is not None else "typical price unavailable"
        details.append(f"- **{row['area']}:** {value}, {row['sales_count']:,} recorded sales.")
    prices = [Decimal(str(row["median_sale_price"])) for row in rows if row["median_sale_price"] is not None]
    plain = []
    if len(prices) == len(rows) and max(prices) > min(prices):
        details.append(f"- The gap between the lowest and highest typical prices was **{_sale_amount(max(prices) - min(prices))}**.")
        gap = float((max(prices) - min(prices)) / min(prices) * 100)
        plain.append(f"Prices are within **{gap:.1f}%** of each other, so these communities cost about the same for this home type; "
                     "the specific building, size and condition will make more difference than the community you pick."
                     if gap < 5 else
                     f"The most expensive community is **{gap:.0f}%** above the cheapest, a real difference for the same home type.")
    counts = [row["sales_count"] for row in rows if row["sales_count"]]
    if len(counts) == len(rows) and max(counts) >= 2 * min(counts):
        plain.append(f"Activity differs more than price: the busiest community recorded about **{max(counts) / min(counts):.1f}×** "
                     "as many sales as the quietest, so it gives you more comparable deals to check a seller's price against.")
    if len({row["sales_count"] for row in rows}) > 1:
        most = max(row["sales_count"] for row in rows)
        leaders = " and ".join(row["area"] for row in rows if row["sales_count"] == most)
        details.append(f"- **{leaders}** recorded the most sales. That gives you more past deals to compare when checking a seller’s asking price.")
    simple = ["", "**In simple terms:** " + " ".join(plain)] if plain else []
    return "\n".join([_sale_price_takeaway(rows), *simple, "", *details, "", f"Same filters: {scope_label(context['scope'])}.",
                      "The typical price is the middle recorded sale price. Use it as a budget guide and check what sellers are asking today."])


def analysis_chart(context, metric=None):
    """Never silently substitute a sale sample for net income or mix units."""
    kind = context.get("latest_kind")
    if metric in NET_METRICS or metric in {"gross_yield", "roi", "yield"}:
        return None
    if metric in {"sale_count", "sales_count", "sale_volume", "transaction_count"}:
        key, title, unit, rows = "sales_count", "Recorded sales count", "count", context.get("sales_rows") or []
    elif metric in {"recorded_sale_price", "sale_price", "median_sale_price", "median_price"} or (not metric and kind == "sales"):
        key, title, unit, rows = "median_sale_price", "Median recorded sale price", "aed", context.get("sales_rows") or []
    elif metric in {"registered_rent", "gross_rent", "median_annual_rent", "rental_income", "annual_rent"} or (not metric and kind == "net_income"):
        key, title, unit, rows = "median_annual_rent", "Median registered annual rent (gross)", "aed", context.get("rental_rows") or []
    else:
        return None
    if len(rows) != 2 or any(_number(row.get(key)) is None for row in rows):
        return None
    return {"title": title, "unit": unit, "bars": [{"label": row["area"], "value": _number(row[key]), "note": None} for row in rows],
            "caption": ("Gross rent before vacancy and owner costs; not net income. " if key == "median_annual_rent" else "Full matching sale cohort; not a transaction sample. ") + scope_label(context["scope"], rental=key == "median_annual_rent")}
