"""Scope and evidence for contextual area comparisons. No model or live-listing inference.

Keep the comparison subjects and common filters separate from a one-area browse.
Only the current, verified numerical result may be used for an implicit chart.
"""
from __future__ import annotations

from copy import deepcopy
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
    return bool(edits or (decision.get("beds") is not None and decision["beds"] != prior["scope"].get("bedrooms")))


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
                value = {"flat": "apartment", "studio": "apartment", "any": None}.get(str(value).lower(), str(value).lower())
                if value not in {None, "apartment", "villa", "townhouse"}:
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


def sales_comparison_rows(areas, scope, reader):
    """One aggregate query per area, same filters for count AND median; no page limit."""
    rows = []
    kwargs = {key: value for key, value in scope.items() if value is not None and (key != "sales_scope" or value)}
    for label, level in areas:
        result = reader(place=label, catalog_place_level=level, statistic="median", **kwargs)
        if not isinstance(result, dict) or type(result.get("count")) is not int or result["count"] < 0:
            raise ValueError("No verified aggregate result")
        rows.append({"area": label, "level": level, "sales_count": result["count"],
                     "median_sale_price": _number(result.get("value")),
                     "latest_sale": str(result["last_sale"]) if result.get("last_sale") else None})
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
            "rental_rows": deepcopy(rental_rows or [])}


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
    return "\n".join([_sale_price_takeaway(rows), "", *details, "", f"Same filters: {scope_label(context['scope'])}.",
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
