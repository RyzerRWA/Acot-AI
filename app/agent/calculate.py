"""The agent's calculation tool: every derived number (yield, % change, difference, ranking, scenario) is computed
here, never by the LLM.

Inputs must be numbers the agent got from a data tool in this turn, numbers the user typed, or labelled
assumptions (`assumptions`). Anything else is refused, so a made-up figure cannot enter the answer through a
calculation.

Ranking rules (agreed design):
  * a project or area is ranked only with at least MIN_SALES recorded sales (and MIN_RENTS rent contracts when
    rent or yield is involved) in the period; the others are returned separately as "limited data"
  * the latest record date travels with each ranked item when the input has it
"""

from __future__ import annotations

import math
import re

MIN_SALES = 8
MIN_RENTS = 8

# Defaults for scenarios; always returned as labelled assumptions, and the user's own values replace them.
DEFAULT_ASSUMPTIONS = {
    "dld_fee_pct": 4.0,          # Dubai Land Department transfer fee
    "agent_fee_pct": 2.0,        # agent commission on purchase
    "mortgage_rate_pct": 4.5,    # yearly
    "mortgage_years": 25,
    "service_charge_aed": 0.0,   # yearly; 0 when unknown
    "maintenance_aed": 0.0,      # yearly; 0 when unknown
    "vacancy_months": 0.0,       # months without rent in a year
}


_WORD_MONTHS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


# --- input checking -----------------------------------------------------------------------------------------------

def _num(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def numbers_in(value, found: set | None = None) -> set:
    """Every number inside a tool result (nested dicts and lists, numeric strings too)."""
    found = set() if found is None else found
    if isinstance(value, dict):
        for item in value.values():
            numbers_in(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            numbers_in(item, found)
    elif (n := _num(value)) is not None:
        found.add(round(n, 6))
    elif isinstance(value, str):
        for token in re.findall(r"-?\d[\d,]*(?:\.\d+)?", value):
            if (n := _num(token)) is not None:
                found.add(round(n, 6))
    return found


def _known(value: float, ctx: dict, assumptions: dict) -> bool:
    seen = ctx.get("seen_numbers") or set()
    if round(value, 6) in seen or value in (0, 1, 100):
        return True
    if any(_num(v) is not None and abs(_num(v) - value) < 1e-6 for v in (assumptions or {}).values()):
        return True
    question = str(ctx.get("question") or "")
    question_numbers = numbers_in(question)
    # "1.5M" / "2 million" in the question
    for token, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(m\b|million|k\b|thousand)", question.lower()):
        question_numbers.add(round(float(token) * (1_000_000 if unit[0] == "m" else 1_000), 6))
    if round(value, 6) in question_numbers:
        return True
    if 0 <= value <= 12 and re.search(r"vacan|month", question, re.I):
        return True
    return False


def _check(values: dict, ctx: dict, assumptions: dict) -> list[str]:
    """Names of inputs that came from nowhere (not a tool result, the question, or a labelled assumption)."""
    if ctx.get("skip_input_check"):
        return []
    return [name for name, value in values.items() if value is not None and not _known(value, ctx, assumptions)]


# --- operations ---------------------------------------------------------------------------------------------------

def _pct(part, whole):
    return round(part / whole * 100, 2) if whole else None


_AMOUNT = r"(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d,.]*\d)\s*(k\b)?"
_RATE = r"\s*(?:AED\s*)?(?:%|psf\b|monthly|(?:/|per|an?|each|every)\s*(?:sq|square|month|m2|sqm))"  # not a yearly total
_COST_LABEL = r"\s*(?:AED\s*)?(?:in\s+|for\s+)?(?:service charge|maintenance)"
_RATED_COST = re.compile(rf"(?:service charges?|maintenance)[^\d.;?]{{0,20}}{_AMOUNT}{_RATE}"
                         rf"|{_AMOUNT}{_RATE}[^\d,.;?]{{0,15}}(?:service charge|maintenance)", re.I)
_RATED_NOTE = ("The user gave a cost as a rate (per sq ft, per month or %), and it is not included here. Say so, and ask "
               "for the yearly AED amount; do not present this as the net yield after that cost.")


def _stated_costs(question: str) -> dict:
    """Vacancy and yearly costs the user wrote in the question."""
    text = question or ""
    found = {}
    for key, label in (("service_charge_aed", r"service charges?"), ("maintenance_aed", r"maintenance(?:\s+expenses?)?")):
        # The figure after the label first: in "rent 80,000, service charge 12,000" the 80,000 is the rent.
        match = re.search(rf"{label}\s*(?:of|is|are|at|:|=)?\s*(?:AED\s*)?{_AMOUNT}(?!{_RATE}|{_COST_LABEL})", text, re.I) \
            or re.search(rf"{_AMOUNT}\s*(?:AED\s*)?(?:in\s+|for\s+)?{label}", text, re.I)
        if match:
            found[key] = _num(match.group(1)) * (1000 if match.group(2) else 1)
    if (match := re.search(r"(\d+(?:\.\d+)?)\s+months?\s+(?:of\s+)?vacan", text, re.I)):
        found["vacancy_months"] = _num(match.group(1))
    elif (match := re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+months?\s+(?:of\s+)?vacan", text, re.I)):
        found["vacancy_months"] = float(_WORD_MONTHS[match.group(1).lower()])
    elif re.search(r"\bone month of vacancy\b|\bvacan\w*\s+of\s+one month\b", text, re.I):
        found["vacancy_months"] = 1.0
    return {k: v for k, v in found.items() if v is not None}


def _cost_inputs(args, ctx):
    given = {**(args.get("assumptions") or {})}
    for key in ("service_charge_aed", "maintenance_aed", "vacancy_months", "annual_operating_costs"):
        if args.get(key) is not None:
            given[key] = args.get(key)
    stated = _stated_costs(str((ctx or {}).get("question") or ""))
    service = _num(given.get("service_charge_aed"))
    maintenance = _num(given.get("maintenance_aed"))
    vacancy = _num(given.get("vacancy_months"))
    operating = _num(given.get("annual_operating_costs"))
    if service is None:
        service = stated.get("service_charge_aed") or 0.0
    if maintenance is None:
        maintenance = stated.get("maintenance_aed") or 0.0
    if vacancy is None:
        vacancy = stated.get("vacancy_months") or 0.0
    if operating is not None and not maintenance and not service:
        maintenance = operating
    return service or 0.0, maintenance or 0.0, vacancy or 0.0


def _net_breakdown(price, rent, service, maintenance, vacancy):
    if price is None or price <= 0:
        return {"ok": False, "error": "purchase price must be greater than zero"}
    if rent is None or rent < 0:
        return {"ok": False, "error": "annual rent cannot be negative"}
    if vacancy < 0 or vacancy > 12:
        return {"ok": False, "error": "vacancy must be between 0 and 12 months"}
    if service < 0 or maintenance < 0:
        return {"ok": False, "error": "costs cannot be negative"}
    vacancy_loss = rent * vacancy / 12
    collected = rent - vacancy_loss
    expenses = service + maintenance
    net_income = collected - expenses
    return {"vacancy_months": vacancy, "vacancy_loss_aed": round(vacancy_loss, 2),
            "collected_rent_aed": round(collected, 2), "service_charge_aed": service,
            "maintenance_aed": maintenance, "annual_expenses_aed": round(expenses, 2),
            "net_annual_income_aed": round(net_income, 2),
            "gross_yield_pct": _pct(rent, price), "net_yield_pct": _pct(net_income, price)}


def _yield(args, ctx):
    price, rent = _num(args.get("price")), _num(args.get("annual_rent"))
    if not price or rent is None:
        return {"ok": False, "error": "need price and annual_rent"}
    for row in (ctx or {}).get("yield_rows") or []:
        typical_price, typical_rent = _num(row.get("typical_price")), _num(row.get("typical_annual_rent"))
        if typical_price and typical_rent and abs(typical_price - price) < 1 and abs(typical_rent - rent) < 1:
            return {"ok": False, "error": ("that price and rent are the area's typical totals, not the yield inputs. "
                                           f"Quote gross_yield_pct {row.get('gross_yield_pct')} from rent per sq ft "
                                           f"{row.get('rent_per_sqft')} / price per sq ft {row.get('price_per_sqft')}.")}
    service, maintenance, vacancy = _cost_inputs(args, ctx)
    breakdown = _net_breakdown(price, rent, service, maintenance, vacancy)
    if breakdown.get("ok") is False:
        return breakdown
    out = {"gross_yield_pct": breakdown["gross_yield_pct"]}
    if service or maintenance or vacancy:
        out.update(breakdown)
        out["note"] = ("Net yield uses rent after vacancy, minus service charges and maintenance, divided by price. "
                       "Quote vacancy_loss_aed, collected_rent_aed, annual_expenses_aed, net_annual_income_aed and net_yield_pct.")
    if not (service and maintenance) and _RATED_COST.search(str((ctx or {}).get("question") or "")):
        out["note"] = _RATED_NOTE
    return out


def _max_price(args, ctx):
    rent = _num(args.get("annual_rent"))
    target = _num(args.get("target_yield_pct"))
    if target is None:
        target = _num((args.get("assumptions") or {}).get("target_yield_pct"))
    if rent is None or target is None:
        question = str((ctx or {}).get("question") or "")
        if rent is None and (match := re.search(r"(?:rent|income)[^\d]{0,20}(\d[\d,]*(?:\.\d+)?)", question, re.I)):
            rent = _num(match.group(1))
        if target is None and (match := re.search(r"(\d+(?:\.\d+)?)\s*%", question)):
            target = _num(match.group(1))
    if not rent or not target:
        return {"ok": False, "error": "need annual_rent and target_yield_pct"}
    if rent < 0 or target <= 0 or target > 100:
        return {"ok": False, "error": "target yield must be between 0 and 100, and rent cannot be negative"}
    price = rent / (target / 100)
    return {"max_price_aed": round(price), "annual_rent": rent, "target_yield_pct": target,
            "check_yield_pct": _pct(rent, price),
            "note": "Maximum price is annual rent divided by the target yield. Quote max_price_aed in AED."}


def _payment_plan(args, ctx):
    items = args.get("items") or []
    stages = []
    for item in items:
        pct = _num(item.get("pct") if item.get("pct") is not None else item.get("percent") or item.get("value"))
        if pct is None:
            continue
        stages.append({"name": item.get("name") or "stage", "pct": pct})
    if not stages:
        stages = [{"name": f"stated {pct:g}%", "pct": pct}
                  for pct in (_num(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", str((ctx or {}).get("question") or "")))
                  if pct is not None]
    if not stages:
        return {"ok": False, "error": "need payment-plan percentages"}
    if any(stage["pct"] < 0 for stage in stages):
        return {"ok": False, "error": "payment-plan percentages cannot be negative"}
    total = round(sum(stage["pct"] for stage in stages), 2)
    difference = round(total - 100, 2)
    status = "valid" if abs(difference) <= 0.5 else "conflict"
    return {"stages": stages, "total_pct": total, "expected_pct": 100, "difference_pct": difference, "status": status,
            "note": ("The milestones add up to 100%." if status == "valid" else
                     f"The milestones add up to {total:g}%, which is {abs(difference):g} points away from 100%.")}


def _change(args, ctx):
    old, new = _num(args.get("old")), _num(args.get("new"))
    if old is None or new is None:
        return {"ok": False, "error": "need old and new"}
    return {"difference": round(new - old, 2), "pct_change": _pct(new - old, old) if old else None,
            "direction": "up" if new > old else "down" if new < old else "unchanged"}


def _compare(args, ctx):
    """Each item against the others and against an average (given, or the items' own average)."""
    items = args.get("items") or []
    field = args.get("field")
    values = [(str(i.get("name")), _num(i.get(field))) for i in items if _num(i.get(field)) is not None]
    if len(values) < 2 and _num(args.get("average")) is None:
        return {"ok": False, "error": "need two items with that field, or an average"}
    average = _num(args.get("average"))
    average_source = "given"
    if average is None:
        average, average_source = round(sum(v for _, v in values) / len(values), 2), "average of these items"
    lowest = min(values, key=lambda x: x[1])
    return {"field": field, "average": average, "average_source": average_source, "items": [
        {"name": name, "value": value, "vs_average": round(value - average, 2), "vs_average_pct": _pct(value - average, average),
         "vs_lowest": round(value - lowest[1], 2)} for name, value in values]}


def _rank(args, ctx):
    """Rank items by one field; items below the data minimum are listed apart as limited data."""
    items = args.get("items") or []
    field = args.get("by")
    order = args.get("order") or "desc"
    uses_rent = any(word in str(field) for word in ("rent", "yield"))
    ranked, limited, missing = [], [], []
    for item in items:
        value = _num(item.get(field))
        if value is None:
            missing.append(item.get("name") or item.get("place"))
            continue
        sales = _num(item.get("sales_count") if "sales_count" in item else item.get("sales"))
        rents = _num(item.get("rent_contracts") if "rent_contracts" in item else item.get("rents"))
        short = []
        if sales is not None and sales < MIN_SALES:
            short.append(f"{int(sales)} sales")
        if uses_rent and rents is not None and rents < MIN_RENTS:
            short.append(f"{int(rents)} rent contracts")
        row = {"name": item.get("name") or item.get("place"), field: value}
        for extra in ("sales_count", "sales", "rent_contracts", "rents", "last_sold_on", "latest_date"):
            if item.get(extra) is not None:
                row[extra] = item[extra]
        (limited if short else ranked).append({**row, **({"limited_by": ", ".join(short)} if short else {})})
    ranked.sort(key=lambda r: r[field], reverse=order != "asc")
    for position, row in enumerate(ranked, 1):
        row["rank"] = position
    return {"by": field, "order": order, "ranked": ranked, "limited_data": limited, "no_data": missing,
            "rule": f"ranked only with at least {MIN_SALES} sales" + (f" and {MIN_RENTS} rent contracts" if uses_rent else "")}


def _scenario(args, ctx):
    """Purchase scenario: upfront cash, mortgage payment, yields, cash-on-cash return, and what-if cases."""
    price, rent = _num(args.get("price")), _num(args.get("annual_rent"))
    if not price:
        return {"ok": False, "error": "need price"}
    given = {k: v for k, v in (args.get("assumptions") or {}).items() if _num(v) is not None}
    for key, value in _stated_costs(str((ctx or {}).get("question") or "")).items():
        given.setdefault(key, value)
    a = {**DEFAULT_ASSUMPTIONS, **{k: _num(v) for k, v in given.items()}}
    down_pct = _num(args.get("down_payment_pct"))
    down_pct = 100.0 if down_pct is None else down_pct
    down = price * down_pct / 100
    loan = price - down
    fees = price * (a["dld_fee_pct"] + a["agent_fee_pct"]) / 100
    monthly = 0.0
    if loan > 0:
        r, n = a["mortgage_rate_pct"] / 100 / 12, int(a["mortgage_years"]) * 12
        monthly = loan * r / (1 - (1 + r) ** -n) if r else loan / n

    def case(rent_value, rate_pct):
        pay = monthly
        if loan > 0 and rate_pct != a["mortgage_rate_pct"]:
            r, n = rate_pct / 100 / 12, int(a["mortgage_years"]) * 12
            pay = loan * r / (1 - (1 + r) ** -n) if r else loan / n
        if rent_value is None:
            return {"monthly_mortgage": round(pay)}
        breakdown = _net_breakdown(price, rent_value, a["service_charge_aed"], a["maintenance_aed"], a["vacancy_months"])
        if breakdown.get("ok") is False:
            return breakdown
        net_income = breakdown["net_annual_income_aed"] - pay * 12
        return {"annual_rent": round(rent_value), "monthly_mortgage": round(pay),
                "gross_yield_pct": breakdown["gross_yield_pct"], "net_yield_pct": breakdown["net_yield_pct"],
                "vacancy_loss_aed": breakdown["vacancy_loss_aed"], "collected_rent_aed": breakdown["collected_rent_aed"],
                "annual_expenses_aed": breakdown["annual_expenses_aed"],
                "yearly_cash_flow": round(net_income), "cash_on_cash_pct": _pct(net_income, down + fees)}

    base = case(rent, a["mortgage_rate_pct"])
    if isinstance(base, dict) and base.get("ok") is False:
        return base
    out = {"price": price, "down_payment": round(down), "loan": round(loan), "upfront_fees": round(fees),
           "cash_needed": round(down + fees), "base": base,
           "assumptions_used": {k: a[k] for k in DEFAULT_ASSUMPTIONS},
           "assumptions_from_user": sorted(given), "assumptions_defaulted": sorted(set(DEFAULT_ASSUMPTIONS) - set(given))}
    if rent is not None:
        out["what_if"] = {"rent_down_10pct": case(rent * 0.9, a["mortgage_rate_pct"]),
                          "rate_up_1pt": case(rent, a["mortgage_rate_pct"] + 1)}
    return out


_OPERATIONS = {"yield": _yield, "change": _change, "compare": _compare, "rank": _rank, "scenario": _scenario,
               "max_price": _max_price, "payment_plan": _payment_plan}

PARAMETERS = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": list(_OPERATIONS),
                      "description": "yield: price + annual_rent, plus vacancy_months, service_charge_aed and maintenance_aed "
                                     "when the user gave them. max_price: annual_rent + target_yield_pct. "
                                     "payment_plan: items with name and pct. change: old + new. compare: items + field (+ average). "
                                     "rank: items + by + order. scenario: price (+ annual_rent, down_payment_pct, assumptions)."},
        "price": {"type": "number"}, "annual_rent": {"type": "number"},
        "target_yield_pct": {"type": "number"}, "vacancy_months": {"type": "number"},
        "maintenance_aed": {"type": "number"}, "service_charge_aed": {"type": "number"},
        "old": {"type": "number"}, "new": {"type": "number"},
        "items": {"type": "array", "items": {"type": "object"},
                  "description": "Rows copied from a tool result, keeping name, the field, sales_count/rent_contracts and dates"},
        "field": {"type": "string"}, "by": {"type": "string"}, "order": {"type": "string", "enum": ["asc", "desc"]},
        "average": {"type": "number"},
        "down_payment_pct": {"type": "number"},
        "assumptions": {"type": "object", "description": "User-given or stated values: dld_fee_pct, agent_fee_pct, "
                                                         "mortgage_rate_pct, mortgage_years, service_charge_aed, "
                                                         "maintenance_aed, vacancy_months, target_yield_pct"},
    },
    "required": ["operation"],
    "additionalProperties": False,
}


async def calculate(args: dict, ctx: dict) -> dict:
    operation = args.get("operation")
    if operation not in _OPERATIONS:
        return {"ok": False, "error": f"unknown operation {operation}"}
    assumptions = args.get("assumptions") or {}
    inputs = {k: _num(args.get(k)) for k in ("price", "annual_rent", "old", "new", "average",
                                            "target_yield_pct", "vacancy_months", "maintenance_aed", "service_charge_aed")}
    for item in args.get("items") or []:
        for key, value in item.items():
            if key != "name" and _num(value) is not None and not isinstance(value, str):
                inputs[f"items.{item.get('name')}.{key}"] = _num(value)
    unknown = _check(inputs, ctx, assumptions)
    if unknown:
        return {"ok": False, "error": "these inputs are not in any tool result, the question or the assumptions: "
                                      + ", ".join(unknown[:8])}
    result = _OPERATIONS[operation](args, ctx)
    if result.get("ok") is False:
        return result
    return {"ok": True, "operation": operation, **result}
