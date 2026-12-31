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
    "service_charge_aed": 0.0,   # yearly; 0 when unknown (net yield then equals gross)
}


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
    question_numbers = numbers_in(ctx.get("question") or "")
    # "1.5M" / "2 million" in the question
    for token, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(m\b|million|k\b|thousand)", str(ctx.get("question") or "").lower()):
        question_numbers.add(round(float(token) * (1_000_000 if unit[0] == "m" else 1_000), 6))
    return round(value, 6) in question_numbers


def _check(values: dict, ctx: dict, assumptions: dict) -> list[str]:
    """Names of inputs that came from nowhere (not a tool result, the question, or a labelled assumption)."""
    if ctx.get("skip_input_check"):
        return []
    return [name for name, value in values.items() if value is not None and not _known(value, ctx, assumptions)]


# --- operations ---------------------------------------------------------------------------------------------------

def _pct(part, whole):
    return round(part / whole * 100, 2) if whole else None


def _yield(args, ctx):
    price, rent = _num(args.get("price")), _num(args.get("annual_rent"))
    service = _num((args.get("assumptions") or {}).get("service_charge_aed")) or 0.0
    if not price or rent is None:
        return {"ok": False, "error": "need price and annual_rent"}
    out = {"gross_yield_pct": _pct(rent, price)}
    if service:
        out["net_yield_pct"] = _pct(rent - service, price)
    return out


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
        net_income = rent_value - a["service_charge_aed"] - pay * 12
        return {"annual_rent": round(rent_value), "monthly_mortgage": round(pay),
                "gross_yield_pct": _pct(rent_value, price), "net_yield_pct": _pct(rent_value - a["service_charge_aed"], price),
                "yearly_cash_flow": round(net_income), "cash_on_cash_pct": _pct(net_income, down + fees)}

    out = {"price": price, "down_payment": round(down), "loan": round(loan), "upfront_fees": round(fees),
           "cash_needed": round(down + fees), "base": case(rent, a["mortgage_rate_pct"]),
           "assumptions_used": {k: a[k] for k in DEFAULT_ASSUMPTIONS},
           "assumptions_from_user": sorted(given), "assumptions_defaulted": sorted(set(DEFAULT_ASSUMPTIONS) - set(given))}
    if rent is not None:
        out["what_if"] = {"rent_down_10pct": case(rent * 0.9, a["mortgage_rate_pct"]),
                          "rate_up_1pt": case(rent, a["mortgage_rate_pct"] + 1)}
    return out


_OPERATIONS = {"yield": _yield, "change": _change, "compare": _compare, "rank": _rank, "scenario": _scenario}

PARAMETERS = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": list(_OPERATIONS),
                      "description": "yield: price + annual_rent. change: old + new. compare: items + field (+ average). "
                                     "rank: items + by + order. scenario: price (+ annual_rent, down_payment_pct, assumptions)."},
        "price": {"type": "number"}, "annual_rent": {"type": "number"},
        "old": {"type": "number"}, "new": {"type": "number"},
        "items": {"type": "array", "items": {"type": "object"},
                  "description": "Rows copied from a tool result, keeping name, the field, sales_count/rent_contracts and dates"},
        "field": {"type": "string"}, "by": {"type": "string"}, "order": {"type": "string", "enum": ["asc", "desc"]},
        "average": {"type": "number"},
        "down_payment_pct": {"type": "number"},
        "assumptions": {"type": "object", "description": "User-given or stated values: dld_fee_pct, agent_fee_pct, "
                                                         "mortgage_rate_pct, mortgage_years, service_charge_aed"},
    },
    "required": ["operation"],
    "additionalProperties": False,
}


async def calculate(args: dict, ctx: dict) -> dict:
    operation = args.get("operation")
    if operation not in _OPERATIONS:
        return {"ok": False, "error": f"unknown operation {operation}"}
    assumptions = args.get("assumptions") or {}
    inputs = {k: _num(args.get(k)) for k in ("price", "annual_rent", "old", "new", "average")}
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
