"""Exact arithmetic for the advice answer. The model writes each calculation as an expression; this module
evaluates it, so a payment, loan size or IRR is never the model's mental arithmetic (ACOT QA AI-030 said
AED 1,095,000 for a loan worth AED 909,152; AI-033 said 7.01% for an IRR of 7.12%)."""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from decimal import Decimal

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def pmt(rate, n, pv):
    """Level payment that repays pv over n periods at rate per period."""
    return pv / n if rate == 0 else pv * rate / (1 - (1 + rate) ** -n)


def pv(rate, n, payment):
    """Loan a level payment over n periods can service."""
    return payment * n if rate == 0 else payment * (1 - (1 + rate) ** -n) / rate


def fv(rate, n, value):
    return value * (1 + rate) ** n


_MONEY = r"(?:AED\s*)?(\d[\d,]*(?:\.\d+)?)(?:\s*(million|thousand|m|k)\b)?(?![\w%]|[.,]\d)"
_PERCENT = r"(\d+(?:\.\d+)?)\s*%"
_SCALE = {"m": 1_000_000, "million": 1_000_000, "k": 1_000, "thousand": 1_000}


class VerifiedCalculation(str):
    """A rendered result that has passed input and arithmetic validation."""


class VerifiedYieldCheck(VerifiedCalculation):
    """A quoted yield checked with its practical effect on required income."""


def _amount(match, group=1):
    number = Decimal(match[group].replace(",", ""))
    return number * _SCALE.get((match[group + 1] or "").lower(), 1)


def _aed(value):
    return f"AED {value:,.2f}".removesuffix(".00")


def explain_noi(rent, costs, price, noi, *, fees=None, breakdown=(), one_sentence=False, aed=_aed):
    """Explain a verified annual income and its separate yield bases."""
    lead = f"**Annual NOI: {aed(noi)}. Net yield on purchase price: {noi / price:.2%}.**"
    if one_sentence:
        result = (f"**Annual NOI is {aed(noi)}** ({aed(rent)} collected rent − {aed(costs)} operating costs), "
                  f"giving **{noi / price:.2%}** on the {aed(price)} purchase price")
        if fees is not None:
            total = price + fees
            result += f" and **{noi / total:.2%}** on the {aed(total)} total acquisition cost"
        return result + "."

    steps = [*breakdown,
             f"**Net operating income (NOI):** {aed(rent)} collected rent − {aed(costs)} annual operating costs = **{aed(noi)}**.",
             f"**Net yield on purchase price:** {aed(noi)} ÷ {aed(price)} × 100 = **{noi / price:.2%}**."]
    if fees is not None:
        total = price + fees
        steps.append(f"**Net yield on total acquisition cost of {aed(total)}:** "
                     f"Add {aed(fees)} in acquisition fees to the purchase price, then divide {aed(noi)} by {aed(total)} × 100 = **{noi / total:.2%}**.")
    else:
        steps.append("**Including fees:** To calculate yield on the total amount invested, add the acquisition fees to the purchase price.")
    steps.append("**What it means:** NOI is the property's annual operating result before borrowing costs. "
                 "This assumes the stated expenses cover all operating costs. Use yield on total acquisition cost to compare purchases when fees are known.")
    return lead + "\n\n" + "\n".join(f"- {step}" for step in steps)


def _operand_value(field, basis):
    if field == "area_sqft":
        match = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)\s*(?:chargeable\s+)?(?:sq\.?\s*ft\.?|square feet)", basis.strip(), re.I)
        return Decimal(match[1].replace(",", "")) if match else None
    if field == "rate_pct":
        match = re.search(_PERCENT, basis)
        return Decimal(match[1]) if match else None
    if field == "years":
        match = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\b", basis, re.I)
        if not match:
            return None
        duration = match[1].casefold()
        words = "one two three four five six seven eight nine ten".split()
        return Decimal(int(duration) if duration.isdecimal() else words.index(duration) + 1)
    if re.search(r"\b(?:nothing|zero|no (?:rent|net income|fees))\b", basis, re.I):
        return Decimal(0)
    values = {_amount(match) for match in re.finditer(_MONEY, basis, re.I)}
    return next(iter(values)) if len(values) == 1 else None


_SCENARIO_FIELDS = {
    "portfolio_split": {"total_budget", "unit_count"},
    "purchase_cash_scenario": {"available_cash"},
    "handover_break_even": {"ready_price", "alternative_price"},
    "rental_return_scenario": {"purchase_price", "annual_rent", "annual_operating_costs", "vacancy_months"},
}


def _price_role(text):
    ready = bool(re.search(r"\b(?:ready|completed|existing|built|finished)\b", text))
    future = bool(re.search(r"\b(?:off[- ]?plan|under construction|pre[- ]?construction)\b", text))
    if ready != future:
        return "ready_price" if ready else "alternative_price"


_WAIT_FIELDS = {"wait_months", "wait_years"}
_LOAN_TERMS = {"mortgage_rate_pct", "mortgage_years"}
_OPERATING_INPUTS = {"annual_rent", "annual_expenses"}
_WAIT_CHANGES = {prefix + key for prefix in ("add_", "subtract_") for key in _WAIT_FIELDS}
_DURATION_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_WAIT_UNITS = {
    "wait_years": r"(?:years?|saal|साल|वर्ष)",
    "wait_months": r"(?:months?|mahin[ae]|mahiney|महीना|महीने|महीनों|माह)",
}
_WAIT_SEPARATOR = r"[\s-]+(?:(?:additional|extra|more|further|fewer|अतिरिक्त|और)[\s-]+)?"
_WAIT_SPAN = re.compile(
    rf"(?<![\w.-])(\d+(?:\.\d+)?|{'|'.join(_DURATION_WORDS)}){_WAIT_SEPARATOR}"
    rf"(?P<unit>{'|'.join(_WAIT_UNITS.values())})(?![\w\u0900-\u0963])")


def _duration_matches(basis, field, value):
    unit = "years?" if field.endswith("years") else "months?"
    separator = r"[\s-]+"
    if field in _WAIT_FIELDS | _WAIT_CHANGES:
        unit = _WAIT_UNITS[field.removeprefix("add_").removeprefix("subtract_")]
        separator = _WAIT_SEPARATOR
    numbers = "|".join(_DURATION_WORDS)
    quantities = re.findall(rf"(?<![\w.-])(\d+(?:\.\d+)?|{numbers})(?!\w)", basis)
    if len(quantities) != 1 or not re.search(rf"\b{re.escape(quantities[0])}{separator}{unit}(?![\w\u0900-\u0963])", basis):
        return False
    raw = quantities[0]
    return Decimal(_DURATION_WORDS.index(raw) if raw in _DURATION_WORDS else raw) == Decimal(str(value))


_RENTAL_RETURN_KIND = "rental_return_scenario"
_RENTAL_RETURN_METRICS = {
    None, "gross_yield", "gross_rental_yield", "net_yield", "net_rental_yield",
    "noi", "net_operating_income", "rental_returns", "collected_rent", "annual_collected_rent",
}
_RENTAL_COST_ROLE = r"\b(?:maintenance|service charges?|operating (?:costs|expenses)|running (?:costs|expenses)|annual (?:costs|expenses))\b"
_VACANCY_ROLE = r"\b(?:vacancy|vacant|unoccupied|empty|without (?:a )?tenant)\b"
_COLLECTED_ROLE = r"\b(?:collected|effective|actual|after vacancy|net rent)\b"


def rental_return_scope(plan, previous):
    """Adapt legacy calculator labels only within a buyer-supplied rental scenario."""
    if not plan or plan.get("requested_action") != "calculate":
        return plan
    kind = plan.get("calculation")
    if kind == _RENTAL_RETURN_KIND:
        return plan
    if kind not in (None, "typed_noi", "typed_gross_yield"):
        return plan
    fields = {item.get("field") for item in plan.get("operands") or ()}
    if (("vacancy_months" in fields and fields & {"annual_rent", "monthly_rent", "annual_collected_rent"}) or
            (plan.get("task_relation") == "continue" and (previous or {}).get("kind") == _RENTAL_RETURN_KIND)):
        return {**plan, "calculation": _RENTAL_RETURN_KIND, "route": "buyer_calculation"}
    return plan


def _rental_operand(field, span):
    from app.answers.semantic_contract import _ANNUAL, _MONTHLY, _parse, _role_text

    text = _role_text(span)
    if field == "vacancy_months":
        if not re.search(_VACANCY_ROLE, text):
            return None
        duration = re.sub(r"\b(?:vacant|unoccupied|empty)\s+(?=months?\b)", "", text)
        match = re.search(_WAIT_SPAN, duration)
        if not match or not re.fullmatch(_WAIT_UNITS["wait_months"], match["unit"]):
            return None
        token = match[1]
        value = Decimal(_DURATION_WORDS.index(token) if token in _DURATION_WORDS else token)
        return value if 0 <= value <= 12 and _duration_matches(duration, "wait_months", value) else None
    if field in {"rent_change_pct", "cost_change_pct"}:
        rent = bool(re.search(r"\b(?:rent|rental income|kiraya|kiraye)\b", text))
        costs = bool(re.search(_RENTAL_COST_ROLE, text))
        if rent == costs or (field == "rent_change_pct") != rent:
            return None
        # A percentage change needs an explicit direction and a relative basis.
        rate = re.search(r"\bby\s+(\d+(?:\.\d+)?)\s*(?:%|percent\b)", text)
        up = bool(re.search(r"\b(?:increas\w*|ris(?:e|es|ing)|rais\w*|goes up|higher)\b", text))
        down = bool(re.search(r"\b(?:decreas\w*|reduc\w*|fall\w*|cut|drop\w*|goes down|lower)\b", text))
        if not rate or up == down:
            return None
        magnitude = Decimal(rate[1])
        return magnitude if up else -magnitude
    if field in {"annual_rent", "monthly_rent"} and re.search(_COLLECTED_ROLE, text):
        return None
    # In a rental scenario an owner's quoted charge can express rent without
    # the noun. Require the whole clause to be a single price and frequency.
    # A service charge, management fee or payment by the owner cannot match.
    if field in {"annual_rent", "monthly_rent"} and re.fullmatch(
        rf"(?:(?:i|we|the owner|the landlord) (?:would |will |can )?)?"
        rf"(?:charge|charging|ask for)\s+{_MONEY}\s+(?:{_MONTHLY.pattern}|{_ANNUAL.pattern})", text, re.I
    ):
        return _parse(field, "rent " + text)
    if field == "annual_operating_costs":
        if not re.search(_RENTAL_COST_ROLE, text) or not _ANNUAL.search(text) or _MONTHLY.search(text):
            return None
        # Bind a single stated cost. The renderer makes the scope of costs explicit.
        return _parse(field, "total operating costs " + text)
    return _parse(field, text)


def _rental_input_clauses(text):
    return [clause.strip() for clause in re.split(r"[,.;?!।](?!\d)|\b(?:and|but|with|और)\b", text)
            if clause.strip()]


def unqualified_rental_amount(question):
    """Find an explicitly stated rent whose payment period is missing."""
    from app.answers.semantic_contract import _ANNUAL, _MONTHLY, _role_text

    clauses = _rental_input_clauses(_role_text(question))
    values = []
    for clause in clauses:
        if not (_ANNUAL.search(clause) or _MONTHLY.search(clause)) and (
                amount := _rental_operand("annual_rent", "annual " + clause)) is not None:
            values.append(amount)
    return values[0] if len(values) == 1 else None


def _rental_return_inputs(question, plan, previous):
    """Ground the latest inputs in buyer text, independently of prior answer prose."""
    from app.answers.intent_route import _BED_NAMED
    from app.answers.semantic_contract import _grounded_span, _norm

    editing = plan.get("task_relation") == "continue"
    if (plan.get("task_relation") not in {None, "new", "continue"}
            or editing and (previous or {}).get("kind") != _RENTAL_RETURN_KIND
            or plan.get("requested_metric") not in _RENTAL_RETURN_METRICS
            or set(plan.get("requested_metrics") or ()) - _RENTAL_RETURN_METRICS
            or set(plan.get("evidence_sources") or ()) - {"user_inputs", "conversation"}
            or plan.get("information_source") not in {None, "none", "conversation", "user_inputs"}
            or any(plan.get(field) for field in ("actions", "secondary_actions", "qualifiers", "project", "developer"))):
        return None
    text = _norm(question)
    text = re.sub(r"^\d{1,2}[.)]\s+(?=\D)", "", text)
    text = _BED_NAMED.sub(" ", text)
    if re.search(r"\b(?:usd|eur|gbp|inr|rupees?|not|never|mortgage|financing|debt service)\b|[$€£₹]|(?<!\w)[-−]\s*\d", text):
        return None
    parts = _rental_input_clauses(text)
    allowed = _SCENARIO_FIELDS[_RENTAL_RETURN_KIND] | {"monthly_rent", "acquisition_fees"}
    if editing:
        allowed = allowed | {"rent_change_pct", "cost_change_pct"}

    bound, used = {}, set()
    for op in plan.get("operands") or ():
        field, value = op.get("field"), op.get("value")
        span = _norm(op.get("basis") or "")
        if field == "annual_collected_rent":
            # Older plans sometimes use this label for a quoted annual rent.
            # The role checker still requires rent before vacancy in the buyer text.
            field = "annual_rent"
        elif field in ("signed_rent_change_pct", "signed_cost_change_pct"):
            # The planner may include the sign qualifier in the role name.
            # Validate the signed value against the same verbatim clause below.
            field = field.removeprefix("signed_")
        if field not in allowed or field in bound:
            return None
        if type(value) not in (int, float) or not math.isfinite(value) or not span:
            return None
        number = Decimal(str(value))
        matches = [i for i, part in enumerate(parts) if _rental_operand(field, part) == number]
        if _grounded_span(text, span):
            matches = [i for i in matches if _grounded_span(parts[i], span)]
        if len(matches) != 1 or matches[0] in used:
            return None
        used.add(matches[0])
        bound[field] = number

    # Recover an omitted role only from an independently unambiguous clause.
    # Scope has already been selected, so this does not classify the question.
    for i, part in enumerate(parts):
        if i in used:
            continue
        matches = [(field, value) for field in allowed if (value := _rental_operand(field, part)) is not None]
        if len(matches) != 1 or matches[0][0] in bound:
            continue
        field, value = matches[0]
        bound[field] = value
        used.add(i)
    # Do not silently ignore a second amount or an edit the model left out.
    if any(re.search(r"\d", part) for i, part in enumerate(parts) if i not in used):
        return None
    if ({"annual_rent", "monthly_rent"} <= bound.keys()
            or "rent_change_pct" in bound and {"annual_rent", "monthly_rent"} & bound.keys()
            or {"annual_operating_costs", "cost_change_pct"} <= bound.keys()):
        return None
    current = {k: Decimal(v) for k, v in previous["strategy_inputs"].items()} if editing else {}
    if "monthly_rent" in bound:
        bound["annual_rent"] = bound.pop("monthly_rent") * 12
    for change, field in (("rent_change_pct", "annual_rent"), ("cost_change_pct", "annual_operating_costs")):
        if change in bound:
            factor = 1 + bound.pop(change) / 100
            if factor < 0 or field not in current:
                return None
            bound[field] = current[field] * factor
    result = {**current, **bound}
    if (not bound or not _SCENARIO_FIELDS[_RENTAL_RETURN_KIND] <= result.keys()
            or min(result.values()) < 0 or max(result.values()) > Decimal("1e12")
            or result["purchase_price"] <= 0 or result["vacancy_months"] > 12):
        return None
    return result


def _rental_return_figures(inputs):
    gross_rent = inputs["annual_rent"]
    collected = gross_rent * (12 - inputs["vacancy_months"]) / 12
    noi = collected - inputs["annual_operating_costs"]
    price = inputs["purchase_price"]
    return {
        "annual_rent": gross_rent, "collected_rent": collected, "noi": noi,
        "gross_yield": gross_rent / price, "net_yield": noi / price,
        **({"net_yield_all_in": noi / (price + inputs["acquisition_fees"])}
           if "acquisition_fees" in inputs else {}),
    }


def rental_return_scenario(question, plan, previous, *, update):
    from app.answers.public_language import wants_one_sentence

    inputs = _rental_return_inputs(question, plan, previous)
    if not inputs:
        return None
    figures = _rental_return_figures(inputs)
    old_inputs = ({key: Decimal(value) for key, value in previous["strategy_inputs"].items()}
                  if plan.get("task_relation") == "continue" else None)
    prior = _rental_return_figures(old_inputs) if old_inputs else None
    update.update(kind=_RENTAL_RETURN_KIND, strategy_inputs={k: str(v) for k, v in inputs.items()},
                  scenario_results={k: str(v) for k, v in figures.items()})
    if prior:
        update["previous_scenario_results"] = {k: str(v) for k, v in prior.items()}
    gross, collected, noi = (figures[k] for k in ("annual_rent", "collected_rent", "noi"))
    price, months, costs = (inputs[k] for k in ("purchase_price", "vacancy_months", "annual_operating_costs"))
    gross_rate, net_rate = figures["gross_yield"], figures["net_yield"]
    if prior and wants_one_sentence(question):
        return VerifiedCalculation(
            f"Annual NOI changes from {_aed(prior['noi'])} to **{_aed(noi)}**, gross yield from "
            f"{prior['gross_yield']:.2%} to **{gross_rate:.2%}**, and net yield from "
            f"{prior['net_yield']:.2%} to **{net_rate:.2%}** on the purchase price.")
    lead = f"**Annual NOI is {_aed(noi)}, gross yield is {gross_rate:.2%}, and net yield is {net_rate:.2%}** on the {_aed(price)} purchase price."
    if wants_one_sentence(question):
        return VerifiedCalculation(lead)
    lines = [lead]
    if prior:
        lines.extend(["", "| Annual measure | Previous scenario | Revised scenario |",
                      "| --- | ---: | ---: |"])
        for field, label in (("annual_rent", "Contractual rent"), ("collected_rent", "Rent after vacancy"),
                             ("noi", "NOI"), ("gross_yield", "Gross yield"), ("net_yield", "Net yield")):
            percent = field.endswith("yield")
            before, after = prior[field], figures[field]
            lines.append(f"| {label} | {f'{before:.2%}' if percent else _aed(before)} | "
                         f"{f'{after:.2%}' if percent else _aed(after)} |")
    vacancy_unit = "month" if months == 1 else "months"
    lines.extend(["", f"- **Rent after vacancy:** {_aed(gross)} × {12 - months:g} ÷ 12 = **{_aed(collected)}**, "
                  f"using {months:g} vacant {vacancy_unit}.",
                  f"- **NOI:** {_aed(collected)} collected rent − {_aed(costs)} stated annual costs.",
                  f"- **Gross yield:** {_aed(gross)} annual rent before vacancy ÷ {_aed(price)}.",
                  f"- **Net yield:** {_aed(noi)} NOI ÷ {_aed(price)}."])
    if "net_yield_all_in" in figures:
        lines.append(f"- **Net yield including stated acquisition fees:** {figures['net_yield_all_in']:.2%}.")
    lines.extend(["", "Use NOI to compare income after vacancy and the costs supplied. "
                  "Other operating costs and loan payments may reduce what you keep."])
    return VerifiedCalculation("\n".join(lines))


_PORTFOLIO_COUNTS = ("unit_count", "alternative_count")


def _portfolio_option(span, count, prior=None):
    """Bind a quantity to the home it describes, excluding bedroom numbers from the count."""
    from app.answers.intent_route import _BED_NAMED, _property_type_from_text, parse_bedrooms

    beds = parse_bedrooms(span)
    if len(beds) > 1 or len(_BED_NAMED.findall(span)) > len(beds):
        return None
    rest = _BED_NAMED.sub(" ", span)
    quantities = re.findall(r"\b(?:\d+|" + "|".join(_DURATION_WORDS) + r")\b", rest)
    if len(quantities) > 1:
        return None
    if quantities:
        token = quantities[0]
        if count != (int(token) if token.isdigit() else _DURATION_WORDS.index(token)):
            return None
    elif count != 1 or not (beds or _property_type_from_text(span) or re.search(r"\b(?:a|an|single)\b", span)):
        return None
    kind = _property_type_from_text(span)
    if beds == [0]:
        if kind and kind != "apartment":
            return None
        kind = "apartment"
    prior = prior or {}
    home = kind or prior.get("property_type") or "apartment"
    option = {"property_type": home, "beds": beds[0] if beds else None}
    if not beds and home == prior.get("property_type"):
        option = dict(prior)
    return option


def _portfolio_budget(question, decision, amount, previous):
    """Check the operation against the quoted amount before applying it once."""
    op = decision.get("budget_op")
    basis = next(o["basis"].strip().casefold() for o in decision["operands"] if o["field"] == "total_budget")
    match = re.search(_MONEY, basis, re.I)
    start = question.index(basis)
    before = re.split(r"[?!,;]|\.(?!\d)", question[:start + match.start()])[-1].strip()
    after = question[start + match.end():].strip()
    absolute = re.search(r"\b(?:to|at|of|is|now|use)\s*(?:aed)?$", before)
    added = re.search(r"\b(?:add|plus|another|additional|extra|increase|raise|boost|up)\b", before)
    removed = re.search(r"\b(?:subtract|minus|reduce|decrease|lower|cut|drop|down)\b", before)
    added = added or re.match(r"(?:more|extra|higher)\b", after)
    removed = removed or re.match(r"(?:less|lower)\b", after)
    if not absolute and added and removed:
        return None
    if absolute:
        stated = "set"
    elif added or removed:
        stated = "increase" if added else "decrease"
    elif re.search(r"\bby\s*(?:aed)?$", before):
        return None
    else:
        stated = "set"
    if op not in (None, stated):
        return None
    if stated == "set":
        return amount
    if previous is None:
        return None
    total = previous + (amount if stated == "increase" else -amount)
    return total if total > 0 else None


_CASH_ALLOCATION = {"deposit_pct", "reserve_pct", "reserve_aed"}


def _allocation_matches(text, start, end, field):
    """A bare number needs its role in the same clause, even when the quote omits it."""
    boundary = r"[,;?!]|\.(?!\d)|\b(?:and|but|then|with)\b"
    clause = (re.split(boundary, text[:start])[-1] + text[start:end]
              + re.split(boundary, text[end:], maxsplit=1)[0])
    reserve = bool(re.search(r"\b(?:reserv\w*|aside|emergenc\w*|buffer|keep back|set aside|retain)\b", clause))
    deposit = bool(re.search(r"\b(?:down[\s-]*payment|deposit|put down|upfront|down|initial payment)\b", clause))
    if re.search(r"[-−]\s*(?:aed\s*)?\d", clause):
        return False
    if field == "available_cash":
        return not reserve and not re.search(r"\b(?:purchase price|property price|loan amount|annual rent)\b", clause)
    return reserve != deposit and deposit == (field == "deposit_pct")


def _quoted_loan_terms(text):
    """Recover only a single explicitly priced mortgage term on a continued purchase."""
    rates = list(re.finditer(r"(?<![\w.-])(\d+(?:\.\d+)?)\s*(?:%|percent\b)", text))
    years = list(_TERM.finditer(text))
    if len(rates) != 1 or len(years) != 1:
        return []
    rate, term = rates[0], years[0]
    label = r"(?:(?:fixed|annual)\s+)*(?:(?:mortgage|loan)\s+rate|interest(?:\s+rate)?)"
    prefix = re.search(r"\b" + label + r"\s*(?:of|at|is|:)?\s*$", text[:rate.start()])
    suffix = re.match(r"\s*" + label + r"\b", text[rate.end():])
    if not (prefix or suffix) or re.search(
            r"\b(?:monthly (?:interest|rate)|apr|deposit|down payment|yield|growth|discount|inflation)\b"
            r"|(?:%|percent|interest|rate)\s+per month\b"
            r"|[-−]\s*\d", text):
        return []
    start = prefix.start() if prefix else rate.start()
    end = rate.end() + (suffix.end() if suffix else 0)
    return [{"field": "mortgage_rate_pct", "value": float(rate[1]), "basis": text[start:end]},
            {"field": "mortgage_years", "value": int(term[1]), "basis": term[0]}]


def _wait_direction(text, start, end):
    phrase = re.split(r"[?!,;।]|\.(?!\d)", text[max(0, start - 32):start])[-1] + text[start:end]
    phrase += re.split(r"[?!,;.।]|\b(?:which|what|how)\b", text[end:end + 24])[0]
    if re.search(r"\b(?:not|never|no|nahi|nahin)\b|नहीं", phrase):
        return None
    added = bool(re.search(
        r"\b(?:another|additional|extra|further|longer|later|more|add|plus|"
        r"(?:delay\w*|extend\w*|increase\w*|pushed back) by|delay of)\b"
        r"|(?:months?|years?|mahin[ae]y?|saal|महीने|महीनों|माह|साल|वर्ष)\s+"
        r"(?:(?:aur|और|की)\s+)?(?:delay(?:ed)?\b|late\b|देरी|विलंब)", phrase))
    removed = bool(re.search(r"\b(?:earlier|sooner|shorter|less|fewer|subtract|minus|pehle|pahle|"
                             r"(?:reduce\w*|shorten\w*|cut) by)\b|पहले", phrase))
    if added and removed:
        return None
    return "add_" if added else "subtract_" if removed else ""


def _handover_plan(text, decision):
    """Recover only unambiguous quoted inputs for an already selected calculation."""
    operands = decision.get("operands") or []
    if decision.get("task_relation") == "continue":
        # A signed addition is equivalent to subtraction only if the quote also
        # proves the magnitude, unit and direction in _scenario_inputs.
        normalized = []
        for op in operands:
            if (op.get("field") in {"add_wait_months", "add_wait_years"}
                    and type(op.get("value")) in (int, float) and op["value"] < 0):
                op = {**op, "field": op["field"].replace("add_", "subtract_"), "value": -op["value"]}
            normalized.append(op)
        return {**decision, "operands": normalized}
    supplied = {op.get("field") for op in operands}
    if ({"ready_price", "alternative_price"} <= supplied and supplied & _WAIT_FIELDS
            or decision.get("task_relation") != "new" or decision.get("scope") == "continue"
            or decision.get("result_mode") == "reuse" or
            re.search(r"\b(?:not|never|instead|deposit|loan|mortgage|fees|discount|budget|between)\b", text)):
        return decision
    # Bind each amount to its own adjacent home label. An unlabelled AED
    # value, range, additional amount or ambiguous duration cannot fill a gap.
    prices = list(re.finditer(
        r"\b(?:ready|completed|existing|built|finished|off[- ]?plan|under construction|pre[- ]?construction)\s+"
        r"(?:(?:apartment|home|unit|property|flat|project)\s+)?"
        r"(?:(?:costing|costs|priced at|at|for|is|price of)\s+)?(?=aed\b)" + _MONEY, text, re.I))
    waits = list(_WAIT_SPAN.finditer(text))
    if (len(prices) != 2 or len(waits) != 1
            or {_price_role(p[0]) for p in prices} != _SCENARIO_FIELDS["handover_break_even"]
            or not re.search(r"\b(?:handover|handed over|completion|delivery)\s+(?:in\s+|after\s+)?$",
                             text[:waits[0].start()])):
        return decision
    recovered = list(operands)
    for price in prices:
        field = _price_role(price[0])
        if field not in supplied:
            if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", price[1].rstrip(",")):
                return decision
            amount = _amount(price)
            if amount != amount.to_integral_value() or not math.isfinite(amount):
                return decision
            recovered.append({"field": field, "value": int(amount), "basis": price[0].rstrip(",")})
    if not supplied & (_WAIT_FIELDS | _WAIT_CHANGES):
        wait = waits[0]
        field = next(k for k, pattern in _WAIT_UNITS.items() if re.fullmatch(pattern, wait["unit"]))
        value = _DURATION_WORDS.index(wait[1]) if wait[1] in _DURATION_WORDS else float(wait[1])
        if not math.isfinite(value):
            return decision
        recovered.append({"field": field, "value": int(value) if value == int(value) else value, "basis": wait[0]})
    return {**decision, "operands": recovered}


def handover_scope(question, plan, previous):
    """Complete a personal break-even calculation before execution and review share it."""
    kind = plan.get("calculation")
    if (plan.get("requested_action") != "calculate" or kind not in (None, "handover_break_even")
            or plan.get("route") not in {"delegate", "buyer_calculation"}
            or plan.get("information_source") not in (None, "none", "user_inputs", "conversation")
            or set(plan.get("evidence_sources") or ()) - {"user_inputs", "conversation"}
            or any(plan.get(k) for k in ("actions", "secondary_actions", "requested_metrics"))):
        return plan
    if not kind:
        # An omitted subtype is recoverable only from an explicit planner metric
        # plus the full pair of user prices and a quoted handover period.
        metric = set((plan.get("requested_metric") or "").split("_"))
        if (plan.get("task_relation") != "new" or not {"break", "even"} <= metric
                or not metric & {"rent", "rental"} or metric - {
                    "break", "even", "rent", "rental", "income", "monthly", "annual", "yearly", "net"}):
            return plan
    text = question.casefold()
    candidate = _handover_plan(text, {**plan, "calculation": "handover_break_even"})
    ops = candidate.get("operands") or []
    if plan.get("task_relation") == "continue" and len(ops) == 1:
        # Reconcile a mislabelled delta only with a single explicit handover
        # change. Validation below still requires the exact quote, unit and value.
        waits = list(_WAIT_SPAN.finditer(text))
        field = ops[0].get("field")
        if (field in _WAIT_CHANGES and len(waits) == 1 and ops == plan.get("operands")
                and re.search(r"\b(?:handover|handed over|completion|delivery)\b|हैंडओवर", text)):
            direction = _wait_direction(text, *waits[0].span())
            if direction and not field.startswith(direction):
                unit = field.removeprefix("add_").removeprefix("subtract_")
                candidate["operands"] = [{**ops[0], "field": direction + unit}]
    if candidate == plan:
        return plan
    values = _scenario_inputs(question, candidate, previous)
    if not values or not values.keys() & _WAIT_FIELDS:
        return plan
    return candidate


def _scenario_inputs(question, decision, previous=None):
    """Check the planner's typed operands against distinct, complete source spans."""
    required = _SCENARIO_FIELDS.get(decision.get("calculation"))
    edit = decision.get("task_relation") == "continue"
    portfolio = decision.get("calculation") == "portfolio_split"
    if (not required or decision.get("task_relation") not in (None, "new", "continue")
            or any(decision.get(k) for k in ("actions", "secondary_actions", "year", "month",
                                              "project", "developer", "qualifiers"))
            or (not portfolio and (decision.get("beds") is not None or decision.get("home_type") not in (None, "any", "apartment")))
            or str(decision.get("place") or "").casefold() not in ("", "dubai")):
        return None
    remaining = question.casefold()
    inputs = {}
    operands = decision.get("operands") or ()
    cash = decision["calculation"] == "purchase_cash_scenario"
    allowed = required | {"purchase_cash_scenario": _CASH_ALLOCATION,
                          "handover_break_even": _WAIT_FIELDS,
                          "portfolio_split": {"vacancy_months", "alternative_count"}}.get(decision["calculation"], set())
    options = dict(previous.get("portfolio_options") or {}) if portfolio and edit and previous else {}
    if edit:
        if not previous or previous.get("kind") != decision["calculation"]:
            return None
        allowed = allowed | {"purchase_cash_scenario": _LOAN_TERMS | _OPERATING_INPUTS,
                             "handover_break_even": _WAIT_CHANGES}.get(decision["calculation"], set())
        if (cash and len(operands) < 2 and decision.get("requested_action") == "calculate"
                and decision.get("requested_metric") == "monthly_emi"):
            supplied = {op.get("field") for op in operands}
            if supplied <= _LOAN_TERMS:
                # Never replace a planner quote. Both spans still go through validation below.
                missing = [op for op in _quoted_loan_terms(remaining) if op["field"] not in supplied]
                operands = [*operands, *missing]
    # A planner sometimes quotes the label before the amount when the buyer
    # said the amount first. Only use independently grounded, distinct clauses.
    clauses = {}
    if decision["calculation"] == "handover_break_even":
        parts = re.split(r"\b(?:versus|vs|or|against|compared with|compared to)\b", remaining)
        if len(parts) == 2:
            clauses = {_price_role(part): part.strip() for part in parts}
            if clauses.keys() != required:
                clauses = {}
    for op in operands:
        field, value = op.get("field"), op.get("value")
        basis = (op.get("basis") or "").strip().casefold()
        if field in clauses and (basis not in remaining or not _price_role(basis)):
            basis = clauses[field]
        if (field not in allowed or field in inputs or not basis or remaining.count(basis) != 1
                or type(value) not in (float, int) or not math.isfinite(value)
                or value < 0 or (value == 0 and field not in {"vacancy_months", "mortgage_rate_pct", "annual_expenses", "annual_rent"})):
            return None
        start = remaining.index(basis)
        end = start + len(basis)
        if (start and remaining[start - 1] in "0123456789-") or (end < len(remaining) and remaining[end].isalnum()):
            return None
        if cash and not edit and len(operands) > 1 and not _allocation_matches(question.casefold(), start, end, field):
            return None
        if field in _WAIT_FIELDS | _WAIT_CHANGES | {"vacancy_months"}:
            if not _duration_matches(basis, field, value) or (field == "vacancy_months" and value > 12):
                return None
            # Check the sign independently of the planner's numeric magnitude.
            if field in _WAIT_CHANGES | _WAIT_FIELDS:
                direction = _wait_direction(remaining, start, end)
                if direction is None or field not in {direction + unit for unit in _WAIT_FIELDS}:
                    return None
        elif field == "mortgage_years":
            if not _duration_matches(basis, field, value) or value > 50 or int(value) != value:
                return None
        elif field in {"deposit_pct", "reserve_pct", "mortgage_rate_pct"}:
            if field == "mortgage_rate_pct" and (
                    not re.search(r"\b(?:interest|mortgage|loan|rate|apr)\b", basis)
                    or re.search(r"\b(?:deposit|reserve|down payment|monthly|apr)\b", basis)):
                return None
            unit = r"(?:%|percent\b)"
            quantity = re.findall(r"(?<![\d.-])(\d+(?:\.\d+)?)\s*" + unit, basis)
            if (len(quantity) != 1 or len(re.findall(r"\d+(?:\.\d+)?", basis)) != 1
                    or Decimal(quantity[0]) != Decimal(str(value))
                    or field.endswith("_pct") and value >= 100):
                return None
        elif field in _PORTFOLIO_COUNTS:
            option = _portfolio_option(basis, value, options.get(field))
            if not option:
                return None
            options[field] = option
        else:
            if field in _OPERATING_INPUTS:
                rent = bool(re.search(r"\b(?:rent|rental income)\b", basis))
                expenses = bool(re.search(r"\b(?:expenses?|costs?|outgoings?)\b", basis))
                if (rent == expenses or rent != (field == "annual_rent")
                        or not re.search(r"\b(?:annual(?:ly)?|yearly|per year|a year)\b", basis)
                        or re.search(r"\b(?:net|monthly|mortgage|weekly)\b", basis)):
                    return None
            if field in {"ready_price", "alternative_price"} and _price_role(basis) != field:
                return None
            if (re.search(r"[-−]\s*(?:aed\s*)?\d|%", basis)
                    or len(list(re.finditer(_MONEY, basis, re.I))) != 1
                    or _operand_value(field, basis) != Decimal(str(value))):
                return None
        remaining = remaining[:start] + " " * len(basis) + remaining[end:]
        inputs[field] = Decimal(str(value))
    # Read back a completed scenario only on an explicit conversation reuse
    # plan. Never interpret a missing edit or a new duration as a readback.
    reuse = (edit and not operands and decision["calculation"] == "handover_break_even"
             and decision.get("requested_action") == "calculate" and decision.get("result_mode") == "reuse"
             and set(decision.get("evidence_sources") or ()) == {"conversation"}
             and (previous.get("scenario_results") or {}).get("annual_net_rent_threshold_aed")
             and not _WAIT_SPAN.search(remaining))
    if (not inputs and not reuse) or re.search(r"\b(?:all[- ]in|including fees)\b", question, re.I) or "%" in remaining:
        return None
    if portfolio and not edit and decision.get("budget_op") not in (None, "set"):
        return None
    if portfolio and edit and "total_budget" in inputs:
        base = (previous.get("strategy_inputs") or {}).get("total_budget")
        total = _portfolio_budget(question.casefold(), decision, inputs["total_budget"],
                                  Decimal(base) if base is not None else None)
        if total is None:
            return None
        inputs["total_budget"] = total
    if portfolio and not edit and "alternative_count" not in inputs:
        # Older plans quote only the multi-home option. Ground the other side in the residual text.
        from app.answers.intent_route import _BED_NAMED
        alternative = _portfolio_option(remaining, 1)
        if not alternative:
            return None
        options["alternative_count"] = alternative
        remaining = re.sub(r"\b1\b", "one", _BED_NAMED.sub(" ", remaining))
    elif portfolio:
        from app.answers.intent_route import parse_bedrooms
        if parse_bedrooms(remaining):
            # An unbound category could otherwise turn into a default example.
            return None
    if re.search(r"\d", remaining):
        return None
    durations = (_WAIT_FIELDS | _WAIT_CHANGES | {"vacancy_months", "mortgage_years"}) & inputs.keys()
    if len(durations) > 1 or (decision.get("months") or decision.get("timing")) and not durations:
        return None
    if {"reserve_pct", "reserve_aed"} <= inputs.keys():
        return None
    if edit:
        saved = {k: Decimal(v) for k, v in previous["strategy_inputs"].items()}
        for field in _WAIT_CHANGES & inputs.keys():
            base = saved.get("wait_months") or saved.get("wait_years", 0) * 12
            delta = inputs.pop(field) * (12 if field.endswith("years") else 1)
            total = base + delta if field.startswith("add_") else base - delta
            if not base or total <= 0:
                return None
            inputs["wait_months"] = total.to_integral_value() if total == int(total) else total
        for a, b in (("reserve_pct", "reserve_aed"), ("wait_months", "wait_years")):
            if a in inputs or b in inputs:
                saved.pop(a, None)
                saved.pop(b, None)
        inputs = {**saved, **inputs}
    if not required <= inputs.keys():
        return None
    if portfolio:
        if max(inputs["unit_count"], inputs.get("alternative_count", 1)) < 2:
            return None
        for key in _PORTFOLIO_COUNTS:
            option = options.setdefault(key, {"property_type": "apartment", "beds": None})
            if option["property_type"] == "apartment" and option["beds"] is None:
                option["beds"] = 0 if inputs.get(key, 1) > 1 else 1
                option["illustrative"] = True
        if (decision.get("beds") is not None and decision["beds"] not in {o["beds"] for o in options.values()}
                or decision.get("home_type") not in {None, "any", *(o["property_type"] for o in options.values())}):
            return None
        inputs["portfolio_options"] = options
    return inputs


def portfolio_scope(question, plan, previous):
    """Resolve a fully restated pair before a stale continuation can inherit assumptions."""
    if (plan.get("calculation") != "portfolio_split" or plan.get("requested_action") != "calculate"
            or plan.get("task_relation") not in {"new", "continue", "switch"}
            or plan.get("budget_op") not in (None, "set")
            or plan.get("scope") == "continue" or plan.get("result_mode") == "reuse"):
        return plan
    operands = plan.get("operands") or []
    quotes = {o["field"]: o.get("basis") for o in operands if o.get("field") in _PORTFOLIO_COUNTS}
    if len(quotes) != 2 or not any(o.get("field") == "total_budget" for o in operands):
        return plan
    fresh = {**plan, "task_relation": "new"}
    checked = _scenario_inputs(question, fresh)
    if not checked:
        return plan
    old = (previous or {}).get("portfolio_options") or {}
    def subjects(options):
        return {(o.get("property_type"), o.get("beds")) for o in options.values()}
    if (plan.get("task_relation") == "continue" and plan.get("scope") != "fresh"
            and old and subjects(checked["portfolio_options"]) == subjects(old)):
        return plan
    # The planner may call the multi-home side primary regardless of mention order.
    first, second = (question.casefold().index(quotes[key].strip().casefold()) for key in _PORTFOLIO_COUNTS)
    if first > second:
        swapped = dict(zip(_PORTFOLIO_COUNTS, reversed(_PORTFOLIO_COUNTS)))
        fresh["operands"] = [{**op, "field": swapped.get(op["field"], op["field"])} for op in operands]
    return fresh


def _portfolio_label(row):
    units, beds = row["units_modelled"], row["beds"]
    home = row.get("property_type", "apartment")
    label = "studio" if beds == 0 else f"{beds}-bedroom {home}" if beds is not None else home
    quantity = _DURATION_WORDS[units] if units < len(_DURATION_WORDS) else str(units)
    return f"{quantity} {label}{'s' if units != 1 else ''}"


def _vacancy_comparison(examples, months):
    """Apply the same annual vacancy to each modelled home before expenses."""
    rows = []
    for example in examples:
        amount = Decimal(str(example["annual_rent"])) * example["units_modelled"]
        rows.append((example, amount, amount * (12 - months) / 12))
    if not rows:
        return VerifiedCalculation("I couldn’t verify annual rent for either option. I need the annual rent "
                                   "per home to estimate income after vacancy.")
    lines = [f"With **{months:g} months vacant per home each year**, each home earns rent for "
             f"{12 - months:g} months, assuming a constant monthly rent.", ""]
    for row, annual, collected in rows:
        label = _portfolio_label(row)
        lines.append(f"- **{label} ({row['project']})** — {_aed(annual)} × {12 - months:g}/12 "
                     f"= **{_aed(collected)} per year** before expenses.")
    if len(rows) == 2:
        difference = rows[0][2] - rows[1][2]
        if difference:
            leader = _portfolio_label(rows[0 if difference > 0 else 1][0]).capitalize()
            lines.insert(0, f"**{leader}** would collect **{_aed(abs(difference))} more per year** "
                         "after vacancy. Higher running costs could erase that advantage.\n")
            if round(rows[0][2], 2) - round(rows[1][2], 2) != round(difference, 2):
                lines.append("\nThe difference uses unrounded rents.")
        else:
            lines.insert(0, "Both options collect the same rent under this assumption.\n")
    else:
        lines.insert(0, "I could verify rent for only one option, so I can’t rank them.\n")
    if months < 12:
        lines.append("\nMultiple homes can spread vacancy risk if they’re empty at different times. "
                     "One home is simpler to manage.")
    lines.append("\nThese examples use median registered annual rents over 24 months and median sale prices "
                 "over 12 months. They don’t confirm availability, premium quality or future rent.")
    return VerifiedCalculation("\n".join(lines))


def _strategy_example(values, options, *, results=None, prior_examples=None):
    """Illustrate a split with bedroom-matched historical medians, never live offers."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from app.answers.intent_turns import _verified_recommendation_pool
    from app.database import postgres
    from app.retrieval.evidence_capture import capture_evidence, record_evidence

    budget, count = values["total_budget"], int(values["unit_count"])
    cap = budget / count
    if results is not None:
        results["equal_split_cap_aed"] = str(cap)
    if prior_examples and results is not None:
        results["historical_examples"] = prior_examples
        record_evidence("portfolio_examples", prior_examples)
        return _vacancy_comparison(prior_examples["projects"], values["vacancy_months"])
    limits = []
    ceilings = {}
    for key in _PORTFOLIO_COUNTS:
        units = int(values.get(key, 1))
        label = _portfolio_label({**options[key], "units_modelled": units})
        ceilings[key] = budget / units
        limits.append(f"**{_aed(ceilings[key])} per home** for {label}")
    lines = [f"Before fees, **{_aed(budget)}** allows about " + " or ".join(limits) + "."]
    if any(o.get("illustrative") for o in options.values()):
        lines.append("Where bedroom counts weren’t specified, the home sizes shown are examples.")

    def lookup(key):
        option = options[key]
        kind = option["property_type"]
        return _verified_recommendation_pool(
            {"property_type": kind, "property_types": [kind], "bedrooms": option["beds"], "match_rental_type": True,
             "max_price": int(ceilings[key]), "ready_only": True},
            limit=8, skip_names=None, sort="priciest")

    def isolated_lookup(key):
        # A copied context alone would still share its mutable receipt list.
        with capture_evidence() as receipts:
            return lookup(key), receipts

    # Avoid parallel reads on cold starts, busy pools and overlapping sale cohorts.
    pool = postgres._pool
    stats = pool.get_stats() if pool is not None else {}
    spare = stats.get("pool_available", 0) + stats.get("pool_max", 0) - stats.get("pool_size", 0)
    batches = {}
    cohorts = {(options[k]["property_type"], options[k]["beds"]) for k in _PORTFOLIO_COUNTS}
    if spare >= 2 and not stats.get("requests_waiting") and len(cohorts) == 2:
        with ThreadPoolExecutor(max_workers=2) as workers:
            batches = {key: workers.submit(copy_context().run, isolated_lookup, key)
                       for key in _PORTFOLIO_COUNTS}
    examples = []
    for key in _PORTFOLIO_COUNTS:
        option = options[key]
        beds, kind = option["beds"], option["property_type"]
        units = int(values.get(key, 1))
        ceiling = ceilings[key]
        label = _portfolio_label({**option, "units_modelled": units})
        if batches:
            rows, receipts = batches[key].result()
            for receipt in receipts:
                record_evidence(receipt["source"], receipt["data"])
        else:
            rows = lookup(key)
        row = next((r for r in rows if r.get("median_rent_aed") and r.get("rent_contracts")
                    and r.get("location_key") and r.get("sales_count") and r.get("name")
                    and 0 < r["price"] <= ceiling
                    and not (option.get("illustrative") and units == 1
                             and r["price"] <= budget / max(count, values.get("alternative_count", 1)))), None)
        if not row:
            lines.append(f"**{label}** — I couldn’t verify both a sale price and annual rent within this budget.")
            continue
        price, rent = Decimal(str(row["price"])), Decimal(str(row["median_rent_aed"]))
        examples.append({"project": row["name"], "key": row["location_key"], "beds": beds, "property_type": kind,
                         "units_modelled": units, "median_price": row["price"], "annual_rent": row["median_rent_aed"],
                         "sales": row["sales_count"], "lease_rows": row["rent_contracts"]})
        totals = (f"\n- **Combined for {units} homes** — {_aed(price * units)} to buy and "
                  f"**{_aed(rent * units)}** in annual rent before expenses." if units > 1 else "")
        yield_pct = row.get("gross_yield_pct")
        yield_text = f" ({float(yield_pct):.2f}% gross yield)" if yield_pct else ""
        lines.append(f"**{row['name']}** ({label})\n"
                     f"- Median sale price per home — **{_aed(price)}**\n"
                     f"- Median annual rent per home — **{_aed(rent)}**{yield_text}{totals}")
    if examples:
        if results is not None:
            results["historical_examples"] = json.loads(json.dumps(
                {"sales_months": 12, "rental_months": 24, "projects": examples}, default=str))
        record_evidence("portfolio_examples", {"sales_months": 12, "rental_months": 24, "projects": examples})
        lines.append("These examples use recorded sales over 12 months and registered annual rents over 24 months. "
                     "The medians are historical midpoints. They don’t confirm unit size or availability. "
                     "Check current asking prices and floor plans.")
    if "vacancy_months" in values:
        answer = _vacancy_comparison(examples, values["vacancy_months"])
        if examples:
            purchase = [f"- **{row['project']}** — {_aed(row['median_price'])} per home, "
                        f"{_aed(Decimal(str(row['median_price'])) * row['units_modelled'])} in total."
                        for row in examples]
            answer = VerifiedCalculation(f"{answer}\n\n**Purchase prices before fees**\n" + "\n".join(purchase))
        return answer
    if len(examples) < 2:
        lines.insert(0, "I couldn’t verify both price and rent for each option, so I can’t say which earns more.")
    else:
        first, second = (Decimal(str(row["annual_rent"])) * row["units_modelled"] for row in examples)
        difference = first - second
        if difference:
            leader = _portfolio_label(examples[0 if difference > 0 else 1]).capitalize()
            lines.insert(0, f"**{leader}** would bring in **{_aed(abs(difference))} more per year** "
                         "before costs in these examples. Extra vacancy or running costs of that amount "
                         "would erase the income advantage.")
        else:
            lines.insert(0, "Gross annual rent is equal in these examples. Running costs could decide which pays more.")
    lines.append("**Trade-off**\n- If one home sits empty, the others can still earn rent. "
                 "Managing more homes also means more tenants and maintenance."
                 "\n- Compare what you keep after vacancy, maintenance "
                 "and service charges against the full purchase cost including fees.")
    return VerifiedCalculation("\n\n".join(lines))


def _financed_purchase(values, results, price, deposit, balance):
    """Use only an established cash allocation and explicit fixed-payment assumptions."""
    if (not _LOAN_TERMS <= values.keys() or "deposit_pct" not in values
            or not {"reserve_pct", "reserve_aed"} & values.keys()
            or (_OPERATING_INPUTS & values.keys() and not _OPERATING_INPUTS <= values.keys())):
        return None
    rate, years = values["mortgage_rate_pct"], int(values["mortgage_years"])
    payment = round(pmt(rate / 1200, years * 12, balance), 2)
    results["monthly_payment_aed"] = str(payment)
    loan = (f"- **Loan amount** — {_aed(price)} price − {_aed(deposit)} down = **{_aed(balance)}**, "
            "assuming you borrow the full balance.\n"
            f"- **Loan terms** — {rate:g}% fixed annual interest over {years} years. "
            + ("Each monthly payment covers principal and interest." if rate else
               "Every payment reduces the loan balance."))
    if "annual_rent" not in values:
        return VerifiedCalculation(
            f"Your estimated monthly mortgage payment is **{_aed(payment)}**.\n\n{loan}\n\n"
            "This excludes fees and insurance. Loan approval and actual terms still need confirmation.")
    rent, costs = values["annual_rent"], values["annual_expenses"]
    available = round((rent - costs) / 12, 2)
    flow = available - payment
    results.update(monthly_before_debt_aed=str(available), monthly_cash_flow_aed=str(flow))
    conclusion = ("Yes. After expenses and the mortgage, your average monthly surplus is" if flow > 0 else
                  "No. After expenses, your average monthly shortfall is" if flow < 0 else
                  "Rent just covers expenses and the mortgage. Monthly cash flow is")
    implication = ("If lost rent or extra costs exceed that surplus, you’ll need to cover the difference."
                   if flow > 0 else "You’d need to cover the shortfall from other income or savings."
                   if flow < 0 else "There’s no cushion for vacancy or unexpected costs.")
    return VerifiedCalculation(
        f"{conclusion} **{_aed(abs(flow))}**. {implication}\n\n"
        f"- **Before the mortgage:** ({_aed(rent)} annual rent − {_aed(costs)} annual expenses) ÷ 12 "
        f"= {_aed(available)} per month.\n"
        f"- **After the mortgage:** {_aed(available)} − {_aed(payment)} = **{_aed(flow)} per month**.\n\n"
        f"{loan}\n\nThis estimate includes only the expenses you supplied. "
        "Fees, insurance or lost rent would reduce cash flow if you haven’t included them.")


def _portfolio_budget_summary(previous, values, results, operand):
    """Put the verified budget transition in the same evidence the judge checks."""
    before = Decimal(previous["strategy_inputs"]["total_budget"])
    after = values["total_budget"]
    stated = Decimal(str(operand["value"]))
    if after == stated:
        line = f"Your revised budget is **{_aed(after)}** before fees (previously {_aed(before)})."
    else:
        sign = "+" if after > before else "−"
        line = f"**Revised budget:** {_aed(before)} {sign} {_aed(stated)} = **{_aed(after)}** before fees."

    # Compare income leaders only for the same two options and vacancy assumption.
    prior = ((previous.get("scenario_results") or {}).get("historical_examples") or {}).get("projects", [])
    current = (results.get("historical_examples") or {}).get("projects", [])
    if (len(prior) == len(current) == 2 and not values.get("vacancy_months")
            and not Decimal(previous["strategy_inputs"].get("vacancy_months", "0"))
            and [_portfolio_label(row) for row in prior] == [_portfolio_label(row) for row in current]):
        def lead(rows):
            a, b = (Decimal(str(row["annual_rent"])) * row["units_modelled"] for row in rows)
            return (a > b) - (a < b)
        old, new = lead(prior), lead(current)
        if old and new:
            change = "changes" if old != new else "stays the same"
            line += f" The higher-rent option {change} in these examples."
    return line


def strategy_comparison(question, decision, previous=None, *, update=None):
    values = _scenario_inputs(question, decision, previous)
    if not values:
        return None
    results = {}
    def save():
        if update is not None:
            update.update(kind=decision["calculation"], strategy_inputs={k: str(v) for k, v in values.items()},
                          scenario_results=results)

    if "unit_count" in values:
        prior_examples = None
        if (decision.get("task_relation") == "continue" and "vacancy_months" in values
                and {op["field"] for op in decision["operands"]} == {"vacancy_months"}):
            prior_examples = (previous.get("scenario_results") or {}).get("historical_examples")
        options = values.pop("portfolio_options")
        answer = _strategy_example(values, options, results=results, prior_examples=prior_examples)
        if decision.get("task_relation") == "continue":
            budget = next((op for op in decision["operands"] if op["field"] == "total_budget"), None)
            if budget and previous["strategy_inputs"].get("total_budget") is not None:
                summary = _portfolio_budget_summary(previous, values, results, budget)
                answer = VerifiedCalculation(f"{summary}\n\n{answer}")
        save()
        if update is not None:
            update["portfolio_options"] = options
        return answer
    if "available_cash" in values:
        cash = values["available_cash"]
        reserve_pct = values.get("reserve_pct", Decimal(20))
        rate = values.get("deposit_pct", Decimal(20))
        reserve = values.get("reserve_aed", cash * reserve_pct / 100)
        if reserve >= cash:
            return None
        reserve_label = _aed(reserve) if "reserve_aed" in values else f"{reserve_pct:g}% of your cash"
        deposit = cash - reserve
        price = deposit * 100 / rate
        balance = price - deposit
        results.update(illustrative_price_aed=str(price), initial_payment_aed=str(deposit),
                       remaining_balance_aed=str(balance), reserve_aed=str(reserve))
        if "deposit_pct" not in values:
            results["assumed_deposit_pct"] = str(rate)
        if not {"reserve_pct", "reserve_aed"} & values.keys():
            results["assumed_reserve_pct"] = str(reserve_pct)
        if (_LOAN_TERMS | _OPERATING_INPUTS) & values.keys():
            if re.search(r"\b(?:interest[- ]only|floating|variable|rate reset|monthly interest|vacancy|vacant)\b", question, re.I):
                return None
            answer = _financed_purchase(values, results, price, deposit, balance)
            if answer is not None:
                save()
            return answer
        save()
        lead = (f"Your down payment would support a price of **{_aed(price)}** before purchase fees."
                if "deposit_pct" in values else
                "A ready home can earn rent sooner. With off-plan, make sure you can cover instalments "
                "before rent starts, even if handover is delayed.")
        if (decision.get("requested_metric") == "affordable_purchase_price" and "deposit_pct" in values
                and {"reserve_pct", "reserve_aed"} & values.keys()):
            return VerifiedCalculation(
                f"{lead}\n\n"
                f"- **Down payment** — {_aed(cash)} cash − {_aed(reserve)} reserve = **{_aed(deposit)}**.\n"
                f"- **Property price** — {_aed(deposit)} ÷ {rate:g}% = **{_aed(price)}**.\n"
                f"- **Balance to finance** — {_aed(price)} − {_aed(deposit)} = **{_aed(balance)}**.\n\n"
                "This assumes the bank approves the balance. If fees come from the same cash, "
                "your purchase budget will be lower.")
        return VerifiedCalculation(
            f"{lead}\n\n**Illustration only** — both options use the same price and initial payment. "
            f"This assumes you set aside {reserve_label} and pay {rate:g}% upfront.\n\n"
            f"- **Available deposit** — {_aed(cash)} cash − {_aed(reserve)} reserve = **{_aed(deposit)}**.\n"
            f"- **Property price** — {_aed(deposit)} ÷ {rate:g}% = **{_aed(price)}**.\n"
            f"- **Ready home** — financing the balance would require a **{_aed(balance)}** loan. "
            "Check approval and monthly repayments before counting on rent.\n"
            f"- **Off-plan** — you’d still owe **{_aed(balance)}**. Check each payment date against "
            "your savings and income, allowing for delays.\n\n"
            "Confirm purchase fees and actual lender or developer terms before committing.")
    ready, future = values["ready_price"], values["alternative_price"]
    gap = ready - future
    results["ready_minus_off_plan_aed"] = str(gap)
    if gap <= 0:
        save()
        return VerifiedCalculation(
            ("Both purchase prices are equal." if not gap else f"The ready home costs **{_aed(-gap)} less**.")
            + " There is no ready-price premium to recover. If the homes and other costs are comparable, "
            "the ready home offers the opportunity to earn rent sooner. Check fees, condition and payment timing.")
    wait = values.get("wait_months") or values.get("wait_years", 0) * 12
    if wait:
        results.update(duration_months=str(wait), annual_net_rent_threshold_aed=str(gap * 12 / wait),
                       monthly_net_rent_threshold_aed=str(gap / wait))
    save()
    if wait:
        change = next((op for op in decision.get("operands") or () if op["field"] in _WAIT_CHANGES), None)
        timing = ""
        if change:
            old = previous["strategy_inputs"]
            base = Decimal(old["wait_months"]) if "wait_months" in old else Decimal(old["wait_years"]) * 12
            sign = "+" if wait > base else "−"
            timing = f"- **Updated wait:** {base:g} {sign} {abs(wait - base):g} = {wait:g} months.\n"
        return VerifiedCalculation(
            f"Over **{wait:g} months**, the ready home needs **{_aed(gap * 12 / wait)} per year** in net rent "
            f"to cover its higher price.\n\n{timing}- **Price gap:** {_aed(ready)} − {_aed(future)} = {_aed(gap)}.\n"
            f"- **Monthly break-even rent:** {_aed(gap)} ÷ {wait:g} = about **{_aed(gap / wait)}** "
            "after vacancy and operating costs.\n\n"
            "If you keep more than that each month on average, the ready home comes out ahead on price "
            "and rent alone. Below that amount, the lower off-plan price saves you more than the rent you’d collect.\n\n"
            "This assumes no off-plan rent during the wait. Financing, fees, payment timing and resale values "
            "could change the result.")
    return VerifiedCalculation(
        f"**Off-plan costs {_aed(gap)} less** ({_aed(ready)} − {_aed(future)}). The ready home can offset "
        "that difference if it earns enough net rent before the other home is available.\n\n"
        "**Break-even examples** assuming no off-plan rent before handover and immediate leasing of the ready home:\n\n"
        + "\n".join(f"- With a {years}-year wait, the ready home needs about **{_aed(gap / years)} a year** "
                    f"in net rent ({_aed(gap)} ÷ {years})." for years in (2, 3))
        + "\n\nAbove that threshold the ready home leads on purchase cost less rent. Below it, off-plan retains "
        "a cost advantage. Deduct vacancy, service charges and upkeep from rent. This ignores financing, fees, "
        "payment timing and differences in resale value. What handover date and annual net rent do you expect?")


def verify_buyer_calculation(question, decision):
    """Calculate from source-checked operands and reject incomplete or incompatible inputs."""
    calculation = decision.get("calculation")
    if calculation == "equal_exit_cost" and not re.search(r"\b(?:equal|same|identical)\s+exit", question, re.I):
        return None
    if calculation == "cash_vs_financed" and not re.search(r"\binterest[- ]only\b", question, re.I):
        return None
    required = {
        "equal_exit_cost": ("ready_price", "alternative_price", "ready_income", "alternative_income", "years"),
        "cash_vs_financed": ("purchase_price", "acquisition_fees", "principal", "annual_noi", "rate_pct"),
        "service_charge_cap": ("annual_cap", "area_sqft"),
    }.get(decision.get("calculation"))
    if required is None:
        return None
    observed = {}
    for operand in decision.get("operands") or []:
        field, basis, value = (operand.get(key) for key in ("field", "basis", "value"))
        if field not in required or field in observed or not isinstance(basis, str) or not basis.strip() or basis.casefold() not in question.casefold():
            continue
        if field == "annual_cap":
            occurrences = list(re.finditer(re.escape(basis), question, re.I))
            annual_basis = any(re.search(
                r"\b(?:annual(?:ly)?|per year|a year|yearly)\b",
                re.split(r"[!?;\n.]([^\d]|$)", question[match.end():match.end() + 32], maxsplit=1)[0] + " " + basis,
                re.I,
            ) for match in occurrences)
            if not annual_basis:
                continue
        parsed = _operand_value(field, basis)
        if parsed is not None and type(value) in {int, float} and math.isfinite(value) and parsed == Decimal(str(value)):
            observed[field] = parsed
    if set(observed) != set(required):
        if calculation == "service_charge_cap":
            return "What is your annual service-charge cap and the unit’s chargeable area in square feet?"
        independently_parsed = _direct_buyer_operands(question, decision["calculation"])
        if independently_parsed is None:
            return "I couldn’t verify all the inputs for that comparison. Please confirm the purchase prices, annual cash flows and any financing terms."
        observed = dict(zip(required, independently_parsed))
    if calculation == "service_charge_cap":
        annual, area = (observed[key] for key in required)
        if area <= 0 or annual < 0:
            return "Please confirm the annual service-charge cap and a positive chargeable area."
        return _service_charge_cap(annual, area)
    a, b, c, d, e = (observed[key] for key in required)
    if decision["calculation"] == "equal_exit_cost":
        if min(a, b, e) <= 0:
            return "Please confirm the positive purchase prices and comparison period."
        ready, alternative = a - c * e, b - d * e
        difference = alternative - ready
        comparison = ("Both options have the same net cost." if not difference else
                      f"The {'ready' if difference > 0 else 'alternative'} option is ahead by **{_aed(abs(difference))}**.")
        return VerifiedCalculation(f"Over {int(e)} years at equal exit prices, the ready option’s net cost is **{_aed(ready)}** "
                f"and the alternative’s is **{_aed(alternative)}**, after the stated net income. {comparison}")

    purchase, fees, loan, noi, rate = a, b, c, d, e
    cash, equity = purchase + fees, purchase + fees - loan
    if min(purchase, loan, cash, equity) <= 0 or fees < 0 or rate < 0:
        return "Please confirm the purchase price, acquisition fees, loan amount and interest rate."
    interest = loan * rate / 100
    cash_yield, financed_yield = noi / cash, (noi - interest) / equity
    crossover = (noi - cash_yield * equity) / loan
    return VerifiedCalculation(
        f"Using the same fees for both options, the **all-cash yield is {cash_yield:.2%}**, "
        f"the **financed cash-on-cash yield is {financed_yield:.2%}**, and the "
        f"**break-even borrowing rate is {crossover:.2%}**.\n\n"
        f"- Cash invested without a loan is {_aed(cash)}.\n"
        f"- Cash invested with the loan is {_aed(equity)} and annual interest is {_aed(interest)}.\n"
        "- Acquisition fees are part of the cash invested. Annual interest affects the financed cash flow."
    )


def _one_amount(text, pattern):
    values = {_amount(match) for match in re.finditer(pattern, text, re.I)}
    return next(iter(values)) if len(values) == 1 else None


def _direct_buyer_operands(question, calculation):
    """Use only unambiguous money amounts attached to distinct roles in a complete request."""
    if calculation == "equal_exit_cost":
        if not re.search(r"\b(?:equal|same|identical)\s+exit prices?\b", question, re.I):
            return None
        groups = re.split(r"\boff[- ]plan\b|\b(?:or|versus)\s+(?:an?\s+)?(?:alternative|second option)\b", question,
                          maxsplit=1, flags=re.I)
        if len(groups) != 2 or not re.search(r"\bready\b", groups[0], re.I):
            return None
        ready, alternative = groups
        price = r"\b(?:costs?|for|priced at)\s+" + _MONEY
        income = r"\b(?:earns?|nets?|returns?|income (?:of|is))\s+" + _MONEY
        values = (_one_amount(ready, price), _one_amount(alternative, price), _one_amount(ready, income),
                  Decimal(0) if re.search(r"\b(?:earns? nothing|no (?:rent|income))\b", alternative, re.I) else _one_amount(alternative, income),
                  _operand_value("years", alternative))
    else:
        if not re.search(r"\binterest[- ]only\b", question, re.I):
            return None
        loan = _one_amount(question, r"\b(?:loan\s+of|borrow)\s+" + _MONEY)
        if loan is None:
            loan = _one_amount(question, _MONEY + r"\s+(?:interest[- ]only\b|loan\b)")
        values = (
            _one_amount(question, r"\b(?:purchase price(?:\s+is)?|buy for|pay)\s+" + _MONEY),
            _one_amount(question, r"\b(?:acquisition fees|purchase fees|fees)\s+(?:are\s+)?" + _MONEY),
            loan,
            _one_amount(question, r"\b(?:noi|net operating income)\s+(?:is\s+)?" + _MONEY),
            _operand_value("rate_pct", question) if len(re.findall(_PERCENT, question)) == 1 else None,
        )
    return values if all(value is not None for value in values) else None


_DEPOSIT_EDIT = re.compile(
    r"\b(?:increase|raise|lower|reduce|cut|change|set|make|adjust)\b[^.?!]{0,25}"
    r"\b(?:deposit|down[ -]payment)\s+(?:to\s+)?" + _PERCENT,
    re.I,
)


def _purchase_cash(question, recent_questions):
    edit = _DEPOSIT_EDIT.search(question)
    original = question
    previous_edits = []
    if edit:
        for prior in recent_questions:
            previous_edit = _DEPOSIT_EDIT.search(prior)
            if not previous_edit:
                original = prior
                break
            previous_edits.append(previous_edit[1])
    purchase = re.search(_MONEY + r"\s+(?:purchase|property)\b", original, re.I)
    other = re.search(_MONEY + r"\s+(?:in\s+)?other\s+(?:closing\s+)?fees\b", original, re.I)
    fees = re.search(
        _PERCENT + r"\s+(?:down payment|deposit),\s*" + _PERCENT + r"\s+(?:transfer|DLD)(?:\s+fee)?"
        r",\s*" + _PERCENT + r"\s+brokerage\s+(?:plus|\+)\s*" + _PERCENT + r"\s+VAT\s+on\s+(?:the\s+)?brokerage\b",
        original, re.I,
    )
    if not (purchase and other and fees):
        return None
    price = _amount(purchase)
    deposit_rate, transfer_rate, brokerage_rate, vat_rate = (Decimal(raw) / 100 for raw in fees.groups())
    change_note = ""
    if edit:
        previous_rate = Decimal(previous_edits[0]) / 100 if previous_edits else deposit_rate
        deposit_rate = Decimal(edit[1]) / 100
        if not 0 <= deposit_rate <= 1:
            return None
        change = price * (deposit_rate - previous_rate)
        if change:
            change_note = f" That is {_aed(abs(change))} {'more' if change > 0 else 'less'} than before."
    deposit, transfer, brokerage = (price * rate for rate in (deposit_rate, transfer_rate, brokerage_rate))
    vat, other_fees = brokerage * vat_rate, _amount(other)
    breakdown = [
        ("Deposit", deposit), ("Transfer fee", transfer), ("Brokerage", brokerage),
        ("VAT on brokerage", vat), ("Other fees", other_fees),
    ]
    total = sum(value for _, value in breakdown)
    return f"**Cash required at closing: {_aed(total)}.**{change_note}\n\n" + "\n".join(
        f"- {label}: {_aed(value)}" for label, value in breakdown
    ) + "\n\nThis uses the fees and deposit you specified."


_LOAN = re.compile(
    r"\b(?:borrow(?:ing)?|loan\s+of|mortgage\s+of)\s+" + _MONEY + r"\s+at\s+" + _PERCENT
    + r"\s+(?:for|over)\s+(\d{1,2})\s+years?\b", re.I,
)
_RATE_EDIT = re.compile(
    r"(?:how (?:does|would) (?:it|the (?:monthly )?payment) change (?:at|with)|"
    r"what (?:if|about))\s+" + _PERCENT
    + r"[.?! ]+(?:keep|use)\s+(?:the\s+)?(?:same\s+)?(?:loan\s+)?(?:amount|principal)\s+and\s+(?:the\s+)?term[.?! ]*",
    re.I,
)
_OFFPLAN_PAYMENTS = re.compile(
    r"\boff[- ]plan\s+([^,?.]+?)\s+costs\s+" + _MONEY
    + r"\s*,\s*half\s+now\s+and\s+half\s+at\s+handover"
    r"(?:\s+in\s+([a-z\d]+\s+(?:months?|years?)))?\b", re.I,
)
_PORTFOLIO = re.compile(
    r"\b(one|\d+)\s+" + _MONEY + r"\s+(?:units?|flats?|apartments?|homes?)\s+nets?\s+" + _MONEY
    + r"(?:\s+(?:annually|per year))?,?\s+or\s+(two|three|four|five|\d+)\s+" + _MONEY + r"\s+(?:units?|flats?|apartments?|homes?)\s+net\s+" + _MONEY
    + r"\s+each\b.*?\b(?:closing costs?|acquisition fees?)\s+(?:are|of)\s+" + _PERCENT + r"\s+(?:plus|\+)\s*"
    + _MONEY + r"\s+per\s+unit\b", re.I,
)
_VACANCY_COST = re.compile(
    r"\b(?:one|1)\s+vacant\s+unit\s+(?:and|with)\s+" + _MONEY
    + r"\s+(?:(?:in|of)\s+)?(?:unavoidable|fixed|carrying|ongoing)\s+costs\b", re.I,
)
_VACANCY_COST_EDIT = re.compile(
    r"\b(?:add|include|allow for)\s+" + _MONEY
    + r"\s*(?:(?:in|of)\s+)?(?:unavoidable|fixed|carrying|ongoing)\s+costs?\s+(?:on|for)\s+the\s+vacant\s+unit\b",
    re.I,
)
_AREA_PRICE = re.compile(
    r"\bbrochure\s+(?:says|lists|shows)\s+([\d,]+(?:\.\d+)?)\s*sq\.?\s*ft\b"
    r".*?\blisting\s+(?:says|lists|shows)\s+([\d,]+(?:\.\d+)?)(?:\s*sq\.?\s*ft)?(?=[ ,.;?!])"
    r".*?\bat\s+" + _MONEY, re.I,
)
_AREA_PRICE_REQUEST = re.compile(
    r"\b(?:price[\s-]+per[\s-]+(?:square[\s-]+)?(?:foot|sq\.?\s*ft)|price/sq\.?\s*ft|psf)\b", re.I,
)


def _amortization(question, prior_question):
    edit = _RATE_EDIT.fullmatch(question.strip())
    original = prior_question if edit else question
    if not re.search(r"\bmonthly\b", original, re.I) or re.search(r"interest[- ]only", original, re.I):
        return None
    loan = _LOAN.search(original)
    if not loan:
        return None
    principal = _amount(loan)
    annual_rate, years = float(loan[3]), int(loan[4])
    new_rate = float(edit[1]) if edit else annual_rate
    if not (0 < years <= 50 and 0 <= new_rate <= 100 and 0 <= annual_rate <= 100 and principal > 0):
        return None
    payment = pmt(new_rate / 1200, years * 12, float(principal))
    result = (
        f"At **{new_rate:g}%** over **{years} years**, a **{_aed(principal)}** loan has a "
        f"monthly principal-and-interest payment of **{_aed(payment)}**."
    )
    if edit:
        previous = pmt(annual_rate / 1200, years * 12, float(principal))
        change = payment - previous
        if abs(change) >= 0.005:
            direction = "more" if change > 0 else "less"
            result += f" That is **{_aed(abs(change))} {direction} per month** than at {annual_rate:g}%."
    return result + " This assumes a constant interest rate and excludes other fees."


_LOAN_WORD = re.compile(r"\b(?:loan|mortgage|borrow\w*|financ\w*|amortiz\w*|reducing balance|total interest)\b", re.I)
# "AED 1.2m" / "AED 950,000", or a bare "1m loan".
_LOAN_AMOUNT = re.compile(r"\bAED\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(million|thousand|m|k)\b)?|\b(\d[\d,]*(?:\.\d+)?)\s*(million|m)\b", re.I)
_TERM = re.compile(r"\b(\d{1,2})\s+years?\b", re.I)
_RATE_CHANGE = re.compile(r"\bfrom\s+" + _PERCENT + r"\s+to\s+" + _PERCENT, re.I)


def _loan_payment(question):
    """Monthly payment, total interest or a rate-reset increase on a reducing-balance loan, all in code.
    Payments are shown to the fils and the increase is taken from the shown payments, so the displayed figures
    subtract exactly."""
    if (not _LOAN_WORD.search(question) or not re.search(r"\bmonthly\b|\bper month\b", question, re.I)
            or re.search(r"interest[- ]only", question, re.I)):
        return None
    amount, term = _LOAN_AMOUNT.search(question), _TERM.findall(question)
    change = _RATE_CHANGE.search(question)
    rates = [float(change[1]), float(change[2])] if change else [float(r) for r in re.findall(_PERCENT, question)]
    if not amount or len(set(term)) != 1 or not 1 <= len(rates) <= 2 or (len(rates) == 2 and not change):
        return None
    principal = _amount(amount, 1) if amount[1] else _amount(amount, 3)
    years = int(term[0])
    if not (0 < years <= 50 and principal > 0 and all(0 <= r <= 100 for r in rates)):
        return None
    shown = [round(pmt(r / 1200, years * 12, float(principal)), 2) for r in rates]
    term_text = f"{years} years" + (" remaining" if re.search(r"\bremaining\b", question, re.I) else "")
    if len(rates) == 1:
        interest = shown[0] * years * 12 - float(principal)
        result = (f"A **{_aed(principal)}** loan at **{rates[0]:g}%** over **{term_text}** (monthly reducing balance) has a "
                  f"monthly payment of **AED {shown[0]:,.2f}**.")
        if re.search(r"\btotal\s+interest\b|\binterest\s+(?:paid|cost)\b", question, re.I):
            result += (f" Over {years * 12} payments you pay **AED {shown[0] * years * 12:,.2f}** in total, of which "
                       f"**AED {interest:,.2f}** is interest.")
    else:
        increase = round(shown[1] - shown[0], 2)
        result = (f"On **{_aed(principal)}** over **{term_text}** (monthly reducing balance), the monthly payment is "
                  f"**AED {shown[0]:,.2f}** at {rates[0]:g}% and **AED {shown[1]:,.2f}** at {rates[1]:g}%: "
                  f"**AED {abs(increase):,.2f} {'more' if increase >= 0 else 'less'} per month** "
                  f"(AED {shown[1]:,.2f} − AED {shown[0]:,.2f}).")
    return result + " This assumes the stated rate stays fixed for the whole term and excludes fees and insurance."


def _ready_vs_offplan(question):
    ready = re.search(
        r"\bready\s+([^,?.]+?)\s+costs\s+" + _MONEY + r"\s*,\s*rent\s+" + _MONEY
        + r"\s*,\s*(?:annual\s+)?(?:operating\s+)?costs\s+" + _MONEY
        + r"\s*,\s*mortgage\s+interest[- ]only\s+" + _MONEY + r"\s+at\s+" + _PERCENT,
        question, re.I,
    )
    offplan = _OFFPLAN_PAYMENTS.search(question)
    if not (ready and offplan):
        return None
    price, rent, costs, loan = (_amount(ready, index) for index in (2, 4, 6, 8))
    if not 0 < loan <= price:
        return None
    interest = loan * Decimal(ready[10]) / 100
    equity = price - loan
    net_income = rent - costs
    offplan_price = _amount(offplan, 2)
    installment = offplan_price / 2
    timing = f", scheduled in {offplan[4]}" if offplan[4] else ""
    return (
        f"- **Ready in {ready[1]}:** {_aed(equity)} equity upfront before fees. Assuming the rent and costs "
        f"are annual, {_aed(rent)} rent minus {_aed(costs)} operating costs gives {_aed(net_income)} "
        f"before financing. After {_aed(interest)} annual interest, cash flow is **{_aed(net_income - interest)} "
        f"per year**. The {_aed(loan)} principal is still owed.\n"
        f"- **Off-plan in {offplan[1]}:** **{_aed(installment)} now** and **{_aed(installment)} at handover**"
        f"{timing}, for **{_aed(offplan_price)} total** before fees. The upfront payment is "
        f"{_aed(abs(installment - equity))} {'higher' if installment >= equity else 'lower'} than the ready equity.\n\n"
        "A handover delay can postpone rental income and tie up your initial payment for longer. "
        "Check the contract's handover trigger and delay remedies, and keep the second instalment available."
    )


def _delay_cash(question, prior):
    if not re.search(r"\bhandover\b.{0,35}\b(?:slip\w*|delay\w*)\b", question, re.I):
        return None
    if not re.search(r"\b(?:bank|lender|financing|mortgage)\b.{0,40}\b(?:not|hasn['’]t|unconfirmed|uncertain)\b", question, re.I):
        return None
    offplan = _OFFPLAN_PAYMENTS.search(prior)
    if offplan:
        place, total, due_rate = offplan[1], _amount(offplan, 2), Decimal("0.5")
    else:
        schedule = re.search(
            r"\b([a-z][a-z -]*?)\s+launch costs\s+" + _MONEY + r",\s*" +
            _PERCENT + r"\s+now and\s+" + _PERCENT + r"\s+at handover\b", prior, re.I,
        )
        if not schedule or Decimal(schedule[4]) + Decimal(schedule[5]) != 100:
            return None
        place = re.sub(r"^(?:a|an|the)\s+", "", schedule[1], flags=re.I)
        total, due_rate = _amount(schedule, 2), Decimal(schedule[5]) / 100
    balance = total * due_rate
    return (
        f"Keep **{_aed(balance)}** available for the {place} handover payment, plus any purchase fees "
        f"and contingency, if you have already paid the first {_aed(total - balance)}. If the first instalment is still "
        f"unpaid, the full **{_aed(total)}** purchase amount remains to be funded.\n\n"
        "Budget for no rent during the delay and do not count on a loan until it is formally committed. "
        "Check whether the signed payment schedule ties the balance to actual handover or to a calendar date."
    )


def _portfolio_yield(question, prior):
    stress = _VACANCY_COST.search(question) or _VACANCY_COST_EDIT.search(question)
    terms = _PORTFOLIO.search(prior if stress else question)
    if not terms or not re.search(r"\b(?:yield|yields|return|vacant|vacancy|empty)\b", question, re.I):
        return None
    counts = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    first, second = (int(s) if s.isdecimal() else counts[s.lower()] for s in (terms[1], terms[6]))
    if first < 1 or second < 2:
        return None
    closing_rate, per_unit_fee = Decimal(terms[11]) / 100, _amount(terms, 12)
    one_cost = first * (_amount(terms, 2) * (1 + closing_rate) + per_unit_fee)
    many_cost = second * (_amount(terms, 7) * (1 + closing_rate) + per_unit_fee)
    if min(one_cost, many_cost) <= 0:
        return None
    one_income, per_unit_income = first * _amount(terms, 4), _amount(terms, 9)
    remaining_income = (second - 1) * per_unit_income
    if stress:
        vacant_costs = _amount(stress)
        stressed_income = remaining_income - vacant_costs
        return (
            f"With one unit vacant, the other {second - 1} contribute {_aed(remaining_income)} a year. "
            f"After {_aed(vacant_costs)} in unavoidable costs on the vacant unit, annual net income is "
            f"**{_aed(stressed_income)}**, or **{stressed_income / many_cost:.2%}** on the "
            f"{_aed(many_cost)} all-in purchase cost."
        )
    return (
        f"- **{first} unit option:** {_aed(one_income)} annual net income on {_aed(one_cost)} all-in, "
        f"for **{one_income / one_cost:.2%}**.\n"
        f"- **{second} unit option:** {_aed(second * per_unit_income)} annual net income on {_aed(many_cost)} "
        f"all-in, for **{second * per_unit_income / many_cost:.2%}**.\n\n"
        f"With one vacant unit, the occupied units produce {_aed(remaining_income)} a year "
        f"(**{remaining_income / many_cost:.2%}**) before subtracting the vacant unit's ongoing costs. "
        f"Final annual net income is {_aed(remaining_income)} less those costs. "
        "I need the vacant unit's annual service charges and other continuing owner expenses to calculate the exact downside yield."
    )


def _area_price_check(question, prior):
    if not _AREA_PRICE_REQUEST.search(question):
        return None
    terms = _AREA_PRICE.search(question)
    if not terms and re.search(r"\b(?:both|each|same offer|negotiat\w*|titl(?:e|ed) (?:plan|area))\b", question, re.I):
        terms = _AREA_PRICE.search(prior)
    if not terms:
        return None
    brochure, listing = (Decimal(s.replace(",", "")) for s in terms.groups()[:2])
    price = _amount(terms, 3)
    if min(brochure, listing, price) <= 0:
        return None
    answer = (
        f"At {_aed(price)}, **{brochure:,} sq ft** from the brochure gives **{_aed(price / brochure)} per sq ft** "
        f"and **{listing:,} sq ft** from the listing gives **{_aed(price / listing)} per sq ft**.\n\n"
        "Quote both figures with their sources in the negotiation. Make any offer conditional on verifying the "
        "registered area and which parts of the unit it includes."
    )
    rent = re.search(r"\b(?:projected|annual)\s+rent\s+(?:is\s+)?" + _MONEY, question, re.I)
    if rent:
        answer += f" With {_aed(_amount(rent))} in annual rent, gross yield is {_amount(rent) / price:.2%} under either area."
    return answer


def visa_cash_check(question, *, full_request=False):
    if not re.search(r"\b(?:visa|residen(?:ce|cy))\b", question, re.I):
        return None
    downside = re.search(r"\b(?:downside|stress test|vacancy risk)\b", question, re.I)
    if full_request and (not downside or re.search(
        r"\b(?:find|list|show|recommend)\b[^.?!]{0,40}\b(?:properties|homes|units|apartments|projects)\b",
        question, re.I,
    )):
        return None
    cash_buy = re.search(r"\bbuy\s+for\s+" + _MONEY + r"\s+(?:in\s+)?cash\b", question, re.I)
    total = re.search(r"\b(?:have|with)\s+" + _MONEY + r"\s+total cash\b", question, re.I)
    reserve = re.search(r"\b(?:keep|need)\s+(?:my\s+)?" + _MONEY + r"\s+(?:in reserve|reserve|liquid)\b", question, re.I)
    if not reserve or not (cash_buy or total):
        return None
    liquid = _amount(reserve)
    price = _amount(cash_buy) if cash_buy else _amount(total) - liquid
    if not 0 < price < 2_000_000:
        return None
    stage = (f"At a purchase price of {_aed(price)}, keep your {_aed(liquid)} cash reserve separate."
             if cash_buy else f"Keeping {_aed(liquid)} liquid leaves **{_aed(price)} before purchase fees**, "
             "so the cash purchase price must be lower once fees are included.")
    reply = (
        f"{stage}\n\n"
        "- **Golden Visa:** This purchase on its own falls below the AED 2 million qualifying property value."
        " Check any other qualifying holdings and your ownership documents with DLD."
        " [DLD investor Golden Visa](https://dubailand.gov.ae/en/eservices/request-for-golden-visa-investor/)\n"
        "- **Rent:** Check the unit’s annual rent, expected vacancy, approved service charges and other owner costs. "
        "Compare annual net income with total acquisition cost, keeping the cash reserve available."
    )
    if downside:
        reply += (
            "\n- **Downside check:** For example, with three empty months and a 10% cut to the quoted rent, "
            "you would collect **67.5% of the quoted annual rent** (9 ÷ 12 × 90%). Subtract the full year’s "
            "service charges, maintenance, and other owner costs. Check whether the cash left after fees still "
            "covers your reserve and any shortfall. The exact AED result needs the unit’s rent and owner costs."
        )
    return reply


_NET_YIELD_COST = re.compile(r"\b(?:costs?|purchase price(?: is| of)?)\s+" + _MONEY + r"\s+(?:plus|\+)\s+" + _MONEY + r"\s+fees\b", re.I)
_RENT_INPUT = re.compile(r"\b(?:gross (?:annual|yearly) )?(?:rent|rental income)(?: at full occupancy)? (?:is|of)\s+" + _MONEY, re.I)
_EXPENSE_INPUT = re.compile(r"\b(?:service charges?|operating costs?|annual expenses?) (?:are|is|of)\s+" + _MONEY, re.I)
_DEBT_INPUT = re.compile(r"\b(?:annual )?debt service (?:is |of )?(?:(?:drops?|rises?|changes?) to )?" + _MONEY, re.I)
_VACANT_MONTHS = re.compile(r"\b(one|two|three|\d+)\s+(?:vacant months?|months? (?:of vacancy|vacant))\b", re.I)
_NOI_BASIS = re.compile(r"\b(?:purchase price|total cost)(?: of| is)?\s+" + _MONEY, re.I)
_TARGET_NOI = re.compile(r"\b(?:same|that) purchase price\b.*?\b(?:noi|net operating income)\b.*?" + _PERCENT, re.I | re.S)


def _return_scenario(question, prior, memory):
    from app.answers.public_language import wants_one_sentence

    scenario = getattr(memory, "finance_scenario", None) or {}
    rent, costs, debt = (_RENT_INPUT.search(question), _EXPENSE_INPUT.search(question), _DEBT_INPUT.search(question))
    purchase = _NET_YIELD_COST.search(question)
    occupancy = bool(re.search(r"\b(?:break even|break-even|required occupancy)\b", question, re.I))
    vacancy = _VACANT_MONTHS.search(question)
    if (purchase and rent and costs and re.search(r"\bnet yield\b", question, re.I)
            and re.search(r"\b(?:annual|yearly|per year)\b", question, re.I)
            and re.search(r"\b(?:ignoring other expenses|only expenses?|no other (?:costs|expenses))\b", question, re.I)
            and not re.search(r"\b(?:monthly|per month)\b", question, re.I)):
        total_cost = _amount(purchase) + _amount(purchase, 3)
        if total_cost <= 0:
            return None
        scenario = {"kind": "net_yield", "cost": total_cost, "rent": _amount(rent), "expenses": _amount(costs)}
        answer = _net_yield_result(scenario, 0, one_sentence=wants_one_sentence(question))
    elif vacancy and scenario.get("kind") == "net_yield" and re.search(r"\b(?:same|updated|keep|recalculate)\b", question, re.I):
        quantity = vacancy[1].lower()
        months = int(quantity) if quantity.isdecimal() else {"one": 1, "two": 2, "three": 3}[quantity]
        if not 0 <= months <= 12:
            return "Choose a vacancy between zero and twelve months for an annual yield calculation."
        answer = _net_yield_result(scenario, months, one_sentence=wants_one_sentence(question))
    elif rent and costs and debt and occupancy and _amount(rent) > 0:
        scenario = {"kind": "occupancy", "rent": _amount(rent), "expenses": _amount(costs), "debt": _amount(debt)}
        answer = _occupancy_result(scenario, one_sentence=wants_one_sentence(question))
    elif debt and scenario.get("kind") == "occupancy" and re.search(r"\b(?:same|instead|keep|recalculate)\b", question, re.I):
        scenario = {**scenario, "debt": _amount(debt)}
        answer = _occupancy_result(scenario, one_sentence=wants_one_sentence(question))
    elif target := _TARGET_NOI.search(question):
        price = scenario.get("purchase_price")
        if price is None and (basis := _NOI_BASIS.search(prior)):
            price = _amount(basis)
        if price is None or not 0 < Decimal(target[1]) <= 100:
            return None
        rate = Decimal(target[1]) / 100
        answer = f"To reach **{rate:.2%}**, the required annual NOI is **{_aed(price * rate)}** ({_aed(price)} × {rate:.2%})."
    else:
        if (basis := _NOI_BASIS.search(question)) and re.search(r"\b(?:NOI|net operating income)\b", question, re.I):
            if hasattr(memory, "finance_scenario"):
                memory.finance_scenario = {"purchase_price": _amount(basis)}
        return None
    if hasattr(memory, "finance_scenario"):
        memory.finance_scenario = scenario
    return answer


def _net_yield_result(scenario, months, *, one_sentence=False):
    rent = scenario["rent"] * (12 - months) / 12
    income = rent - scenario["expenses"]
    basis = scenario["cost"]
    vacancy = f" with {months} vacant {'month' if months == 1 else 'months'}" if months else ""
    if one_sentence:
        return f"Annual net yield{vacancy} is **{income / basis:.2%}**, using {_aed(income)} annual NOI divided by {_aed(basis)} total acquisition cost."
    return (
        f"Annual net yield{vacancy} is **{income / basis:.2%}**.\n\n"
        f"- **Rent collected:** {_aed(rent)} from the stated annual rent of {_aed(scenario['rent'])}, assuming {12 - months} paid months.\n"
        f"- **Annual NOI:** {_aed(rent)} − {_aed(scenario['expenses'])} operating expenses = **{_aed(income)}**.\n"
        f"- **Net yield:** {_aed(income)} ÷ {_aed(basis)} total acquisition cost × 100 = **{income / basis:.2%}**.\n"
        "- **What it means:** The percentage measures annual operating income against what you put into the purchase, before mortgage payments or resale gains."
    )


def _occupancy_result(scenario, *, one_sentence=False):
    amount_needed = scenario["expenses"] + scenario["debt"]
    ratio = amount_needed / scenario["rent"]
    net = scenario["rent"] - amount_needed
    if one_sentence:
        return f"Break-even occupancy is **{ratio:.2%}** and annual cash flow at full occupancy is **{_aed(net)}**."
    return (f"Break-even occupancy is **{ratio:.2%}**. At full occupancy, annual cash flow is **{_aed(net)}**.\n\n"
            f"- **Annual costs to cover:** {_aed(scenario['expenses'])} operating expenses + {_aed(scenario['debt'])} debt service = {_aed(amount_needed)}.\n"
            f"- **Break-even:** {_aed(amount_needed)} ÷ {_aed(scenario['rent'])} rent at full occupancy × 100 = **{ratio:.2%}**.\n"
            + ("- **What it means:** Full occupancy would still leave a cash shortfall at the stated rent." if ratio > 1 else
               "- **What it means:** Below this occupancy, the collected rent falls short of the stated expenses and debt payments."))


def _service_charge_cap(annual, area):
    # Round the quoted rate down so the annual bill stays under the cap.
    rate = ((annual * 100) // area) / 100
    from app.retrieval.evidence_capture import record_evidence

    record_evidence("service_charge_calculation", {
        "annual_cap": str(annual), "chargeable_sqft": str(area), "maximum_rate": str(rate),
        "annual_bill": str(rate * area), "rate_increment": "0.01",
    })
    return VerifiedCalculation(
        f"Your highest rate quoted to two decimals is **{_aed(rate)} per sq ft per year**. "
        f"Divide {_aed(annual)} by {area:,} sq ft and round down to stay within the budget. "
        f"At that rate the annual charge is about {_aed(rate * area)}.\n\n"
        "Check the approved rate for the exact building and billing year in the Dubai Land Department "
        "Service Charge Index. Confirm the chargeable area on the statement, multiply it by the "
        "approved rate and check for separately billed items."
    )


def _nominal_scenario(question):
    if re.search(r"\bservice[ -]charges?\b", question, re.I):
        size = re.search(r"\b(\d[\d,]*(?:\.\d+)?)\s*(?:sq\.?\s*ft|square feet)\b", question, re.I)
        fee = re.search(
            r"\b(?:afford|(?:budget|cap)(?:\s+(?:is|of))?)\s+" + _MONEY
            + r"\s+(?:(?:a|per) year|annual(?:ly)?)\b",
            question, re.I,
        )
        if size and fee and (area := Decimal(size[1].replace(",", ""))) > 0:
            return _service_charge_cap(_amount(fee), area)
    if (re.search(r"\b(?:eur|euros?)\b", question, re.I) and re.search(r"\bAED\s+(?:income|rent)\b", question, re.I)
            and re.search(r"\b(?:increase|rises?|higher)\b.*\b(?:lower|falls?|decrease)\b", question, re.I | re.S)):
        return (
            "Your rent can rise in AED and still buy fewer euros if the euro strengthens. "
            "For illustration, AED 100,000 at 4 AED per euro converts to EUR 25,000. "
            "After a 10% rent increase, AED 110,000 at 4.8 AED per euro converts to about EUR 22,917. "
            "Use the exchange rate on the date you convert the rent and include conversion fees."
        )
    guarantee = re.search(
        r"\bpromises?\s+" + _PERCENT + r"\s+of\s+" + _MONEY
        + r"\s+(?:yearly|per year|annually)\s+for\s+(one|two|three|four|five|\d+)\s+years?\b",
        question, re.I,
    )
    premium = re.search(_MONEY + r"\s+(?:more|premium)\b", question, re.I)
    if guarantee and premium:
        raw_years = guarantee[4].lower()
        years = int(raw_years) if raw_years.isdecimal() else {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}[raw_years]
        from_promise = _amount(guarantee, 2) * Decimal(guarantee[1]) / 100
        receipts, extra = from_promise * years, _amount(premium)
        return (
            f"If paid as promised, receipts are **{_aed(receipts)}** over {years} years "
            f"({_aed(from_promise)} annually). Compared with the {_aed(extra)} price premium, the nominal difference "
            f"is **{_aed(receipts - extra)}** before costs and time value. Check the signed guarantee, "
            "who must pay, the payer’s ability to pay, and the conditions that could void it."
        )
    ready = re.search(r"\bready\s+\w+\s+costs\s+" + _MONEY + r"\s+and earns\s+" + _MONEY + r"\s+net each year", question, re.I)
    offplan = re.search(_MONEY + r"\s+off[- ]plan\s+\w+\s+earns nothing for\s+(three|\d+)\s+years", question, re.I)
    if ready and offplan and re.search(r"\bexit prices are equal\b", question, re.I):
        years = 3 if offplan[3].casefold() == "three" else int(offplan[3])
        ready_basis = _amount(ready) - _amount(ready, 3) * years
        offplan_basis = _amount(offplan)
        advantage = offplan_basis - ready_basis
        return (
            f"After {years} years of rent, the ready home's net cost is **{_aed(ready_basis)}**. "
            f"The off-plan home's net cost is **{_aed(offplan_basis)}**. "
            f"The {'ready' if advantage >= 0 else 'off-plan'} option is ahead by **{_aed(abs(advantage))}** "
            "with equal exit prices, before financing and fees."
        )
    return None


def _check_stated_noi_yield(question):
    """Check a quoted yield claim only with an explicitly stated NOI and price base."""
    if not re.search(r"\b(?:check|recheck|verify|correct|recalculate)\b", question, re.I):
        return None
    matches = list(re.finditer(
        rf"{_MONEY}\s+(?:annual\s+)?(?:NOI|net operating income)\s+(?:on|against|over)\s+"
        rf"{_MONEY}\s*(?:purchase price\s*)?(?:is|equals|gives|yields)\s+{_PERCENT}", question, re.I,
    ))
    if len(matches) != 1:
        return None
    match = matches[0]
    income, price, claim = _amount(match), _amount(match, 3), Decimal(match[5])
    if price <= 0:
        return None
    annual_yield = 100 * income / price
    implied_income = price * claim / 100
    result = f"**The net yield is {annual_yield:.2f}%** on the stated price. {_aed(income)} ÷ {_aed(price)} × 100 gives {annual_yield:.2f}%."
    if abs(annual_yield - claim) >= Decimal("0.005"):
        direction = "lower" if annual_yield < claim else "higher"
        result += (f" That is **{abs(annual_yield - claim):.2f} percentage points {direction}** than the quoted "
                   f"{claim:g}%. At that price, {claim:g}% would require {_aed(implied_income)} in annual NOI.")
    return VerifiedYieldCheck(result)


def verified_finance_answer(question, memory):
    """Calculate supported buyer-supplied scenarios before the language model."""
    if re.search(r"\b(?:break[- ]even|crossover)\b", question, re.I) and _direct_buyer_operands(question, "cash_vs_financed"):
        return verify_buyer_calculation(question, {"calculation": "cash_vs_financed"})
    recent_questions = [
        turn["user_question"] for turn in reversed(getattr(memory, "turns", None) or [])
        if turn.get("user_question") and turn["user_question"] != question
    ]
    last_question = getattr(memory, "last_user_question", None)
    if last_question and last_question != question and (not recent_questions or recent_questions[0] != last_question):
        recent_questions.insert(0, last_question)
    prior = recent_questions[0] if recent_questions else ""
    return (
        _check_stated_noi_yield(question) or _return_scenario(question, prior, memory) or _nominal_scenario(question)
        or _amortization(question, prior) or _loan_payment(question) or _purchase_cash(question, recent_questions) or _ready_vs_offplan(question)
        or _delay_cash(question, prior) or _portfolio_yield(question, prior) or _area_price_check(question, prior)
        or visa_cash_check(question)
    )


def npv(rate, flows):
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(flows))


def irr(flows):
    """Rate where npv is zero, by bisection between -99% and 1000%; None when there is no sign change."""
    lo, hi = -0.99, 10.0
    if npv(lo, flows) * npv(hi, flows) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo, flows) * npv(mid, flows) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


_FUNCS = {"pmt": pmt, "pv": pv, "fv": fv, "npv": npv, "irr": irr, "min": min, "max": max, "abs": abs, "sum": sum,
          "round": round}


def evaluate(expr: str):
    """Numbers, + - * / ** ( ), lists and the functions above; anything else raises ValueError."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [walk(e) for e in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")

    if len(expr) > 400:
        raise ValueError("too long")
    return walk(ast.parse(expr.replace(",_", "").replace("^", "**"), mode="eval"))


PLAN_PROMPT = """List the calculations needed to answer the buyer, using ONLY numbers the buyer gave (and earlier
turns below). Return JSON only, no prose: {{"calcs": [{{"name": "monthly payment (AED)", "expr": "pmt(0.045/12, 300, 1200000)"}}]}}
Allowed in expr: numbers (no commas), + - * / ** ( ), lists [..], and pmt(rate, n, pv), pv(rate, n, payment),
fv(rate, n, value), npv(rate, [cf0, cf1, ...]), irr([cf0, cf1, ...]), min, max, sum. Rates are decimals per
period (5% a year paid monthly = 0.05/12). Percentages: write the ratio times 100 and say "%" in the name.
Definitions: NOI = rent collected after vacancy minus operating costs (management, service charges,
maintenance); never subtract financing or acquisition fees from NOI. Cash yield with fees = NOI / (price + fees).
Cash-on-cash = (NOI - annual interest or debt service) / (cash put in). Cash put in = price - loan + fees
(1m price with a 750k loan and 50k fees = 300k), or deposit + closing costs when those are given instead. Break-even
borrowing rate = the interest rate at which the levered cash-on-cash equals the all-cash yield, unless the buyer
defines it differently. IRR cash flows: money paid out is negative, received is positive, one entry per year.
When the answer needs only calculations and comparative conclusions from buyer-provided inputs, also return
"comparisons" as an array. Each entry has "metric"
(a short English label), "unit" ("AED" or "%"), "prefer" ("higher" or "lower"), and "options". Each option has
"label" (copy its exact name from a buyer message), "current" (the full arithmetic expression) and "previous"
(the expression using the original inputs, or null when no earlier ranking was requested).
When the buyer asks whether a changed assumption affects winners, supply both previous and current expressions
for every option and metric. Retain unchanged inputs. Give expressions built from the supplied operands,
not computed totals or predicted winners. Omit comparisons for cases that require outside evidence.
Return {{"calcs": []}} if nothing needs computing.

Earlier turns:
{history}

Buyer: {question}"""


def _format(value) -> str:
    if value is None:
        return "no solution"
    if isinstance(value, list):
        return "[" + ", ".join(_format(v) for v in value) + "]"
    if isinstance(value, float) and not math.isfinite(value):
        return "undefined"
    text = f"{value:,.2f}" if abs(value) >= 100 else f"{value:,.4f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def comparison_result(plan_text, buyer_text, *, one_sentence=False):
    """Render rankings from evaluated operands, including ties and comparison edits."""
    match = re.search(r"\{[\s\S]*\}", plan_text or "")
    try:
        comparisons = json.loads(match[0]).get("comparisons") if match else None
    except (ValueError, AttributeError):
        return None
    if not isinstance(comparisons, list) or not 1 <= len(comparisons) <= 4:
        return None
    inputs = {_amount(match) for match in re.finditer(_MONEY, buyer_text.replace(",", ""), re.I)}
    summaries, rows = [], []
    edited = None
    seen_metrics = set()
    for comparison in comparisons:
        if not isinstance(comparison, dict):
            return None
        metric, unit, prefer, options = (comparison.get(key) for key in ("metric", "unit", "prefer", "options"))
        if (not isinstance(metric, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9 /-]{1,38}", metric)
                or metric.casefold() in seen_metrics or unit not in ("AED", "%") or prefer not in ("higher", "lower")
                or not isinstance(options, list) or not 2 <= len(options) <= 4):
            return None
        seen_metrics.add(metric.casefold())
        current, previous = {}, {}
        for option in options:
            if not isinstance(option, dict):
                return None
            label = option.get("label")
            if (not isinstance(label, str) or not re.fullmatch(r"[\w .'-]{1,40}", label)
                    or label.casefold() in {key.casefold() for key in current}
                    or not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", buyer_text, re.I)):
                return None
            for field, values in (("current", current), ("previous", previous)):
                expr = option.get(field)
                if expr is None and field == "previous":
                    continue
                if not isinstance(expr, str) or not re.fullmatch(r"[\d. +*/()-]{1,100}", expr) or "**" in expr or "//" in expr:
                    return None
                operands = {Decimal(n) for n in re.findall(r"\d+(?:\.\d+)?", expr)}
                if not operands & inputs or operands - inputs - {Decimal(n) for n in (0, 1, 12, 100)}:
                    return None
                try:
                    value = evaluate(expr)
                except (ValueError, ArithmeticError, SyntaxError):
                    return None
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    return None
                values[label] = (value, expr)
        if previous and previous.keys() != current.keys():
            return None
        if edited is not None and edited != bool(previous):
            return None
        edited = bool(previous)
        choose = max if prefer == "higher" else min

        def winners(values):
            best = choose(result[0] for result in values.values())
            return [label for label, (value, _) in values.items() if math.isclose(value, best, rel_tol=1e-10, abs_tol=1e-10)]

        current_winners = winners(current)
        outcome = (f"{' and '.join(current_winners)} tie" if len(current_winners) > 1
                   else f"{current_winners[0]} leads")
        if edited:
            outcome += " (unchanged)" if current_winners == winners(previous) else f" (previously {' and '.join(winners(previous))})"
        display_metric = metric[0].upper() + metric[1:]
        summaries.append(f"**{display_metric}** — {outcome}")
        for label, (value, expr) in current.items():
            result = f"{value:,.2f}%" if unit == "%" else f"AED {value:,.2f}".removesuffix(".00")
            readable = re.sub(r"\d+(?:\.\d+)?", lambda number: f"{Decimal(number[0]):,f}", expr)
            operators = {"+": "+", "-": "−", "*": "×", "/": "÷"}
            readable = re.sub(r"\s*([+*/-])\s*", lambda operator: f" {operators[operator[1]]} ", readable)
            rows.append((display_metric, label, readable, result))
    lead = ", and ".join(summaries) + "."
    if one_sentence:
        return lead
    table = ["| Measure | Option | Calculation | Result |", "|---|---|---|---:|",
             *[f"| {metric} | {label} | {expr} | {result} |" for metric, label, expr, result in rows]]
    return lead + "\n\n" + "\n".join(table)


def results_block(plan_text: str | None) -> str | None:
    """Evaluate the model's plan; one 'name = value' line per calculation that worked, or None."""
    match = re.search(r"\{[\s\S]*\}", plan_text or "")
    if not match:
        return None
    try:
        calcs = json.loads(match.group(0)).get("calcs") or []
    except (ValueError, AttributeError):
        return None
    lines = []
    for calc in calcs[:20]:
        if not isinstance(calc, dict):
            continue
        name, expr = str(calc.get("name") or "").strip(), str(calc.get("expr") or "").strip()
        try:
            value = evaluate(expr)
        except Exception:
            continue
        if name.lower().find("irr") >= 0 and isinstance(value, float) and abs(value) < 10:
            value = value * 100  # irr() returns a ratio; the answer quotes a percentage
            name = name if "%" in name else f"{name} (%)"
        lines.append(f"- {name}: {expr} = {_format(value)}")
    return "\n".join(lines) or None


# CBUAE mortgage rules (2013 regulation): debt repayments ≤ 50% of income, tenor ≤ 25 years, expat first-home
# LTV 80% up to AED 5m and 70% above. Rates are not ours to know, so the answer shows a range unless the buyer gives one.
_INCOME = re.compile(
    r"\b(?:earn(?:ing)?|mak(?:e|ing)|salary|income|take[- ]home|paid)\b[^.?!]{0,30}?(?:AED\s*)?(\d[\d,]*(?:\.\d+)?)\s*"
    r"(k|thousand|m|million)?\b[^.?!\d]{0,15}?\b(month|monthly|year|yearly|annual|annually|annum)\b", re.I)
_AFFORD_ASK = re.compile(r"\b(?:afford|borrow|qualify|how much (?:can|could) I (?:buy|spend|get)|"
                         r"max(?:imum)? (?:loan|mortgage|price|budget))\b", re.I)


def affordability_limits(text: str) -> dict | None:
    """Borrowing and price limits from a stated income: {"income", "installment", "years", "rows": [(rate, loan, price)]}."""
    income = _INCOME.search(text or "")
    if not income or not _AFFORD_ASK.search(text):
        return None
    monthly = float(_amount(income))
    if income[3].lower().startswith(("year", "annu")):
        monthly /= 12
    if monthly < 1000:
        return None
    years = next((int(y) for y in re.findall(r"\b(\d{1,2})\s*(?:-\s*)?years?\b", text) if 1 <= int(y) <= 25), 25)
    rates = [float(r) for r in re.findall(_PERCENT, text) if 0 < float(r) < 20][:1] or [4.0, 5.0, 6.0]
    installment = monthly * 0.5
    rows = []
    for rate in rates:
        loan = pv(rate / 1200, years * 12, installment)
        price = loan / 0.8
        if price > 5_000_000:
            price = max(5_000_000, loan / 0.7)
        rows.append((rate, loan, price))
    return {"income": monthly, "installment": installment, "years": years, "rows": rows}


def render_affordability(limits: dict, place: str | None = None, market: list[dict] | None = None,
                         within: dict | None = None) -> VerifiedCalculation:
    k = lambda v: f"AED {round(v, -3):,.0f}"
    rate, loan, price = limits["rows"][len(limits["rows"]) // 2]
    lines = [
        f"**On AED {limits['income']:,.0f} a month, you could likely borrow up to about {k(loan)}, for a home priced up to about "
        f"{k(price)}** (at {rate:g}% over {limits['years']} years, assuming no other loans).",
        "",
        f"- **Monthly repayment limit:** the UAE Central Bank caps all debt repayments at 50% of income, so "
        f"AED {limits['income']:,.0f} × 50% = **AED {limits['installment']:,.0f}** a month.",
        "- **Loan size:** the loan that repayment can service. **Price:** for an expat's first home up to AED 5 million, "
        "banks lend up to 80% of the price.",
        "",
        "| Interest rate | Max loan | Max price | Down payment |",
        "|---:|---:|---:|---:|",
        *(f"| {r:g}% | {k(l)} | {k(p)} | {k(p - l)} |" for r, l, p in limits["rows"]),
    ]
    if market:
        label = lambda b: "Studio" if b == 0 else f"{int(b)} bed" if b is not None else "Unspecified"
        lines += ["", f"**{place}: DLD-registered sales in the last 12 months** (prices within your {k(price)} limit):", "",
                  "| Bedrooms | Sales | Median price | Sales within your limit |", "|---|---:|---:|---:|"]
        lines += [f"| {label(row['bedrooms'])} | {int(row['metric_1_count_none']):,} | {k(row['metric_2_median_price'])} | "
                  f"{int((within or {}).get(row['bedrooms'], 0)):,} |" for row in market
                  if row["bedrooms"] is None or row["bedrooms"] <= 10]
    lines += ["", "**Before you rely on this:** the rate is an assumption, so use your bank's quote. Existing loans, car "
              "finance and credit card limits reduce the 50% allowance. Off-plan homes usually need a larger down payment. "
              "On top of the down payment, budget for the 4% DLD transfer fee and bank, registration and agent costs. "
              "A bank pre-approval gives your real limit. This is not financial advice."]
    return VerifiedCalculation("\n".join(lines))
