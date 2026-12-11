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
