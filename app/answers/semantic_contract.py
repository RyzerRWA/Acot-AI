"""Shared semantic execution boundary. No model calls or database access.

The planner assigns typed roles, but numbers must be reproduced from verbatim
source spans. A successful arithmetic result verifies arithmetic on the stated
inputs, not the real-world truth of those inputs or the model's interpretation.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
import re
import unicodedata


CALCULATIONS = ('typed_gross_yield', 'typed_noi', 'typed_unit_price', 'typed_compound_growth')


def _norm(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value or '')).casefold().split())


def plan_contract_issues(question, decision, allowed_actions, allowed_routes):
    """Reject malformed action lists as a whole instead of dropping parts.

    Does not assert that the planner has identified every requested action.
    No text or personal financial details are returned in issue codes.
    """
    if not isinstance(decision, dict):
        return ()
    actions = decision.get('actions')
    # Explicit independent sentence boundaries are a strong completeness signal.
    # This is not a generic sentence splitter: explanatory sentences and dependent
    # steps need not be separate operations. The planner still owns the semantics.
    sections = [v.strip(' .!?;:') for v in re.split(
        r'[.!?;]\s+(?:separately|independently)\s*[:,]?\s+', _norm(question)) if v.strip(' .!?;:')]
    independent = len(sections) > 1
    if actions is None or actions == []:
        issues = ['typed_metric_mismatch'] if typed_metric_mismatch(decision) else []
        if independent:
            issues.append('missing_independent_actions')
        return tuple(issues)
    if not isinstance(actions, list):
        return ('invalid_action_list',)
    text = _norm(question)
    issues = []
    seen = {}
    for item in actions:
        if not isinstance(item, dict):
            issues.append('invalid_action_object')
            continue
        if typed_metric_mismatch(item):
            issues.append('typed_metric_mismatch')
        action, quote = item.get('requested_action'), item.get('quote')
        if not isinstance(action, str) or action not in allowed_actions or action == 'clarify':
            issues.append('unsupported_subaction')
        if not isinstance(quote, str) or not _norm(quote) or _norm(quote) not in text:
            issues.append('ungrounded_subaction_quote')
        route = item.get('route')
        if not isinstance(route, str) or route not in allowed_routes:
            issues.append('invalid_subaction_route')
        if isinstance(action, str) and isinstance(quote, str):
            key = (action, _norm(quote))
            # The existing action normalizer deduplicates action + quote.
            # Never allow that to silently erase different metrics or scopes.
            signature = {k: item.get(k) for k in ('place','project','requested_metric','metric','beds','budget_aed','ready','home_type','months','month','year','record_limit','stat','constraints','entities','calculation','operands','information_source','task_relation','scope','evidence_sources','qualifiers','timing','attribute','include_typical','developer','subject')}
            if key in seen and seen[key] != signature:
                issues.append('conflicting_duplicate_subactions')
            seen[key] = signature
    if independent:
        # At least one grounded action per explicitly independent segment. A
        # quote spanning both sections cannot be used as a substitute for both.
        quotes = [re.sub(r'^(?:separately|independently)\s*[:,]?\s+', '', _norm(item.get('quote'))).strip(' .!?;:') for item in actions if isinstance(item, dict)]
        if any(not any(q and q in section for q in quotes) for section in sections):
            issues.append('missing_independent_actions')
    return tuple(dict.fromkeys(issues))


# Number grammar is shared by every operation, independent of question phrasing.
_NUMBER = r'(?<![\w.,+-])(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d|[.,]\d)'
_MONEY = re.compile(_NUMBER + r'\s*(?P<scale>million|thousand|m|k)?(?![\w%])', re.I)
_RATE = re.compile(_NUMBER + r'\s*(?:%|percent(?:age points)?\b)', re.I)
_SIZE = re.compile(_NUMBER + r'\s*(?P<unit>sq\.?\s*ft|sq\.?\s*m|square\s+(?:feet|foot|met(?:er|re)s?)|sqft|sqm|ft²|m²)\b', re.I)
_YEARS = re.compile(_NUMBER + r'\s*(?:years?|yrs?)\b', re.I)
_WORD_YEARS = re.compile(r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\b', re.I)
_ANNUAL = re.compile(r'\b(?:annual(?:ly)?|yearly|per year|a year|each year|every year|p\.a\.|saalana|salana|har saal|saal ka)\b', re.I)
_MONTHLY = re.compile(r'\b(?:monthly|per month|a month|each month|every month|pcm|har mahine|mahine ka|mahina)\b', re.I)
_ROLES = {
    'purchase_price': r'\b(?:price|costs?|costing|pay|paid|buy|bought|purchase|invest(?:ed|ment)?|initial value|starting value|worth|priced|keemat|kimat|daam)\b',
    'annual_rent': r'\b(?:rent\w*|lease\w*|tenant|letting|kiraya|kiraye)\b',
    'monthly_rent': r'\b(?:rent\w*|lease\w*|tenant|letting|kiraya|kiraye)\b',
    'annual_operating_costs': r'\b(?:operating (?:costs|expenses)|owner (?:costs|expenses)|ownership (?:costs|expenses)|running (?:costs|expenses))\b',
    'annual_collected_rent': r'\b(?:collected|received|actual|effective)\b.*\b(?:rent|rental income)\b|\b(?:rent|rental income)\b.*\b(?:collected|received|actual|effective)\b',
    'acquisition_fees': r'\b(?:acquisition|closing|purchase)\s+(?:fees|costs)\b',
    'area_sqft': r'\b(?:area|size|floor|space|measures?|brochure|listing|unit|apartment|flat)\b|\b(?:sqft|sq\.?\s*ft|square feet|square foot)\b',
    'area_sqm': r'\b(?:area|size|floor|space|measures?|brochure|listing|unit|apartment|flat)\b|\b(?:sqm|sq\.?\s*m|square met(?:er|re)s?)\b',
    'growth_rate_pct': r'\b(?:grow\w*|appreciat\w*|capital gain|capital growth|increase\w*|rise\w*|compound\w*|return)\b',
    'years': r'\byears?\b|\byrs?\b',
}


def _decimal(value):
    return Decimal(str(value).replace(',', ''))


def _grounded_span(question, span):
    """Verbatim span, not a prefix of a longer amount or unit."""
    for match in re.finditer(re.escape(span), question):
        before, after = question[:match.start()], question[match.end():]
        if (span[0].isalnum() and before and before[-1].isalnum()) or (span[-1].isalnum() and after and after[0].isalnum()):
            continue
        if span[-1].isdigit() and re.match(r'(?:[.,]\d|\s*(?:million|thousand|m|k|percent)\b|\s*%)', after, re.I):
            continue
        return True
    return False


def _role_text(text):
    # Normalize common role/unit terms, not entire questions or predicted values.
    terms = {'कीमत':'price', 'मूल्य':'price', 'दाम':'price', 'किराया':'rent', 'किराये':'rent',
             'मासिक':'monthly', 'हर महीने':'monthly', 'प्रति माह':'monthly',
             'सालाना':'annual', 'वार्षिक':'annual', 'प्रति वर्ष':'annual',
             'खरीदा':'bought', 'खरीद':'purchase', 'वर्ग मीटर':'square metres',
             'वर्ग फुट':'square feet', 'वर्ष':'years', 'साल':'years'}
    text = _norm(text)
    for source, target in sorted(terms.items(),key=lambda x:-len(x[0])):
        text=text.replace(source,' '+target+' ')
    return text


def _parse(field, basis):
    basis = _role_text(basis)
    if not re.search(_ROLES[field], basis, re.I | re.S):
        return None
    if re.search(r'\b(?:USD|EUR|GBP|INR|dollars?|euros?|rupees?|pounds sterling)\b|[$€£₹]', basis, re.I):
        return None
    if field == 'purchase_price' and re.search(r'\b(?:annual|monthly|rent|fees|maintenance|operating|owner expenses|service charges)\b', basis, re.I):
        return None
    if field == 'annual_operating_costs' and not re.search(r'\b(?:total|all|combined|aggregate)\b', basis, re.I):
        return None
    if field == 'years':
        matches = list(_YEARS.finditer(basis))
        words = list(_WORD_YEARS.finditer(basis))
        if len(matches) + len(words) != 1:
            return None
        return _decimal(matches[0]['number']) if matches else Decimal('one two three four five six seven eight nine ten'.split().index(words[0][1].lower()) + 1)
    if field == 'growth_rate_pct':
        matches = list(_RATE.finditer(basis))
        if len(matches) != 1 or not _ANNUAL.search(basis) or _MONTHLY.search(basis):
            return None
        return _decimal(matches[0]['number'])
    if field in {'area_sqft', 'area_sqm'}:
        matches = list(_SIZE.finditer(basis))
        if len(matches) != 1:
            return None
        unit = re.sub(r'[ .]', '', matches[0]['unit'].lower())
        sqft = unit in {'sqft','squarefeet','squarefoot','ft²','ft2'}
        if sqft != (field == 'area_sqft'):
            return None
        return _decimal(matches[0]['number'])
    if field in {'annual_rent','annual_collected_rent','annual_operating_costs','monthly_rent'}:
        cadence = _MONTHLY if field == 'monthly_rent' else _ANNUAL
        other = _ANNUAL if field == 'monthly_rent' else _MONTHLY
        if not cadence.search(basis) or other.search(basis):
            return None
    # A quote must identify one amount, not a range or two competing numbers.
    # Reject percentages and area units in a monetary operand.
    if _RATE.search(basis) or _SIZE.search(basis) or _YEARS.search(basis):
        return None
    matches = list(_MONEY.finditer(basis))
    if len(matches) != 1:
        return None
    match = matches[0]
    return _decimal(match['number']) * {'m':1000000,'million':1000000,'k':1000,'thousand':1000}.get((match['scale'] or '').lower(),1)


@dataclass(frozen=True)
class CalculationResult:
    answer: str | None
    issue: str | None = None


_METRICS = {
    'typed_gross_yield': {None, 'gross_yield','gross_rental_yield','annual_gross_yield'},
    'typed_noi': {None, 'noi','net_operating_income','net_yield','net_rental_yield'},
    'typed_unit_price': {None,'price_per_sqft','price_per_square_foot','unit_price','price_per_sqm','price_per_square_meter','price_per_square_metre'},
    'typed_compound_growth': {None,'exit_value','future_value','exit_price','capital_appreciation','compound_growth'},
}


def typed_metric_mismatch(decision):
    """A contradictory planner operation/metric is a planning defect, not missing buyer inputs."""
    if not isinstance(decision, dict) or decision.get('requested_action') != 'calculate':
        return False
    family = decision.get('calculation')
    metric = decision.get('requested_metric')
    return isinstance(family, str) and family in _METRICS and (
        (metric is not None and not isinstance(metric, str)) or metric not in _METRICS[family])


def typed_calculation(question, decision):
    """Execute a typed, single-scenario leaf; no inference of missing values.

    Return None for unsupported operations, so old capabilities remain usable.
    Return an issue (not a verified result) for a rejected supported plan.
    """
    family = decision.get('calculation')
    if family not in CALCULATIONS or decision.get('requested_action') != 'calculate':
        return None
    if (decision.get('information_source') != 'none' or decision.get('secondary_actions') or decision.get('actions')
            or set(decision.get('evidence_sources') or ()) - {'user_inputs'}):
        return None
    if family == 'typed_compound_growth' and re.search(r'\b(?:simple growth|simple interest|non[- ]compounding|without compounding)\b', question, re.I):
        return CalculationResult(None, 'compounding_not_supported_by_request')
    if typed_metric_mismatch(decision):
        return CalculationResult(None, 'metric_mismatch')
    if re.search(r'\d(?:[\d,.]*)(?:\s*(?:m|k|million|thousand))?\s+(?:or|to)\s+(?:AED\s*)?\d', question or '', re.I):
        return CalculationResult(None, 'ambiguous_amount_range')
    operands = decision.get('operands') or []
    allowed = {
        'typed_gross_yield': {'purchase_price','annual_rent','monthly_rent'},
        'typed_noi': {'purchase_price','annual_collected_rent','annual_operating_costs','acquisition_fees'},
        'typed_unit_price': {'purchase_price','area_sqft','area_sqm'},
        'typed_compound_growth': {'purchase_price','growth_rate_pct','years'},
    }[family]
    observed, spans = {}, []
    normalized = _norm(question)
    try:
        for op in operands:
            field, basis, value = op.get('field'), op.get('basis'), op.get('value')
            span = _norm(basis)
            if (field not in allowed or field in observed or not span or type(value) not in {int,float}):
                return CalculationResult(None, 'unverified_or_conflicting_operand')
            anchored = _grounded_span(normalized, span)
            parsed = _parse(field, basis) if anchored else None
            # Reconstruct a source receipt from the original text when the model
            # quoted only a number or translated the operand. Never trust the
            # translated role or a model-generated numeric value by itself.
            clauses = [c.strip() for c in re.split(r'[.!?;।](?!\d)|,(?!\d)|\b(?:and|और)\b', normalized) if c.strip()]
            candidates = [(c, n) for c in clauses if (n := _parse(field, c)) is not None]
            if len({n for _, n in candidates}) > 1:
                return CalculationResult(None, 'conflicting_source_operands')
            if parsed is None:
                matches = [(c,n) for c,n in candidates if n == _decimal(value)
                           and (not anchored or (span in c and _grounded_span(c,span)))]
                if len(matches) == 1:
                    span, parsed = matches[0]
            if (parsed is None or not parsed.is_finite() or not _decimal(value).is_finite() or parsed != _decimal(value)
                    or abs(parsed) > Decimal('1e12') or any(span in t or t in span for t in spans)
                    or any(n != parsed for _, n in candidates)):
                return CalculationResult(None, 'unverified_or_conflicting_operand')
            observed[field] = parsed
            spans.append(span)
    except (InvalidOperation, TypeError, AttributeError, ValueError, OverflowError):
        return CalculationResult(None, 'unverified_or_conflicting_operand')
    # Every family has a fixed required input contract, including explicit units.
    if observed.get('purchase_price', 0) <= 0:
        return CalculationResult(None, 'purchase_price_missing_or_invalid')
    price = observed['purchase_price']
    def aed(x): return f'AED {x:,.2f}'
    with localcontext() as ctx:
        ctx.prec = 36
        if family == 'typed_gross_yield':
            rent_fields = {'annual_rent','monthly_rent'} & observed.keys()
            if len(rent_fields) != 1:
                return CalculationResult(None, 'rent_amount_or_period_missing_or_conflicting')
            key = next(iter(rent_fields)); rent = observed[key]
            if rent < 0:
                return CalculationResult(None, 'rent_amount_invalid')
            annual = rent * 12 if key == 'monthly_rent' else rent
            return CalculationResult(f'**Gross annual rental yield: {annual/price:.2%}.**\n\n{aed(annual)} annual rent ÷ {aed(price)} purchase price × 100. '
                + (f'The stated monthly rent of {aed(rent)} is annualized over 12 months. ' if key == 'monthly_rent' else '')
                + 'This is before vacancy, service charges and other operating costs. Net yield requires those costs; financing affects cash flow separately.')
        if family == 'typed_noi':
            if not {'annual_collected_rent','annual_operating_costs'} <= observed.keys() or min(observed.values()) < 0:
                return CalculationResult(None, 'collected_rent_or_total_annual_costs_missing')
            rent, costs = observed['annual_collected_rent'], observed['annual_operating_costs']; noi = rent - costs
            answer = f'**Annual NOI: {aed(noi)}; net yield on purchase price: {noi/price:.2%}.**\n\n{aed(rent)} collected rent − {aed(costs)} total annual operating costs. Assumes all property operating expenses are included; excludes financing.'
            if 'acquisition_fees' in observed:
                total = price + observed['acquisition_fees']; answer += f' Net yield on total acquisition cost of {aed(total)}: **{noi/total:.2%}**.'
            else:
                answer += ' Net yield on total acquisition cost also requires acquisition fees.'
            return CalculationResult(answer)
        if family == 'typed_unit_price':
            sizes = {'area_sqft','area_sqm'} & observed.keys()
            if len(sizes) != 1:
                return CalculationResult(None,'floor_area_missing_or_conflicting')
            key = next(iter(sizes)); area = observed[key]
            if area <= 0:
                return CalculationResult(None,'floor_area_invalid')
            sqft = area if key == 'area_sqft' else area / Decimal('0.09290304')
            sqm = area if key == 'area_sqm' else area * Decimal('0.09290304')
            return CalculationResult(f'**{aed(price/sqft)} per sq ft; {aed(price/sqm)} per sq m.**\n\nPrice: {aed(price)}; stated floor area: {area:,} '+ ('sq ft' if key == 'area_sqft' else 'sq m')+'. Verify the registered area definition before using this figure as a property comparison.')
        if not {'growth_rate_pct','years'} <= observed.keys():
            return CalculationResult(None,'growth_rate_or_period_missing')
        rate, years = observed['growth_rate_pct'], observed['years']
        if not (-100 < rate <= 1000 and 0 < years <= 100 and years == years.to_integral_value()):
            return CalculationResult(None,'growth_rate_or_period_invalid')
        value = price * (1+rate/100)**int(years)
        return CalculationResult(f'**Hypothetical exit value: {aed(value)}.**\n\n{aed(price)} × (1 + {rate}%)^{int(years)}; annual compounding, before costs and taxes. This is scenario arithmetic, not a forecast or proof of a guaranteed return.')


def execution_summary(plan, prepared, path=None):
    """Distinguish known execution failures from unsupported evidence.

    This is diagnostics, not an answer-quality judge. No raw user text, operand
    values, SQL or model output is included in the public metadata.
    """
    plan = plan if isinstance(plan, dict) else {}
    timing = prepared.get('timing_ms') or {}
    status = prepared.get('action_status', 'rendered')
    contract = prepared.get('execution_contract')
    if timing.get('evidence_lookup_error'):
        outcome = 'lookup_failed'
    elif contract == 'invalid_plan':
        outcome = 'planning_failed'
    elif contract == 'typed_input_unverified':
        outcome = 'input_grounding_failed'
    elif status == 'clarification':
        outcome = 'clarification'
    elif status == 'unverified':
        outcome = 'evidence_unverified'
    elif prepared.get('verified_calculation') and status == 'verified':
        outcome = 'arithmetic_verified'
    elif status == 'verified':
        outcome = 'executor_verified'
    else:
        outcome = 'rendered_not_independently_verified'
    return {'action': plan.get('requested_action'), 'route': plan.get('route'),
            'path': path or 'existing_executor', 'outcome': outcome,
            'contract': contract, 'issue': prepared.get('execution_issue'), 'structural_repair_attempted':  'plan_contract_repair' in timing,
            'subactions': [{'action': row.get('action'), 'status': row.get('status')}
                           for row in prepared.get('requested_action_coverage') or ()],
            'execution_failures': [{'action': row.get('action'), 'kind': row.get('kind')}
                                   for row in prepared.get('compound_execution_failures') or ()]}
