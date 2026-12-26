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
SUBJECT_TYPES = ('shown_projects', 'named_project', 'area', 'unspecified')


@dataclass(frozen=True)
class TurnContract:
    """One attempt's requested work. Only executor receipts can supply facts."""
    action: str | None
    subject: str | None
    operations: tuple[str, ...]
    metrics: frozenset[str]
    sources: frozenset[str]
    constraints: tuple[tuple, ...]
    positions: tuple[int, ...]

    @classmethod
    def from_plan(cls, plan):
        # Invalid plans also produce a reviewed clarification. Do not raise
        # while describing a schema error or invent an executed operation.
        def items(value):
            return value if isinstance(value, (list, tuple)) else ()

        steps = [plan, *(s for s in items(plan.get("actions")) if isinstance(s, dict))]
        return cls(
            plan.get("requested_action"), plan.get("subject"),
            tuple(s["requested_action"] for s in steps[1:] if s.get("requested_action"))
            or tuple(filter(None, (plan.get("requested_action"), *items(plan.get("secondary_actions"))))),
            frozenset(m for s in steps for m in [s.get("requested_metric"), *items(s.get("requested_metrics"))]
                      if isinstance(m, str) and m),
            frozenset(v for s in steps for v in items(s.get("evidence_sources")) if isinstance(v, str)),
            tuple((c.get("field"), c.get("operation"), c.get("value"))
                  for c in items(plan.get("constraints")) if isinstance(c, dict)),
            tuple(items(plan.get("result_positions"))),
        )

    @property
    def needs_leases(self):
        from app.answers.analytical_context import RENT_COMPARISON_FIELDS
        return "leases" in self.sources or bool(self.metrics & RENT_COMPARISON_FIELDS)

    @property
    def requires_displayed_projects(self):
        return self.subject == "shown_projects" or (
            self.action == "project_comparison" and bool(self.positions))

    def evidence_status(self, prepared):
        """Keep per-action outcomes and per-key gaps distinct from raw SQL hits."""
        coverage = prepared.get("requested_action_coverage") or ()
        slots = [{"action": item["action"], "status": item.get("status", "unverified")}
                 for item in coverage if item.get("action")]
        if not slots and self.action:
            slots = [{"action": self.action, "status": prepared.get("action_status", "rendered")}]
        leases = prepared.get("project_search_leases") or {}
        missing = list(self.operations)
        for item in slots:
            if item["action"] in missing and item["status"] in {"verified", "rendered"}:
                missing.remove(item["action"])
        return {
            "operations": slots, "requested_metrics": sorted(self.metrics),
            "lease_status_by_project": [
                {"key": row.get("key"), "status": row.get("lease_status")}
                for row in leases.get("rows") or ()
            ],
            "missing_operations": missing,
        }


def normalize_subject(decision):
    """Recover a displaced category only from an independently typed target."""
    subject = decision.get('subject')
    entities = decision.get('entities')
    if not isinstance(entities, (list, tuple)):
        entities = ()
    claims = {(entity.get('kind'), _norm(entity.get('name'))) for entity in entities
              if isinstance(entity, dict) and entity.get('kind') in ('project', 'area', 'developer', 'property_type')
              and entity.get('role') in ('target', 'reference', 'replace')}
    if subject in (None, 'unspecified', 'area') and decision.get('requested_action') == 'project_detail':
        project = _norm(decision.get('project'))
        targets = [(entity.get('kind'), _norm(entity.get('name'))) for entity in entities
                   if isinstance(entity, dict) and entity.get('role') in ('target', 'replace')]
        if project and targets == [('project', project)]:
            return {**decision, 'subject': 'named_project'}
    if subject is None or subject in SUBJECT_TYPES or not isinstance(subject, str):
        return decision
    label = _norm(subject)
    # A display label is never a catalog key. The executor must still resolve the name.
    for kind, field, category in (('project', 'project', 'named_project'), ('area', 'place', 'area')):
        if label and label == _norm(decision.get(field)) and (kind, label) in claims:
            if not any(name == label and other_kind != kind for other_kind, name in claims):
                return {**decision, 'subject': category}
    return decision


def buyer_search_scope(question, decision):
    """Bind a buyer statement's grounded search fields without editing the saved brief."""
    from app.answers.buyer_context import apply_updates
    from app.answers.intent_route import _BED_NAMED, _property_type_from_text, parse_budget_aed
    from app.answers.query_rewrite import has_exclusive_price_cap

    edits = decision.get('constraints') or []
    updates = decision.get('buyer_updates') or []
    grounded, _ = apply_updates({}, question, updates)
    cap = decision.get('budget_aed')
    # A personal ceiling is usable as the search cap only when both values agree.
    # Do not replace a separate price filter, an all-in limit or an optional preference.
    explicit_cap = (decision.get("requested_action") == "search" and not decision.get("buyer_context_hypothetical")
                    and any(e.get("field") == "personal_budget_aed" for e in edits)
                    and not any(e.get("field") == "all_in" for e in edits)
                    and not re.search(r"\ball[- ]in\b|\b(?:including|inclusive of)\b.*\b(?:fees|costs)\b", question, re.I)
                    and parse_budget_aed(question) == cap)
    bind_cap = (cap is not None and (cap == grounded.get('budget_aed', {}).get('value') or explicit_cap)
                and not any(e.get('field') in {'budget_aed', 'all_in'} for e in edits)
                and 'budget_basis' not in grounded and decision.get('purpose') != 'rental_home')
    text = decision.get('canonical_question') or question
    # A bedroom count alone is not evidence of a property type.
    inferred_type = (decision.get('task_relation') == 'new' and 'property_type' not in grounded
                     and not _property_type_from_text(text) and not _property_type_from_text(question)
                     and any(isinstance(u, dict) and u.get('field') == 'property_type' and u.get('operation') == 'set'
                             and _BED_NAMED.fullmatch((u.get('quote') or '').strip()) for u in updates))
    filters = []
    for edit in edits:
        field, op = edit.get('field'), edit.get('operation')
        if inferred_type and field == 'property_type' and op == 'set':
            continue
        # Purpose describes the buyer, not a catalog eligibility filter.
        if field == 'purpose' and op == 'set' and edit.get('value') == decision.get('purpose'):
            continue
        if (bind_cap and field == 'personal_budget_aed' and op in {'set', 'lt', 'lte'}
                and str(edit.get('value')) == str(cap)):
            if op == 'set':
                op = 'lt' if has_exclusive_price_cap(text) else 'lte'
            edit = {**edit, 'field': 'budget_aed', 'operation': op}
        filters.append(edit)
    result = {**decision, 'constraints': filters}
    if inferred_type:
        result['home_type'] = None
        result['entities'] = [e for e in decision.get('entities') or []
                              if not (e.get('kind') == 'property_type' and e.get('role') == 'target')]
    return result


_AREA_MARKET_ACTIONS = frozenset({'area_market', 'area_comparison', 'area_rank', 'rent_stat', 'market_evidence'})


def _invalid_metric_ids(decision):
    from app.answers.plan_scope import PROJECT_RECORD_METRICS

    values = decision.get('requested_metrics')
    metrics = set(PROJECT_RECORD_METRICS)
    if decision.get('requested_action') in {'calculate', *_AREA_MARKET_ACTIONS}:
        # The planner schema offers these ids for every action; area market questions (yield, rent) use them too.
        from app.answers.finance_calc import _RENTAL_RETURN_METRICS

        metrics.update(_RENTAL_RETURN_METRICS - {None})
    return values is not None and (not isinstance(values, list)
                                   or any(not isinstance(value, str) or value not in metrics for value in values))


def _norm(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value or '')).casefold().split())


def _words(value):
    return ' '.join(re.sub(r"[^\w\s]", " ", _norm(value)).split())


def plan_contract_issues(question, decision, allowed_actions, allowed_routes):
    """Reject malformed action lists as a whole instead of dropping parts.

    Does not assert that the planner has identified every requested action.
    No text or personal financial details are returned in issue codes.
    """
    if not isinstance(decision, dict):
        return ()
    subject = normalize_subject(decision).get('subject')
    invalid_subject = subject is not None and subject not in SUBJECT_TYPES
    actions = decision.get('actions')
    primary = decision.get('requested_action')
    secondary = decision.get('secondary_actions') or []
    declared = {action for action in (primary, *secondary) if isinstance(action, str) and action in allowed_actions}
    leaves = {item.get('requested_action') for item in actions or ()
              if isinstance(item, dict) and isinstance(item.get('requested_action'), str)} if isinstance(actions, list) else set()
    missing = declared - leaves if secondary else set()
    # Existing executors can answer these shared-evidence requests from the primary plan.
    shared_count = (declared == {'sales_count', 'sales_stat'} and len(leaves) == 1 and primary in missing)
    shared_scope_confirmation = (primary in {'search', 'project_browse', 'all_in_search'} and missing <= {primary, 'recall'}
                                 and any(item.get('kind') == 'constraint' for item in decision.get('deliverables') or ()
                                         if isinstance(item, dict)))
    missing_actions = bool(missing and not (shared_count or shared_scope_confirmation))
    # Explicit independent sentence boundaries are a strong completeness signal.
    # This is not a generic sentence splitter: explanatory sentences and dependent
    # steps need not be separate operations. The planner still owns the semantics.
    sections = [v.strip(' .!?;:') for v in re.split(
        r'[.!?;]\s+(?:separately|independently)\s*[:,]?\s+', _norm(question)) if v.strip(' .!?;:')]
    independent = len(sections) > 1
    if actions is None or actions == []:
        issues = ['typed_metric_mismatch'] if typed_metric_mismatch(decision) else []
        if invalid_subject:
            issues.append('invalid_subject_type')
        if _invalid_metric_ids(decision):
            issues.append('invalid_metric_ids')
        if (decision.get('requested_action') == 'developer_rank' and decision.get('subject') == 'shown_projects'
                and not decision.get('requested_metric')):
            issues.append('displayed_project_rank_without_metric')
        if independent:
            issues.append('missing_independent_actions')
        if missing_actions:
            issues.append('missing_declared_actions')
        return tuple(issues)
    if not isinstance(actions, list):
        return ('invalid_action_list',)
    text = _norm(question)
    issues = ['invalid_subject_type'] if invalid_subject else []
    if _invalid_metric_ids(decision):
        issues.append('invalid_metric_ids')
    if missing_actions:
        issues.append('missing_declared_actions')
    seen = {}
    for index, item in enumerate(actions, 1):
        if not isinstance(item, dict):
            issues.append('invalid_action_object')
            continue
        if typed_metric_mismatch(item):
            issues.append('typed_metric_mismatch')
        subject = normalize_subject(item).get('subject')
        if subject is not None and subject not in SUBJECT_TYPES:
            issues.append('invalid_subject_type')
        if _invalid_metric_ids(item):
            issues.append('invalid_metric_ids')
        action, quote = item.get('requested_action'), item.get('quote')
        dependency = item.get('depends_on')
        if dependency is not None:
            if type(dependency) is not int or not 1 <= dependency < index:
                issues.append('invalid_action_dependency')
            else:
                source = actions[dependency - 1]
                source_action = source.get('requested_action') if isinstance(source, dict) else None
                compatible = (action in {'project_comparison', 'recommend'}
                              and source_action in {'search', 'recommend'})
                if subject != 'shown_projects' or not compatible:
                    issues.append('incompatible_action_dependency')
        if not isinstance(action, str) or action not in allowed_actions or action == 'clarify':
            issues.append('unsupported_subaction')
        # Words in order, punctuation ignored: a quote that ends "accept?" where the user typed "accept," is grounded.
        if not isinstance(quote, str) or not _words(quote) or f' {_words(quote)} ' not in f' {_words(question)} ':
            issues.append('ungrounded_subaction_quote')
        route = item.get('route')
        if not isinstance(route, str) or route not in allowed_routes:
            issues.append('invalid_subaction_route')
        if isinstance(action, str) and isinstance(quote, str):
            key = (action, _norm(quote))
            # The existing action normalizer deduplicates action + quote.
            # Never allow that to silently erase different metrics or scopes.
            signature = {k: item.get(k) for k in ('place','project','requested_metric','requested_metrics','metric','beds','budget_aed','ready','home_type','months','month','year','record_limit','result_page','result_positions','result_mode','stat','sale_order','constraints','entities','calculation','operands','information_source','task_relation','scope','evidence_sources','qualifiers','timing','attribute','include_typical','developer','subject','depends_on')}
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
_CASH_INFLOW = re.compile(r'\b(?:collect(?:s|ed|ing)?|receiv(?:e|es|ed|ing)|earn(?:s|ed|ing)?|take(?:s)? in|bring(?:s|ing)? in)\s+(?:AED\s*)?\d', re.I)
_OTHER_INFLOW = re.compile(r'\b(?:salary|wages|bonus|dividends?|interest|rebate|refund|subsidy|profit|after costs|after expenses|net income)\b', re.I)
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


_AREA_FIELDS = frozenset({"area_sqft", "size_sqft", "area", "unit_area", "area_sqm", "size_sqm"})


def _merge_rate_and_area(question, operands, family):
    """A per-area charge and the area given as two operands ("AED 15 per sq ft" + "750 sq ft") become the one
    cost the buyer stated, quoted verbatim from rate to area. Anything else is left exactly as planned."""
    if family != 'typed_noi':
        return operands
    rates = [op for op in operands if isinstance(op, dict) and re.search(r"rate|per_sq|psf", str(op.get('field') or ''))]
    areas = [op for op in operands if isinstance(op, dict) and op.get('field') in _AREA_FIELDS]
    if len(rates) != 1 or len(areas) != 1:
        return operands
    text = ' '.join(unicodedata.normalize('NFKC', str(question or '')).split())
    folded = text.casefold()
    start = folded.find(_norm(rates[0].get('basis')))
    end = folded.find(_norm(areas[0].get('basis')), max(start, 0))
    if start < 0 or end < 0 or end - start > 90:
        return operands
    span = text[start:end + len(_norm(areas[0].get('basis')))]
    product = _per_area_product(span)
    if product is None:
        return operands
    merged = {'field': 'annual_operating_costs', 'basis': span, 'value': float(product)}
    return [op for op in operands if op is not rates[0] and op is not areas[0]] + [merged]


_PER_AREA_COST_FIELDS = frozenset({"annual_operating_costs", "service_charge", "annual_service_charge"})
_AREA_UNIT = r"(?:sq\.?\s*ft|sqft|square\s+f(?:ee|oo)t|sq\.?\s*m|sqm|square\s+met(?:re|er)s?)"


def _per_area_product(text):
    """Rate × area when one clause states both: "AED 15 per sq ft ... 750 sq ft" (same unit), else None."""
    text = str(text or "")
    rate = re.search(r"(?:aed\s*)?(\d[\d,]*(?:\.\d+)?)\s*(?:aed\s*)?(?:per|/|a)\s*(" + _AREA_UNIT + r")", text, re.I)
    if not rate:
        return None
    rest = text[:rate.start()] + " " + text[rate.end():]
    areas = re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(" + _AREA_UNIT + r")", rest, re.I)
    if len(areas) != 1:
        return None
    unit = lambda u: "m" if re.search(r"m(?:et|$)|sqm|sq\.?\s*m", u, re.I) else "ft"
    if unit(areas[0][1]) != unit(rate.group(2)):
        return None
    return _decimal(rate.group(1)) * _decimal(areas[0][0])


def rate_times_area(question):
    """ "AED 1,500 per sq ft on 850 sq ft" with no other figure: the buyer asks for the product, however it was planned.
    None when another number, a percentage or a monthly period could change what the total means."""
    text = unicodedata.normalize('NFKC', str(question or ''))
    figures = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    if len(figures) != 2 or '%' in text or re.search(r"\bmonth|\bpercent|\b(?:USD|EUR|GBP|INR)\b|[$€£₹]", text, re.I):
        return None
    total = _per_area_product(text)
    if not total:
        return None
    rate = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:aed\s*)?(?:per|/|a)\s*" + _AREA_UNIT, text, re.I)[1]
    area = figures[1] if figures[0] == rate else figures[0]
    unit = "sq m" if re.search(r"sq\.?\s*m|square\s+met", text, re.I) else "sq ft"
    return (f"**The total is AED {total:,.0f}.**\n\n"
            f"- **Calculation:** AED {rate} per {unit} × {area} {unit} = **AED {total:,.2f}**.\n"
            "- **What it covers:** The rate times the area only, before any fees or taxes.")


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


def _scenario_inputs(text):
    return re.sub(r'^.*?\b(?:gross|net)(?:\s+annual|\s+rental)*\s+yield\b[^?]*?\b(?:on|given)\s+', '', text, count=1)


def _parse(field, basis):
    basis = _role_text(basis)
    if field in {'annual_rent', 'monthly_rent', 'annual_collected_rent'}:
        basis = _scenario_inputs(basis)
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


def _net_yield_scenario(inputs, clauses):
    """Ground a single supplied rent, operating-cost total and purchase price."""
    if re.search(r'\b(?:excluding|except|some|one of|part of|plus|such as|e\.g\.|including only)\b', inputs, re.I):
        return None
    price = None
    cost_clauses = list(clauses)
    if trailing := re.search(r'\bat\s+((?:AED\s*)?' + _MONEY.pattern + r')\s*$', inputs, re.I):
        price = _parse('purchase_price', f'purchase price {trailing[1]}')
        cost_clauses[-1] = cost_clauses[-1].rsplit(trailing[0], 1)[0].strip()
    rent = {_parse('annual_rent', clause) for clause in cost_clauses} - {None}
    reported_costs = {_parse('annual_operating_costs', 'total ' + clause) for clause in cost_clauses} - {None}
    prices = {_parse('purchase_price', clause) for clause in cost_clauses} - {None}
    if price is not None:
        prices.add(price)
    if len(rent) != 1 or len(reported_costs) != 1 or len(prices) != 1 or len(list(_MONEY.finditer(inputs))) != 3:
        return None
    rent, costs, price = next(iter(rent)), next(iter(reported_costs)), next(iter(prices))
    if min(rent, costs) < 0 or price <= 0 or max(rent, costs, price) > Decimal('1e12'):
        return None
    noi = rent - costs
    return CalculationResult(f'**Net yield before purchase fees is {noi / price:.2%}**, assuming the stated rent is collected '
                             f'and the costs cover all annual operating expenses.\n\n'
                             f'- **Annual NOI:** AED {rent:,.2f} rent − AED {costs:,.2f} operating costs = **AED {noi:,.2f}**.\n'
                             f'- **Net yield:** AED {noi:,.2f} ÷ AED {price:,.2f} purchase price × 100 = **{noi / price:.2%}**.\n'
                             '- **What it means:** Vacancy or extra operating costs would reduce what the property earns before financing.')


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
    operands = _merge_rate_and_area(question, decision.get('operands') or [], family)
    allowed = {
        'typed_gross_yield': {'purchase_price','annual_rent','monthly_rent'},
        'typed_noi': {'purchase_price','annual_collected_rent','annual_operating_costs','acquisition_fees'},
        'typed_unit_price': {'purchase_price','area_sqft','area_sqm'},
        'typed_compound_growth': {'purchase_price','growth_rate_pct','years'},
    }[family]
    observed, spans = {}, []
    normalized = _norm(question)
    inputs = _scenario_inputs(normalized)
    clauses = [c.strip() for c in re.split(r'[.!?;।](?!\d)|,(?!\d)|\b(?:and|और)\b', inputs) if c.strip()]
    if family == 'typed_gross_yield':
        # A short operand quote can omit its role. Split joined receipts only
        # when each side independently establishes a different, complete role.
        receipts = []
        for clause in clauses:
            parts = re.split(r'\s+with\s+', clause)
            if len(parts) == 2:
                roles = [{key for key in allowed if _parse(key, part) is not None} for part in parts]
                if all(len(keys) == 1 for keys in roles) and 'purchase_price' in (roles[0] ^ roles[1]):
                    receipts.extend(parts)
                    continue
            receipts.append(clause)
        clauses = receipts
    conditional_income = set()

    def bind(field, text):
        value = _parse(field, text)
        if value is not None:
            return value
        if (family != 'typed_gross_yield' or field not in {'annual_rent', 'monthly_rent'}
                or not _CASH_INFLOW.search(text) or _OTHER_INFLOW.search(normalized)):
            return None
        # In a single gross-yield scenario, an explicit recurring receipt can be
        # used conditionally. It is not certified as rent when the buyer left that unstated.
        return _parse(field, 'rent ' + text)
    if (family == 'typed_noi' and decision.get('requested_metric') in {'net_yield', 'net_rental_yield'}
            and inputs != normalized and re.search(r'\bbefore (?:purchase|closing|acquisition) fees\b', normalized, re.I)):
        if scenario := _net_yield_scenario(inputs.rstrip(' .?'), clauses):
            return scenario
    try:
        for op in operands:
            field, basis, value = op.get('field'), op.get('basis'), op.get('value')
            parse_field = field
            if field == 'annual_rent' and field not in allowed and 'annual_collected_rent' in allowed:
                field = 'annual_collected_rent'  # the same stated yearly rent; it is read as the buyer's rent
            span = _norm(basis)
            if (field not in allowed or field in observed or not span or type(value) not in {int,float}):
                return CalculationResult(None, 'unverified_or_conflicting_operand')
            anchored = _grounded_span(normalized, span)
            parsed = bind(parse_field, basis) if anchored else None
            # Reconstruct a source receipt from the original text when the model
            # quoted only a number or translated the operand. Never trust the
            # translated role or a model-generated numeric value by itself.
            candidates = [(c, n) for c in clauses if (n := bind(parse_field, c)) is not None]
            if len({n for _, n in candidates}) > 1:
                return CalculationResult(None, 'conflicting_source_operands')
            if parsed is None:
                matches = [(c,n) for c,n in candidates if n == _decimal(value)
                           and (not anchored or (span in c and _grounded_span(c,span)))]
                if len(matches) == 1:
                    span, parsed = matches[0]
            if parsed is None and family == 'typed_gross_yield' and field in {'annual_rent', 'monthly_rent'} and anchored:
                role_basis = _scenario_inputs(_role_text(basis))
                if (not candidates and not (_ANNUAL.search(role_basis) or _MONTHLY.search(role_basis))
                        and _parse('annual_rent', 'annual ' + role_basis) == _decimal(value)):
                    continue  # The amount is grounded. Its period still needs confirmation.
            if parsed is None and anchored and (at := normalized.find(span)) >= 0:
                # The quote may stop short of its role word ("rent it for | AED 85,000 a year"): read the few words
                # just before the same span in the buyer's own text. The amount itself must still match exactly.
                lead = normalized[max(0, at - 24):at]
                lead = re.split(r"\d[\d,.]*\s*(?:m|k|million|thousand)?\b", lead)[-1]  # no other amount
                if (near := bind(parse_field, lead + span)) is not None and near == _decimal(value):
                    parsed = near
            if parsed is None and anchored and field in _PER_AREA_COST_FIELDS:
                # "AED 15 per sq ft ... on 750 sq ft": the cost is rate × area, both written by the buyer.
                product = _per_area_product(basis)
                if product is not None and product == _decimal(value):
                    parsed = product
                    candidates = [(c, n) for c, n in candidates if not (span in _norm(c) or _norm(c) in span)]
            if (parsed is None or not parsed.is_finite() or not _decimal(value).is_finite() or parsed != _decimal(value)
                    or abs(parsed) > Decimal('1e12') or any(span in t or t in span for t in spans)
                    or any(n != parsed for _, n in candidates)):
                return CalculationResult(None, 'unverified_or_conflicting_operand')
            observed[field] = parsed
            spans.append(span)
            if _parse(parse_field, span) is None:
                conditional_income.add(field)
    except (InvalidOperation, TypeError, AttributeError, ValueError, OverflowError):
        return CalculationResult(None, 'unverified_or_conflicting_operand')
    if family == 'typed_gross_yield':
        for field in allowed - observed.keys():
            # Do not infer a receipt's role when the semantic plan omitted it.
            candidates = {(clause, n) for clause in clauses if (n := _parse(field, clause)) is not None}
            if len(candidates) == 1:
                clause, value = next(iter(candidates))
                if abs(value) <= Decimal('1e12') and not any(clause in span or span in clause for span in spans):
                    observed[field] = value
                    spans.append(clause)
    # Every family has a fixed required input contract, including explicit units.
    if observed.get('purchase_price', 0) <= 0:
        return CalculationResult(None, 'purchase_price_missing_or_invalid')
    price = observed['purchase_price']
    def aed(x): return f'AED {x:,.2f}'
    from app.answers.public_language import wants_one_sentence

    one_sentence = wants_one_sentence(question)
    with localcontext() as ctx:
        ctx.prec = 36
        if family == 'typed_gross_yield':
            rent_fields = {'annual_rent','monthly_rent'} & observed.keys()
            if len(rent_fields) != 1:
                if not rent_fields:
                    rents = {amount for clause in clauses
                             if not (_ANNUAL.search(clause) or _MONTHLY.search(clause))
                             and (amount := _parse('annual_rent', 'annual ' + clause)) is not None}
                    if len(rents) == 1:
                        rent = next(iter(rents))
                        if 0 <= rent <= Decimal('1e12'):
                            return CalculationResult(None, f'rent_period_required:{rent}:{price}')
                return CalculationResult(None, 'rent_amount_or_period_missing_or_conflicting')
            key = next(iter(rent_fields)); rent = observed[key]
            if rent < 0:
                return CalculationResult(None, 'rent_amount_invalid')
            annual = rent * 12 if key == 'monthly_rent' else rent
            assumption = 'If the stated receipts are gross rental income, ' if key in conditional_income else ''
            if one_sentence:
                return CalculationResult(f'{assumption}**gross annual rental yield is {annual/price:.2%}** '
                                         f'({aed(annual)} annual rent ÷ {aed(price)} purchase price × 100).')
            monthly = f'- **Annual rent:** {aed(rent)} × 12 months = {aed(annual)}.\n' if key == 'monthly_rent' else ''
            return CalculationResult(f'{assumption}**Gross annual rental yield: {annual/price:.2%}.**\n\n' + monthly
                + f'- **Calculation:** {aed(annual)} annual rent ÷ {aed(price)} purchase price × 100 = **{annual/price:.2%}**.\n'
                + '- **What it means:** This is rent relative to the purchase price before vacancy and operating costs. Those costs are needed for net yield, and debt payments affect cash flow separately.')
        if family == 'typed_noi':
            if not {'annual_collected_rent','annual_operating_costs'} <= observed.keys() or min(observed.values()) < 0:
                return CalculationResult(None, 'collected_rent_or_total_annual_costs_missing')
            rent, costs = observed['annual_collected_rent'], observed['annual_operating_costs']; noi = rent - costs
            from app.answers.finance_calc import explain_noi

            return CalculationResult(explain_noi(rent, costs, price, noi, fees=observed.get('acquisition_fees'),
                                                 one_sentence=one_sentence, aed=aed))
        if family == 'typed_unit_price':
            sizes = {'area_sqft','area_sqm'} & observed.keys()
            if len(sizes) != 1:
                return CalculationResult(None,'floor_area_missing_or_conflicting')
            key = next(iter(sizes)); area = observed[key]
            if area <= 0:
                return CalculationResult(None,'floor_area_invalid')
            sqft = area if key == 'area_sqft' else area / Decimal('0.09290304')
            sqm = area if key == 'area_sqm' else area * Decimal('0.09290304')
            lead = f'**{aed(price/sqft)} per sq ft and {aed(price/sqm)} per sq m**'
            if one_sentence:
                return CalculationResult(f'{lead}, using {aed(price)} divided by the stated floor area.')
            return CalculationResult(f'{lead}.\n\n- **Calculation:** Divide {aed(price)} by {sqft:,.2f} sq ft or {sqm:,.2f} sq m.\n'
                                     '- **What it means:** Compare properties using the same area definition, such as the registered floor area.')
        if not {'growth_rate_pct','years'} <= observed.keys():
            return CalculationResult(None,'growth_rate_or_period_missing')
        rate, years = observed['growth_rate_pct'], observed['years']
        if not (-100 < rate <= 1000 and 0 < years <= 100 and years == years.to_integral_value()):
            return CalculationResult(None,'growth_rate_or_period_invalid')
        value = price * (1+rate/100)**int(years)
        formula = f'{aed(price)} × (1 + {rate}%)^{int(years)}'
        if one_sentence:
            return CalculationResult(f'**Hypothetical exit value is {aed(value)}**, calculated as {formula} before costs and taxes.')
        return CalculationResult(f'**Hypothetical exit value: {aed(value)}.**\n\n- **Calculation:** {formula} = {aed(value)}.\n'
                                 '- **What it means:** Each year’s growth applies to the previous year’s value. The scenario excludes costs and taxes. Actual future sale prices remain unknown, and a realized return also depends on cash flows.')


def calculation_clarification(issue):
    if issue and issue.startswith('rent_period_required:'):
        rent, price = map(Decimal, issue.split(':')[1:])
        return (f"If AED {rent:,.0f} is annual rent, gross yield is **{rent / price:.2%}**. "
                f"If it is monthly rent, annualized gross yield is **{12 * rent / price:.2%}**. "
                "Which rent period did you mean?")
    return None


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
