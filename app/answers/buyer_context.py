"""Source-grounded personal requirements, independent of transient market tasks.

The existing semantic planner selects roles. This module verifies source quotes,
normalizes explicit numeric edits, and never turns model suggestions into facts.
"""
from copy import deepcopy
from collections import Counter
from decimal import Decimal, InvalidOperation
import re
import unicodedata

from app.answers.chat_language import AMOUNT_SCALES, BEDROOM_NUMBERS, _SCALES

FIELDS = ('purpose', 'budget_aed', 'budget_basis', 'bedrooms', 'property_type',
          'work_destination', 'school_destination', 'possession_deadline',
          'transport', 'school_transport', 'readiness', 'location', 'other_requirement')
LABELS = dict(zip(FIELDS, ('Purpose', 'Maximum budget', 'Budget basis', 'Bedrooms',
    'Property type', 'Work destination', 'School destination', 'Possession deadline',
    'Transport', 'School transport', 'Readiness', 'Preferred location', 'Other requirement')))
ACTIONS = ('update', 'recall', 'feasibility', 'screen')
_MONEY = re.compile(rf'(?<![\w.])(?:AED\s*)?(\d[\d,]*(?:\.\d+)?)(?:\s*({_SCALES}))?(?![\w\u0900-\u0963])', re.I)
# Python's \w separates Devanagari vowel signs from their consonants.
_WORDS = re.compile(r'[\w\u0900-\u0963]+')
_PROPERTY_TYPES = {'apartment': 'apartment', 'apartments': 'apartment', 'flat': 'apartment', 'flats': 'apartment',
                   'villa': 'villa', 'villas': 'villa', 'townhouse': 'townhouse', 'townhouses': 'townhouse',
                   'फ्लैट': 'apartment', 'फ़्लैट': 'apartment', 'अपार्टमेंट': 'apartment',
                   'विला': 'villa', 'विलाज़': 'villa', 'टाउनहाउस': 'townhouse'}


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', str(s or '')).casefold().split())


def references_buyer_requirements(question):
    return bool(re.search(r"\b(?:my|our)\s+(?:current\s+)?(?:requirements|preferences|criteria|needs)\b"
                          r"|\bwhat\s+(?:i|we)(?:['’]ve|\s+have)?\s+(?:already\s+)?(?:told\s+you|said|shared|mentioned)\b",
                          question or '', re.I))


def contains_span(text, span):
    needle = norm(span)
    return bool(needle and re.search(r'(?<!\w)' + re.escape(needle) + r'(?!\w)', norm(text)))


def property_type_value(value):
    return _PROPERTY_TYPES.get(norm(value))


def residence_goal(value):
    purpose = re.sub(r'[_-]+', ' ', norm(value))
    if purpose == 'investment':
        return 'invest'
    if re.search(r'\b(?:not|never|rather than)\b', purpose):
        return None
    if re.search(r'\b(?:family|personal use|own use|owner occup\w*|primary residence|personal residence|live (?:in|there)|our home|my home)\b', purpose):
        return 'family'
    return None


def purchase_context_values(context):
    """Map confirmed buyer vocabulary to the existing purchase-task slots."""
    values = {key: item.get('value') for key, item in (context or {}).items() if isinstance(item, dict)}
    ready = norm(values.get('readiness'))
    return {
        'beds': values.get('bedrooms'),
        'budget_aed': values.get('budget_aed'),
        'home_type': property_type_value(values.get('property_type')),
        'ready': True if ready in {'ready', 'completed', 'ready only', 'completed only', 'ready-only', 'ready to move in'} else None,
        'goal': residence_goal(values.get('purpose')),
    }


def bind_purchase_context(decision, memory, state, question=None):
    """Carry requirements for an explicit continuation of a purchase task."""
    action, relation = decision.get('requested_action'), decision.get('task_relation')
    if (action not in {'search', 'recommend'} or relation == 'new'
            or decision.get('subject') not in {None, 'area', 'unspecified'}
            or decision.get('information_source') == 'conversation'
            or decision.get('buyer_context_hypothetical')):
        return decision
    if not (relation == 'continue' or decision.get('scope') == 'continue'
            or relation == 'switch' and decision.get('result_mode') == 'reuse'):
        return decision
    prior_purchase = state.get('action') in {'search', 'recommend'}
    context = getattr(memory, 'buyer_context', None) or {}
    if not prior_purchase and decision.get('scope') != 'continue' and not (
            relation == 'continue' and context and state.get('action') in {None, 'clarify', 'general'}):
        return decision

    bound = dict(decision)
    confirmed = purchase_context_values(context)
    prior = {key: state.get(slot) for key, slot in {
        'beds': 'beds', 'budget_aed': 'budget_aed', 'home_type': 'search_property_type',
        'ready': 'ready_only', 'goal': 'goal',
    }.items()} if prior_purchase else {}
    edits = {item['field'] for item in decision.get('constraints') or () if item.get('operation') != 'keep'}
    for key, field in {'beds': 'bedrooms', 'budget_aed': 'budget_aed', 'home_type': 'property_type',
                       'ready': 'ready', 'goal': 'purpose'}.items():
        if field in edits or bound.get(key) is not None or key == 'goal' and decision.get('purpose'):
            continue
        value = confirmed['goal'] if key == 'goal' and confirmed['goal'] else prior.get(key)
        if value is None:
            value = confirmed[key]
            if key == 'budget_aed' and re.search(r'all[- ]?in|including|inclusive', norm((context.get('budget_basis') or {}).get('value'))):
                value = None  # A total-cost budget is not a verified purchase-price ceiling.
        if value is not None:
            bound[key] = value
    if prior_purchase and confirmed['budget_aed'] is not None and state.get('budget_aed') == confirmed['budget_aed']:
        from app.answers.intent_route import parse_budget_aed

        cap_edits = [item for item in bound.get('constraints') or () if item.get('field') == 'budget_aed']
        if (question and parse_budget_aed(question) is None and (_amount(question) or 0) < 10_000
                and all(item.get('operation') in {'keep', 'set', 'lt', 'lte'} for item in cap_edits)):
            bound['budget_aed'] = confirmed['budget_aed']
            if cap_edits:
                bound['constraints'] = [
                    {**item, 'value': str(confirmed['budget_aed'])} if item.get('field') == 'budget_aed' else item
                    for item in bound['constraints']
                ]
    if prior_purchase and not bound.get('place') and not any(
            entity.get('kind') == 'area' and entity.get('role') in {'target', 'replace'}
            for entity in decision.get('entities') or ()):
        bound['place'] = state.get('place')
    return bound


def update_active_purchase(memory, previous, current):
    """Apply confirmed personal edits to an active purchase, leaving other tasks alone."""
    if not hasattr(memory, 'get_dialogue_state') or not hasattr(memory, 'set_dialogue_state'):
        return
    state = memory.get_dialogue_state()
    if state.get('action') not in {'search', 'recommend'}:
        return
    values = purchase_context_values(current)
    changes = {}
    for field, (key, slot) in {
        'budget_aed': ('budget_aed', 'budget_aed'), 'bedrooms': ('beds', 'beds'),
        'property_type': ('home_type', 'search_property_type'), 'readiness': ('ready', 'ready_only'),
        'purpose': ('goal', 'goal'),
    }.items():
        if previous.get(field) == current.get(field):
            continue
        if field == 'budget_aed' and re.search(r'all[- ]?in|including|inclusive', norm((current.get('budget_basis') or {}).get('value'))):
            continue  # The active price ceiling can't be replaced with an all-in total.
        value = values[key]
        if value is not None or field not in current:
            changes[slot] = value
    if not changes or all(state.get(key) == value for key, value in changes.items()):
        return
    if changes.get('budget_aed') is not None:
        changes.update(strict_budget=True, search_budget_operator=state.get('search_budget_operator') or 'lte')
    elif 'budget_aed' in changes:
        changes.update(strict_budget=False, search_budget_operator=None)
    browse = getattr(memory, 'project_browse', None)
    reset_cursor = bool(set(changes) - {'goal'})
    updates = {**state, **changes}
    if reset_cursor:
        updates.update(exclude_names=[], offset=0, last_result=None)
    memory.set_dialogue_state(updates)
    if browse and reset_cursor and browse['scope'].get('place') == state.get('place'):
        pages = browse['pages']
        memory.project_browse = {'scope': memory.get_dialogue_state(), 'pages': pages, 'cursor_start': len(pages)}

def schema_fields():
    return {
        'buyer_context_action': {'type': ['string', 'null'], 'enum': [*ACTIONS, None]},
        'buyer_updates': {'type': 'array', 'items': {'type':'object','properties':{
            'field': {'type':'string','enum':list(FIELDS)},
            'operation': {'type':'string','enum':['set','clear','increase','decrease']},
            'quote': {'type':'string'}, 'value': {'type':'string'}},
            'required':['field','operation','quote','value'], 'additionalProperties':False}},
        'buyer_candidates': {'type':'array','items':{'type':'string'}},
        'buyer_context_hypothetical': {'type':['boolean','null']},
    }


def _amount(quote):
    if re.search(r'\b(?:USD|EUR|GBP|INR|dollars?|rupees?|euros?)\b|[$€£₹%]|रुपय|रुपए|डॉलर|यूरो|प्रतिशत', quote, re.I):
        return None
    hits = list(_MONEY.finditer(quote))
    if len(hits) != 1:
        return None
    try:
        n = Decimal(hits[0][1].replace(',', '')) * AMOUNT_SCALES.get((hits[0][2] or '').casefold(), 1)
    except (InvalidOperation, KeyError):
        return None
    return int(n) if n.is_finite() and n > 0 and n == n.to_integral_value() else None


def _value(field, quote, value):
    if field == 'budget_aed':
        try: supplied = int(value)
        except (ValueError, TypeError): return None
        return supplied if _amount(quote) == supplied else None
    if field == 'bedrooms':
        nums = [int(n) for n in re.findall(r'\b(\d+)\b', quote)]
        words = _WORDS.findall(norm(quote))
        nums += [BEDROOM_NUMBERS[w] for w in words if w in BEDROOM_NUMBERS]
        if {'studio', 'स्टूडियो'} & set(words): nums.append(0)
        try: supplied = int(value)
        except (ValueError, TypeError): return None
        return supplied if nums == [supplied] and 0 <= supplied <= 20 else None
    if field == 'property_type' and (kind := property_type_value(value)):
        words = _WORDS.findall(norm(quote))
        kinds = {found for word in words if (found := property_type_value(word))}
        excluded = {'no', 'not', 'exclude', 'excluding', 'without', 'except', 'avoid', 'नहीं', 'मत', 'नही', 'nahi', 'nahin'}
        if kinds == {kind} and not excluded.intersection(words):
            return kind
        return None
    # Permit equivalent planner labels for a clearly stated residential purpose.
    # Do not require a user to repeat an explicit fact merely because the planner
    # emitted a canonical label; retain the original source wording as the fact.
    if field == 'purpose':
        canonical = re.sub(r'[_-]+', ' ', norm(value))
        family = {'family', 'family home', 'family use', 'personal', 'personal use',
                  'own use', 'owner occupation', 'owner occupied', 'primary residence',
                  'end use', 'end user', 'self use', 'personal residence'}
        residential = re.search(r'\b(?:family|own use|personal use|primary residence|live (?:in|there)|our home|my home)\b', norm(quote))
        conflict = re.search(r'\b(?:not|never|rather than|investment|rental income|rent out|let out)\b', norm(quote))
        if canonical in family and residential and not conflict:
            return quote.strip()
    # For prose facts keep the buyer's actual words, not an invented normalized fact.
    if isinstance(value, str) and norm(value) and contains_span(quote, value):
        return value.strip()
    return None


def apply_updates(previous, question, updates):
    """Merge independently grounded edits and report every rejected field."""
    state = deepcopy(previous or {})
    if not isinstance(updates, list): return state, 'Invalid buyer requirement updates.'
    repeated = Counter(item.get('field') for item in updates if isinstance(item, dict) and isinstance(item.get('field'), str))
    errors = []
    for item in updates:
        if not isinstance(item, dict):
            errors.append('Invalid buyer requirement update.')
            continue
        field, op, quote, value = (item.get(k) for k in ('field','operation','quote','value'))
        if field not in FIELDS or op not in {'set','clear','increase','decrease'} or not isinstance(quote,str) or not contains_span(question, quote):
            errors.append('Please confirm the requirement change; I could not match it to your message.')
            continue
        if repeated[field] > 1:
            errors.append(f'Please confirm one change for {LABELS[field].lower()}.')
            continue
        if op == 'clear':
            state.pop(field,None); continue
        checked = _value(field,quote,value)
        if checked is None:
            errors.append(f'Please confirm {LABELS[field].lower()}; the proposed value could not be matched to your message.')
            continue
        if op in {'increase','decrease'}:
            prior = state.get(field,{}).get('value')
            if field != 'budget_aed' or type(prior) is not int:
                errors.append('Please confirm the existing budget and the amount of the change.')
                continue
            checked = prior + (checked if op=='increase' else -checked)
            if checked <= 0:
                errors.append('Please confirm a positive revised budget.')
                continue
        state[field] = {'value':checked,'quote':quote.strip()}
    return state, ' '.join(dict.fromkeys(errors)) or None


def render_context(state, *, budget_only=False):
    fields = ('budget_aed','budget_basis') if budget_only else FIELDS
    lines = ['**Your current requirements**']
    for field in fields:
        if field not in state: continue
        value = state[field]['value']
        if field=='budget_aed': value=f'AED {value:,}'
        if field=='bedrooms' and value==0: value='Studio'
        lines.append(f'- {LABELS[field]}: {value}')
    return '\n'.join(lines) if len(lines)>1 else 'I do not have a confirmed requirement for that in this buyer context.'


def confirmed_preference_update(memory, question):
    """Ground narrow edits to an existing brief directly in a statement or a stated choice."""
    from app.answers.intent_route import _READY_HOME, _property_type_from_text, parse_bedrooms
    from app.retrieval.propai_catalog import known_dubai_label

    previous = getattr(memory, 'buyer_context', None)
    if not previous or getattr(memory, 'buyer_brief', None):
        return None
    text = question.strip()
    location = previous.get('location') or {}
    alternatives = [known_dubai_label(part) for part in re.split(r'\s+or\s+|,', str(location.get('value') or ''), flags=re.I)]
    choice = known_dubai_label(text)
    if choice and choice in alternatives and len(set(alternatives) - {None}) > 1:
        updates = {'location': {'value': choice, 'quote': text}}
    else:
        if ('?' in text or not re.match(r'^(?:i|we)\s+prefer\b', text, re.I)
                or re.search(r'\b(?:if|unless|not|avoid|without|except|find|show|compare|recommend)\b', text, re.I)):
            return None
        beds = parse_bedrooms(text)
        home = _property_type_from_text(text)
        if len(beds) != 1 or not home:
            return None
        updates = {field: {'value': value, 'quote': text} for field, value in (('bedrooms', beds[0]), ('property_type', home))}
        if ready := _READY_HOME.search(text):
            updates['readiness'] = {'value': ready[0], 'quote': text}
        # Bind only explicit disjunctions of verified locations from the preference statement.
        tail = re.search(r'\bin\s+([^.!?]+)[.!]?$', text, re.I)
        if tail:
            places = [known_dubai_label(part) for part in re.split(r'\s+or\s+|,', tail[1], flags=re.I)]
            if all(places):
                updates['location'] = {'value': ' or '.join(places), 'quote': tail[1]}
    current = {**previous, **updates}
    memory.buyer_context = current
    update_active_purchase(memory, previous, current)
    return current


def remember_stated_purchase_brief(memory, question):
    """Save a stated personal purchase budget even when the turn also asks for help."""
    from app.answers.intent_route import _property_type_from_text, parse_bedrooms, parse_budget_aed

    if getattr(memory, 'buyer_brief', None) or re.search(r'\b(?:if|hypothetical|rent|rental|per month|per year)\b', question, re.I):
        return
    budget_clause = re.search(r'\b(?:my|our)\s+(?:purchase\s+)?budget\b[^,.!?\d]*\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|m|k)\b)?', question, re.I)
    purpose = re.search(r'\b(?:my|our)\s+family\b|\b(?:our|my) own home\b', question, re.I)
    home = _property_type_from_text(question)
    amount = parse_budget_aed(budget_clause[0]) if budget_clause else None
    if not (purpose and residence_goal(question) == 'family' and home and amount and amount >= 10_000):
        return
    previous = getattr(memory, 'buyer_context', None) or {}
    current = {**previous, 'purpose': {'value': purpose[0], 'quote': purpose[0]},
               'budget_aed': {'value': amount, 'quote': budget_clause[0]},
               'property_type': {'value': home, 'quote': question}}
    if len(beds := parse_bedrooms(question)) == 1:
        current['bedrooms'] = {'value': beds[0], 'quote': question}
    if basis := re.search(r'\b(?:all[- ]?in|(?:including|excluding)\s+(?:all\s+)?(?:fees|closing costs))\b', question, re.I):
        current['budget_basis'] = {'value': basis[0], 'quote': basis[0]}
    memory.buyer_context = current
    update_active_purchase(memory, previous, current)


def context_action(memory, question, plan):
    """Apply explicitly planned buyer updates; never absorb unrelated tasks.

    Existing explicit buyer briefs continue through their established executor.
    Returns (state, mode, error). No generated answer is used as memory evidence.
    """
    if memory is None or not plan or getattr(memory,'buyer_brief',None): return None,None,None
    if str(plan.get('route') or '').startswith('brief_'):
        return None,None,None
    mode=plan.get('buyer_context_action')
    action=plan.get('requested_action')
    previous=getattr(memory,'buyer_context',None) or {}
    # Recall is a semantic operation already established by the primary plan;
    # do not require a redundant auxiliary selector when it explicitly requests
    # only requirements/budget and the stored context is available.
    fields = set(plan.get('recall_fields') or [])
    # An explicit current-requirements recall is fully answerable from the
    # saved buyer state, even when the planner omitted its redundant fields.
    personal_recall = bool(re.search(r'\b(?:my|our)\s+(?:current\s+)?(?:requirements|preferences|criteria|needs|budget)\b', question or '', re.I))
    past_or_other = bool(re.search(r'\b(?:original|initial|first|earlier|previous|before|history|changed|changes|superseded)\b', question or '', re.I))
    if (previous and action in {'recall','brief_review'} and personal_recall and not past_or_other
            and not plan.get('buyer_updates') and not plan.get('secondary_actions') and not plan.get('actions')):
        mode = 'recall'
        # The original user wording, not the optional planner selector, owns
        # the request for current personal facts. Leave other recall routes alone.
        plan = {**plan, 'history': False, 'recall_fields': ['budget'] if re.search(r'\b(?:my|our)\s+(?:current\s+)?budget\b', question, re.I) and not re.search(r'\b(?:requirements|preferences|criteria|needs)\b', question, re.I) else ['requirements']}
        fields = set(plan['recall_fields'])
    if (mode is None and previous and action in {'recall','brief_review'}
            and fields and fields <= {'requirements','budget'}
            and not plan.get('history') and not plan.get('buyer_updates')
            and not plan.get('secondary_actions') and not plan.get('actions')):
        mode = 'recall'
    if mode not in ACTIONS: return None,None,None
    # Only personal guidance, recall or brief operations may render this path.
    allowed={'update':{'brief_create','brief_update','acknowledge'},
             'recall':{'recall','brief_review'},'feasibility':{'feasibility','guidance','recommend'},
             'screen':{'recommend','feasibility','guidance','area_comparison'}}
    updates=plan.get('buyer_updates') or []
    if action not in allowed[mode]: return None,None,None
    if mode=='recall' and (updates or plan.get('history') or set(plan.get('recall_fields') or [])-{'requirements','budget'}):
        return None,None,None
    if not previous and not updates: return None,None,None
    if mode == 'update' and not updates:
        return previous, mode, 'Which requirement should I change? I have kept your existing requirements unchanged.'
    state,error=apply_updates(previous,question,updates)
    if not plan.get('buyer_context_hypothetical'):
        memory.buyer_context=state
        if mode == 'update':
            update_active_purchase(memory, previous, state)
    return state,mode,error


def guidance(state, *, candidates=(), resolve=None, browse=None, candidate_requested=False):
    """Use saved requirements; any candidate is only a historical screening lead."""
    lines=[render_context(state), '', '**Next checks**']
    val=lambda field: state.get(field,{}).get('value')
    cap,beds=val('budget_aed'),val('bedrooms')
    basis=norm(val('budget_basis'))
    all_in=bool(re.search(r'all[- ]?in|\bincluding\b|\binclusive\b',basis)) and not bool(re.search(r'\b(?:excluding|without|not including)\b',basis))
    from app.answers.regulations import BUYER_DLD_FEE_PCT
    price_cap=cap*100//(100+BUYER_DLD_FEE_PCT) if cap and all_in else cap
    if cap and all_in:
        lines.append(f'- Conditional purchase-price ceiling: AED {price_cap:,} if you pay the full {BUYER_DLD_FEE_PCT}% DLD registration fee, as buyers usually do, before other fees. Confirm all costs; this is not an all-in approval.')
    elif cap: lines.append(f'- Keep the stated AED {cap:,} cap; confirm whether it covers closing costs.')
    if val('possession_deadline') or val('readiness'):
        lines.append('- Check completed homes and obtain dated evidence of vacant possession and transfer timing. A historical sale is not an available home.')
    if val('work_destination') or val('school_destination'):
        lines.append('- Test door-to-door access to both stated destinations at the actual travel times. A school bus must serve the exact address; verify its schedule and walking access to public transport.')
    if val('transport'):
        lines.append(f'- Transport requirement: {val("transport")}. Do not assume a private car or a verified commute.')
    # Proposed areas are not verified until resolved; no invented transit claims.
    checked=[]
    for name in list(dict.fromkeys(n for n in candidates if isinstance(n,str) and n.strip()))[:2]:
        try: match=resolve(name) if resolve else None
        except Exception: match=None
        if not match or match in checked: continue
        checked.append(match)
        label,level=match
        text=f'- **{label}**: candidate for route checks, not a confirmed match.'
        if browse and price_cap and beds is not None:
            filters={'communities':[label],'catalog_place_level':level,'bedrooms':beds,'max_price':price_cap,'strict_budget':True}
            if val('possession_deadline') or norm(val('readiness')) in {'ready','completed','ready only','completed only','ready-only'}: filters['ready_only']=True
            if typ := val('property_type'):
                mapped = property_type_value(typ)
                if not mapped:
                    lines.append(text+' The requested property type could not be mapped safely for a price screen.')
                    continue
                filters['property_types']=[mapped]
            try:
                _,total,_=browse(filters,limit=1,sort='cheapest')
                if type(total) is int and total>=0: text+=f' Historical price screen: {total} projects; not current unit availability.'
            except Exception: text+=' Historical price lookup unavailable.'
        lines.append(text)
    if (candidate_requested or candidates) and len(checked)<2: lines.append('I have not established two distinct catalog candidates from this request; any ranking would be premature.')
    lines.append('A final recommendation requires verified asking prices, occupancy, and actual route evidence; the stated constraints remain in force.')
    return '\n'.join(lines)
