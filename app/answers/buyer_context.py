"""Source-grounded personal requirements, independent of transient market tasks.

The existing semantic planner selects roles. This module verifies source quotes,
normalizes explicit numeric edits, and never turns model suggestions into facts.
"""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import re
import unicodedata

FIELDS = ('purpose', 'budget_aed', 'budget_basis', 'bedrooms', 'property_type',
          'work_destination', 'school_destination', 'possession_deadline',
          'transport', 'school_transport', 'readiness', 'other_requirement')
LABELS = dict(zip(FIELDS, ('Purpose', 'Maximum budget', 'Budget basis', 'Bedrooms',
    'Property type', 'Work destination', 'School destination', 'Possession deadline',
    'Transport', 'School transport', 'Readiness', 'Other requirement')))
ACTIONS = ('update', 'recall', 'feasibility', 'screen')
_MONEY = re.compile(r'(?<![\w.])(?:AED\s*)?(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|[mk])?\b', re.I)
_WORDS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), range(13)))


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', str(s or '')).casefold().split())


def contains_span(text, span):
    needle = norm(span)
    return bool(needle and re.search(r'(?<!\w)' + re.escape(needle) + r'(?!\w)', norm(text)))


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
    if re.search(r'\b(?:USD|EUR|GBP|INR|dollars?|rupees?|euros?)\b|[$€£₹%]', quote, re.I):
        return None
    hits = list(_MONEY.finditer(quote))
    if len(hits) != 1:
        return None
    try:
        n = Decimal(hits[0][1].replace(',', '')) * {'m':1000000,'million':1000000,'k':1000,'thousand':1000,None:1}[hits[0][2].lower() if hits[0][2] else None]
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
        nums += [_WORDS[w] for w in re.findall(r'\b\w+\b', norm(quote)) if w in _WORDS]
        if re.search(r'\bstudio\b', quote, re.I): nums.append(0)
        try: supplied = int(value)
        except (ValueError, TypeError): return None
        return supplied if nums == [supplied] and 0 <= supplied <= 20 else None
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
    """All-or-nothing merge. A conflicting or ungrounded edit leaves state unchanged."""
    state = deepcopy(previous or {})
    if not isinstance(updates, list): return state, 'Invalid buyer requirement updates.'
    seen = set()
    for item in updates:
        if not isinstance(item, dict): return deepcopy(previous or {}), 'Invalid buyer requirement update.'
        field, op, quote, value = (item.get(k) for k in ('field','operation','quote','value'))
        if field not in FIELDS or field in seen or op not in {'set','clear','increase','decrease'} or not isinstance(quote,str) or not contains_span(question, quote):
            return deepcopy(previous or {}), 'Please confirm the requirement change; I could not match it to your message.'
        seen.add(field)
        if op == 'clear':
            state.pop(field,None); continue
        checked = _value(field,quote,value)
        if checked is None:
            return deepcopy(previous or {}), f'Please confirm {LABELS[field].lower()}; the proposed value could not be matched to your message.'
        if op in {'increase','decrease'}:
            prior = state.get(field,{}).get('value')
            if field != 'budget_aed' or type(prior) is not int:
                return deepcopy(previous or {}), 'Please confirm the existing budget and the amount of the change.'
            checked = prior + (checked if op=='increase' else -checked)
            if checked <= 0: return deepcopy(previous or {}), 'Please confirm a positive revised budget.'
        state[field] = {'value':checked,'quote':quote.strip()}
    return state,None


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


def context_action(memory, question, plan):
    """Apply explicitly planned buyer updates; never absorb unrelated tasks.

    Existing explicit buyer briefs continue through their established executor.
    Returns (state, mode, error). No generated answer is used as memory evidence.
    """
    if memory is None or not plan or getattr(memory,'buyer_brief',None): return None,None,None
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
    allowed={'update':{'brief_create','brief_update','acknowledge','feasibility','guidance'},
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
    if not error and not plan.get('buyer_context_hypothetical'):
        memory.buyer_context=state
    return state,mode,error


def guidance(state, *, candidates=(), resolve=None, browse=None, candidate_requested=False):
    """Use saved requirements; any candidate is only a historical screening lead."""
    lines=[render_context(state), '', '**Next checks**']
    val=lambda field: state.get(field,{}).get('value')
    cap,beds=val('budget_aed'),val('bedrooms')
    basis=norm(val('budget_basis'))
    all_in=bool(re.search(r'all[- ]?in|\bincluding\b|\binclusive\b',basis)) and not bool(re.search(r'\b(?:excluding|without|not including)\b',basis))
    price_cap=cap*100//102 if cap and all_in else cap
    if cap and all_in:
        lines.append(f'- Conditional purchase-price ceiling: AED {price_cap:,} if the buyer pays a 2% registration share, before other fees. Confirm all costs; this is not an all-in approval.')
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
                mapped = {'flat':'apartment','flats':'apartment','apartment':'apartment','apartments':'apartment','villa':'villa','villas':'villa','townhouse':'townhouse','townhouses':'townhouse'}.get(norm(typ))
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
