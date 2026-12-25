"""Bounded whole-request guards for shared constraints and evidence.

No external calls, model calls, or database access here. Callers supply the
existing catalog/query functions. Return None for requests outside these forms.
A catalog match is never treated as official registration or live availability.
"""
from datetime import timedelta
from decimal import Decimal
import re

from app.answers.compound_inputs import _SCALE, _money, _unique
from app.answers.public_language import wants_one_sentence
from app.answers.regulations import BUYER_DLD_FEE_PCT

_DLD_URL = 'https://dubailand.gov.ae/en/eservices/property-sale-registration'
_REGISTRATION = re.compile(
    r'^\s*(?:please\s+)?(?:is|was)\s+(?:the project\s+)?(?P<project>[^?!;\n]{2,120}?)\s+by\s+'
    r'(?P<developer>[^?!;\n]{2,120}?)\s+(?:an?\s+)?(?:registered\s+(?:launch|project|development)|'
    r'(?:officially\s+)?registered(?:\s+with\s+(?:DLD|RERA))?)\s*\?'
    r'\s*(?:(?:give|show|provide)\s+(?:a\s+)?(?:source|proof|evidence)(?:\s+or\s+say\s+what\s+cannot\s+be\s+verified)?[.!?]?)?\s*$', re.I)


def registration_subjects(text):
    m = _REGISTRATION.fullmatch(text or '')
    return (m['project'].strip(), m['developer'].strip()) if m else None


def registration_answer(subjects, candidates):
    project, developer = subjects
    norm = lambda value: re.sub(r'[^a-z0-9]', '', str(value or '').casefold())
    matches = [r for r in candidates if norm(r.get('developer')) == norm(developer)]
    if matches:
        detail = 'ACOT has an exact project/developer catalog match, but that alone is not official launch-registration evidence.'
    elif candidates:
        detail = 'ACOT found an exact project name, but could not verify the stated developer against those catalog records.'
    else:
        detail = 'ACOT found no exact project-name match in the available catalog. This does not prove that the project does not exist.'
    return (f'**Registration unverified: {project} by {developer}.**\n\n{detail}\n\n'
            'Check the registered project number and developer legal name in the official Dubai Land Department project-status service or Dubai REST. '
            'I cannot substantiate a registered launch without matching official evidence.')


def fee_premise(text):
    """Only a resale purchase-price/fee premise; never assume extra charges."""
    if not re.search(r'\bDLD\b|Dubai Land Department', text, re.I) or not re.search(r'\b(?:transfer|sale[- ]registration)\s+fee\b', text, re.I):
        return None
    if not re.search(r'\b(?:premise|always|is it true|correct|verify|check)\b', text, re.I) or not re.search(r'\bresale\b', text, re.I):
        return None
    # Extra independent actions or different fee contexts belong to the ordinary planner.
    if re.search(r'\b(?:mortgage|loan|compare|find|show me|rent|off[- ]plan|gift|inheritance)\b', text, re.I):
        return None
    price = _unique(text, r'\b(?:for|on|price(?:\s+of)?|worth)\s+(?:an?\s+)?' + _money('price') + r'(?=\s|[.!?,]|$)', 'price')
    if price is None or price <= 0:
        return None
    buyer, total = price * Decimal('.02'), price * Decimal('.04')
    fmt = lambda n: f'AED {n:,.2f}'.removesuffix('.00')
    claims = re.findall(r'\b(\d+(?:\.\d+)?)\s*%', text)
    premise = (f'The stated {claims[0]}% is not the standard total registration fee under this published basis.' if len(claims) == 1 and Decimal(claims[0]) != 4 else 'Check the stated fee premise first.')
    return (f'**{premise}** Under the DLD published fee basis used by ACOT, the total is 4% of the purchase price, with 2% allocated to each party. '
            f'For a {fmt(price)} resale:\n\n'
            f'- Total registration fee: **{fmt(total)}**.\n- Buyer’s 2% share: **{fmt(buyer)}**; seller’s 2% share: **{fmt(buyer)}**.\n'
            f'- Price plus buyer’s published share: **{fmt(price + buyer)}**. If the buyer agrees to pay both shares: **{fmt(price + total)}**.\n\n'
            'These are conditional subtotals, not a complete budget. Confirm the current fee schedule, contractual allocation, trustee charges, brokerage/VAT and other closing costs. '
            f'[DLD sale registration]({_DLD_URL}).')


_COSTS_ASK = re.compile(
    r'\b(?:costs?|fees|charges)\b.{0,20}\bon top\b|'
    r'\b(?:all|total|extra|additional|other|closing|buying|purchase|hidden|upfront)\s+(?:the\s+|of\s+the\s+)?'
    r'(?:extra\s+|additional\s+|other\s+|closing\s+)?(?:costs|fees|charges)\b', re.I)
_COSTS_OTHER = re.compile(
    r'\b(?:mortgage\w*|loans?|financ\w*|off[- ]plan|rent\w*|leas\w*|yields?|roi|compare|versus|vs|find|show me|recommend|'
    r'sell\w*|land|plots?|commercial|offices?|shops?|retail|gift|inherit\w*|service charges?|visa|'
    r'budget|all[- ]in|including|inclusive)\b', re.I)


def buying_costs(text):
    """(answer, evidence) for the costs on top of one stated ready-home price, bought in cash."""
    if (not _COSTS_ASK.search(text) or not re.search(r'\b(?:buy|buying|purchas(?:e|ing))\b', text, re.I)
            or _COSTS_OTHER.search(text) or wants_one_sentence(text)):
        return None
    amounts = {Decimal(m['price'].replace(',', '')) * _SCALE.get((m['price_scale'] or '').lower(), 1)
               for m in re.finditer(_money('price'), text, re.I)}
    prices = [amount for amount in amounts if amount >= 100_000]  # smaller numbers are bedrooms, sizes or years
    if len(prices) != 1:
        return None
    price = prices[0]
    full = price * BUYER_DLD_FEE_PCT / 100
    half = full / 2
    admin = Decimal(520)  # title deed 250, map 250, knowledge 10, innovation 10
    trustee = Decimal(4000 if price >= 500_000 else 2000) * Decimal('1.05')
    official = full + admin + trustee
    agent = price * Decimal('.02') * Decimal('1.05')
    fmt = lambda n: f'AED {n:,.2f}'.removesuffix('.00')
    answer = (
        f'**Budget about {fmt(official + agent)} on top of the {fmt(price)} price.** This assumes a ready home bought in cash, '
        f'with you paying the full {BUYER_DLD_FEE_PCT}% transfer fee, as buyers usually do, and a 2% agent commission.\n\n'
        f'- **Dubai Land Department transfer fee ({BUYER_DLD_FEE_PCT}%):** {fmt(full)}. The official split is 2% buyer and 2% seller, '
        'and the sale contract decides who pays.\n'
        f'- **Title deed, map, knowledge and innovation fees:** {fmt(admin)}.\n'
        f'- **Registration trustee, including 5% VAT:** {fmt(trustee)}.\n'
        f'- **Government and trustee total:** {fmt(official)}, or {fmt(official - half)} if the seller pays their 2%.\n'
        f'- **Agent commission, 2% plus 5% VAT:** {fmt(agent)}. This rate is customary and negotiable, and applies only if you use an agent.\n\n'
        f'Price plus these costs: **{fmt(price + official + agent)}**. The developer’s no-objection certificate (NOC) fee varies and is extra. '
        'Confirm the current amounts with a registration trustee before you sign.')
    plain = lambda n: f'{n:.2f}'
    evidence = {'price_aed': plain(price), 'transfer_fee_4pct_aed': plain(full), 'buyer_2pct_share_aed': plain(half),
                'title_map_knowledge_innovation_aed': plain(admin), 'trustee_incl_vat_aed': plain(trustee),
                'official_total_aed': plain(official), 'official_total_if_seller_pays_2pct_aed': plain(official - half),
                'agent_commission_incl_vat_aed': plain(agent), 'total_on_top_aed': plain(official + agent),
                'price_plus_costs_aed': plain(price + official + agent)}
    return answer, evidence


def pulse_request(text):
    if not re.search(r'\bmarket\s+(?:pulse|overview)\b', text, re.I) or not re.search(r'\b(?:reconcile|match|difference|discrepancy)\b', text, re.I):
        return None
    # Bind the count to its role, not a calendar year or arbitrary number.
    values = {int(m.replace(',', '')) for m in re.findall(r'\b(\d[\d,]*)\s+(?:recorded\s+)?sales\b', text, re.I)}
    return next(iter(values)) if len(values) == 1 else None


def pulse_answer(area, shown, today, lookup):
    """An independently specified window, NOT an invented dashboard definition."""
    start, end = today - timedelta(days=364), today + timedelta(days=1)
    filters = {'date_from':start.isoformat(), 'date_to':end.isoformat()}
    receipt = lookup(place=area[0], catalog_place_level=area[1], sales_scope=filters, count_only=True)
    count = receipt.get('count')
    if type(count) is not int or count < 0:
        raise ValueError('No valid aggregate count')
    return (f'**Market Pulse reconciliation — {area[0]}**\n\n'
            f'Your card shows **{shown:,}** sales. My independently defined 365-calendar-day count is **{count:,}**, '
            f'a difference of **{count-shown:+,}**.\n\n'
            f'- Query period: {start.isoformat()} through {today.isoformat()} inclusive (Dubai dates).\n'
            f'- Area scope: {area[0]} ({area[1]} catalog level, existing catalog mapping).\n'
            '- Filters: ACOT clean-sale predicate, positive sale price, all property and development types; count of matching recorded rows.\n'
            f'- Latest matching sale: {receipt.get("last_sale") or "not recorded"}.\n\n'
            'I cannot confirm the card uses this same window, area mapping, transaction definition or refresh snapshot. '
            'To reconcile exactly, retrieve the dashboard request parameters, SQL/count definition and as-of timestamp. '
            'The difference alone does not establish its cause.'), {'query_scope':filters, 'area':area, 'card_count_user_supplied':shown, 'query_count':count, 'dashboard_scope_verified':False}


def rental_comparison(text):
    """Recognize a single dated new/renewal median comparison, not rent vs sale."""
    return bool(re.search(r'\bmedian\b', text, re.I) and re.search(r'\bnew[- ]contracts?\b', text, re.I)
                and re.search(r'\brenewals?\b', text, re.I) and re.search(r'\b(?:rent|lease)\b', text, re.I)
                and re.search(r'\b20\d{2}\b', text) and re.search(r'\b(?:annual|nonannual|non[- ]annual|annualized)\b', text, re.I)
                and not re.search(r'\b(?:sales?|yield|mortgage|forecast|listings?|show me|recommend|villas?|townhouses?|apartments?|flats?|ready|off[- ]plan)\b', text, re.I))


def covered_requirement(family, quote):
    """Suppress only redundant coverage notes for results actually returned."""
    if family == "search_edit":
        return bool(re.fullmatch(r"(?:which|what) (?:earlier |previous )?(?:constraints|requirements) (?:are you retaining|remain|still apply)(?: and why)?", quote, re.I))
    if family == "quoted_yield_check":
        return bool(re.fullmatch(r"(?:explain|show|describe) (?:the )?(?:practical )?(?:consequence|impact|difference)(?: and correct the estimate)?", quote, re.I))
    if family == "unverified_project_source":
        return bool(re.fullmatch(r"(?:show|give|provide) (?:a |the )?(?:official )?source", quote, re.I))
    if family == 'annual_rent_comparison':
        return bool(re.search(r'\b(?:renewals?|non[- ]?annual contract bias|counts?|median annual)\b', quote, re.I)
                    and not re.search(r'\b(?:sales?|forecast|mortgage|source|verify|availability|listings?|growth|ingestion)\b', quote, re.I))
    return False


def family_scenario(text):
    """Extract only clear constraints. A move-in deadline is not a journey time."""
    if not (re.search(r'\b(?:compare|shortlist|choose|rank)\b', text, re.I)
            and re.search(r'\bschool\b', text, re.I) and re.search(r'\b(?:work|office)\b', text, re.I)
            and re.search(r'\b(?:all[- ]in|including (?:all )?fees)\b', text, re.I)
            and re.search(r'\b(?:losing car access|without (?:a |the )?car|no car|car[- ]free)\b', text, re.I)):
        return None
    deadline = re.search(r'\b(?:in|within)\s+(\d{1,3})\s+days?\b', text, re.I)
    beds = re.search(r'\b([1-9]\d?)\s*[- ]?bed(?:rooms?)?\b', text, re.I)
    school = re.search(r'\bschool\s+(?:in|at|near)\s+([^,.!?;]+?)(?=\s+and\s+(?:work|office)\b|[,;.!?]|$)', text, re.I)
    work = re.search(r'\b(?:work|office)\s+(?:in|at|near)\s+([^,.!?;]+?)(?=[,;.!?]|$)', text, re.I)
    cap = _unique(text, _money('cap') + r'\s+(?:all[- ]in|including (?:all )?fees)\b', 'cap')
    if not all((deadline, beds, school, work, cap)) or cap <= 0 or cap != cap.to_integral_value() or int(deadline[1]) <= 0:
        return None
    # Don't swallow other explicit property requirements in this bounded handler.
    if re.search(r'\b(?:villas?|townhouses?|waterfront|pool|furnished|unfurnished|balcony|parking|pets?|off[- ]plan|mortgage|rent)\b', text, re.I):
        return None
    if len(re.findall(r'\b\d+\s*[- ]?bed(?:rooms?)?\b', text, re.I)) != 1:
        return None
    return {'beds':int(beds[1]), 'days':int(deadline[1]), 'budget':int(cap), 'school':school[1].strip(), 'work':work[1].strip()}


def family_answer(scope, today, resolve, browse):
    cap, beds, days = scope['budget'], scope['beds'], scope['days']
    from app.answers.regulations import BUYER_DLD_FEE_PCT
    ceiling = cap * 100 // (100 + BUYER_DLD_FEE_PCT)
    lines = [f'**Keep the hard requirements:** {beds} bedrooms, AED {cap:,} all-in, possession by {today+timedelta(days=days)} (within {days} days).',
             f'School: {scope["school"]}; work: {scope["work"]}. The {days} days are a move-in deadline, not a commute limit.', '',
             f'Conditional purchase-price ceiling before other costs: AED {ceiling:,}, assuming you pay the full {BUYER_DLD_FEE_PCT}% DLD registration fee, as buyers usually do. Confirm the split in the sale contract and all costs. Start with completed homes; completion does not establish vacant possession.', '',
             '| Candidate search area | Historical price screen | With car / without car |', '|---|---|---|']
    checked = []
    for role, place in [('school', scope['school']), ('work', scope['work'])]:
        area = resolve(place)
        if not area or area in checked:
            lines.append(f'| {place} ({role} anchor) | Exact distinct catalog area not established | Check actual door-to-door routes |')
            continue
        checked.append(area)
        try:
            filters = {'communities':[area[0]], 'catalog_place_level':area[1], 'bedrooms':beds, 'ready_only':True, 'strict_budget':True, 'max_price':ceiling}
            _, total, _ = browse(filters, limit=1, sort='cheapest')
            price_screen = f'{total} matching projects in historical price screen' if type(total) is int and total >= 0 else 'Price screen unavailable'
        except Exception:
            price_screen = 'Price screen unavailable'
        travel = ('Prioritize school access; test office drive / check public transport to office and school access' if role == 'school' else
                  'Prioritize office access; test school drive / check walking access to work and school bus or transit')
        lines.append(f'| {area[0]} ({role}-side candidate) | {price_screen} | {travel} |')
    lines += ['', 'These are starting search areas based on your two anchors, not verified available units or measured commutes. The price screen uses recorded project-level sales, not a live asking price.',
              'With a car, compare peak-hour drives to both destinations. Without a car, drop any candidate that cannot meet both school and work door-to-door journeys by walking, public transport or a confirmed school bus; prioritize that feasible route over a marginal price advantage.',
              'I cannot rank the two conclusively without exact school/work entrances, weekday departure times, maximum acceptable commute, confirmed school transport and dated vacant-possession evidence. Keep the budget and deadline unchanged.']
    return '\n'.join(lines)
