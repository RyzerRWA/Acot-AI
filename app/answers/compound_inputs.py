"""Conservative, user-input-only arithmetic and compound evidence reuse.

These are supported scenario families, not a general financial parser. Ambiguous
or multi-property inputs fall through to the normal semantic calculation path.
"""
from decimal import Decimal
import re

_AMOUNT = r'(?:AED\s*)?(?P<{name}>\d[\d,]*(?:\.\d+)?)(?:\s*(?P<{name}_scale>million|thousand|m|k)\b)?(?![\w%]|[.,]\d)'
_SCALE = {'m': 1000000, 'million': 1000000, 'k': 1000, 'thousand': 1000}
_YEARS = r'(?P<years>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\b'
_WORDS = dict(zip('one two three four five six seven eight nine ten'.split(), range(1,11)))
_RATE = r'(?P<rate>\d+(?:\.\d+)?)\s*%'

def _money(name):
    return _AMOUNT.format(name=name)

def _unique(text, pattern, name):
    vals = {Decimal(m[name].replace(',', '')) * _SCALE.get((m.groupdict().get(name+'_scale') or '').lower(), 1)
            for m in re.finditer(pattern, text, re.I)}
    return next(iter(vals)) if len(vals) == 1 else None

def _years(match):
    value = match['years'].lower()
    return int(value) if value.isdigit() else _WORDS[value]

def _aed(n):
    return f'AED {n:,.2f}' if n != n.to_integral_value() else f'AED {n:,.0f}'

def _matches(text, regex):
    return bool(re.search(regex, text, re.I))

_GROSS = r'\bgross\s+(?:rental\s+)?yield\b'
_AREA = r'\b(?:price|cost|aed)\s*(?:/|per)\s*(?:sq\.?\s*ft|square foot|square feet)\b|\bprice-per-(?:square-)?foot\b'
_EXIT = r'\b(?:exit (?:price|value)|future value|compound(?:ed|ing)? (?:growth|appreciation|return))\b'
_RECEIPTS = r'\b(?:receipts|cash payments|payouts|cash returns)\b'
_MARKET = r'\b(?:find|list|show|recommend|search for)\s+(?:me\s+)?(?:\d+\s+)?(?:properties|projects|listings|apartments|villas|communities|areas|transactions)\b'


def supplied_scenario(text):
    """Return (family, answer) only for an unambiguous supported scenario."""
    if not text or _matches(text, _MARKET) or _matches(text, r'\b(?:alternative scenario|option [ab]|property [ab]|both properties|second property)\b'):
        return None
    if (_matches(text, r'\b(?:price (?:is )?(?:unknown|missing|unstated)|without (?:a |the )?(?:purchase )?price)\b')
            and _matches(text, r'\bnet yield\b') and _matches(text, r'\b(?:price|value)\s+(?:would |that )?(?:correspond\w*|support\w*|achieve\w*|giv\w*)\b')
            and not _matches(text, r'\b(?:mortgage|financing|cash.on.cash|monthly|including fees)\b')):
        rent = _unique(text, r'\b(?:gross|annual|yearly) rent\s*(?:is\s+|of\s+|:\s*)?' + _money('rent'), 'rent')
        costs = _unique(text, r'\b(?:annual |operating )?(?:expenses|costs)\s*(?:are\s+|of\s+|:\s*)?' + _money('costs'), 'costs')
        rates = list(re.finditer(_RATE, text))
        if rent is not None and costs is not None and len(rates) == 1:
            rate = Decimal(rates[0]['rate']) / 100
            if 0 < rate <= 1:
                income = rent - costs
                price = (
                    f"**{_aed(income / rate)} before purchase fees** would give a {rate:.2%} net yield."
                    if income > 0 else f"No positive purchase price gives a positive {rate:.2%} yield at this level of income."
                )
                answer = (
                    f"A single net yield needs the actual purchase price. {price}\n\n"
                    f"- **Annual NOI:** Assuming annual figures, {_aed(rent)} rent − {_aed(costs)} expenses = {_aed(income)}."
                )
                if income > 0:
                    answer += (f"\n- **Target price:** {_aed(income)} ÷ {rate:.2%} = {_aed(income / rate)} before purchase fees."
                               "\n- **What it means:** With the same positive NOI, a higher purchase price gives a lower net yield.")
                return 'target_net_yield_price', answer
    # NOI for a single property, with a complete stated expense scenario.
    # All rates are attached to explicit roles; do not guess missing expenses.
    if _matches(text, r'\b(?:noi|net operating income|net yields?)\b') and not _matches(text, r'\b(?:portfolio|option [ab]|mortgage|financed|monthly|per month)\b'):
        price = _unique(text, r'\b(?:purchase price|price|costs?)\s*(?:is\s+|of\s+|:\s*)?' + _money('price'), 'price')
        rent = _unique(text, r'\b(?:annual rent|yearly rent|rent)\s*(?:is\s+|of\s+|:\s*)?' + _money('rent'), 'rent')
        fees = _unique(text, r'\b(?:acquisition|purchase|closing)\s+(?:fees|costs)\s*(?:of\s+|is\s+|:\s*)?' + _money('fees'), 'fees')
        service = _unique(text, r'\bservice charges?\s*(?:of\s+|is\s+|:\s*)?' + _money('service'), 'service')
        maintenance = _unique(text, r'\bmaintenance(?: reserve)?\s*(?:of\s+|is\s+|:\s*)?' + _money('maintenance'), 'maintenance')
        vacancy = list(re.finditer(r'(\d+(?:\.\d+)?)\s*%\s+vacancy\b|\bvacancy\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?)\s*%', text, re.I))
        management = list(re.finditer(r'\bmanagement(?: fees?)?\s*(?:is\s+|of\s+|:\s*)?(\d+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+)?collected rent\b', text, re.I))
        # Require the exact management denominator, and avoid unknown extra costs.
        if (price and all(v is not None for v in (rent,fees,service,maintenance))
                and len(vacancy)==len(management)==1 and not _matches(text,r'\b(?:insurance|other expenses|other costs|cooling|taxes|repair|utilities)\b')):
            vac=Decimal(vacancy[0][1] or vacancy[0][2])/100
            mgmt=Decimal(management[0][1])/100
            if 0<=vac<=1 and 0<=mgmt<=1:
                from app.answers.finance_calc import explain_noi
                from app.answers.public_language import wants_one_sentence

                collected=rent*(1-vac); management_fee=collected*mgmt
                noi=collected-management_fee-service-maintenance
                costs = management_fee + service + maintenance
                details = (
                    f'**Annual rent after vacancy:** {_aed(rent)} × (1 − {vac:.2%}) = {_aed(collected)} collected.',
                    f'**Annual operating costs:** {mgmt:.2%} of collected rent = {_aed(management_fee)} for management. '
                    f'Add {_aed(service)} service charges and {_aed(maintenance)} maintenance for a total of {_aed(costs)}.',
                )
                return 'noi_yields', explain_noi(collected, costs, price, noi, fees=fees, breakdown=details,
                                                  one_sentence=wants_one_sentence(text), aed=_aed)
    # A hypothetical single purchase, not a comparison of two investments.
    if _matches(text, _GROSS) and not _matches(text, r'\b(?:portfolio|mortgage|financed|second property|option [ab]|monthly rent|per month)\b'):
        price = _unique(text, r'\b(?:purchase price|price|costs?|priced at)\s*(?:is\s+|of\s+|at\s+|:\s*)?' + _money('price'), 'price')
        rent = _unique(text, r'\b(?:annual rent|yearly rent|rents? for|rent)\s*(?:is\s+|of\s+|:\s*)?' + _money('rent'), 'rent')
        annual = _matches(text, r'\b(?:annual(?:ly)?|yearly|per year|a year)\b')
        if price and rent is not None and rent >= 0 and annual:
            if _matches(text, r'\bnet yield\b') and not _matches(text, r'\b(?:needs?|missing|require[sd]?|information|explain)\b'):
                return None  # do not substitute a definition for a requested net calculation
            answer = (f'**Gross annual yield: {rent / price:.2%}.**\n\n'
                      f'- **Calculation:** {_aed(rent)} annual rent ÷ {_aed(price)} purchase price × 100 = **{rent / price:.2%}**.\n'
                      '- **What it means:** This shows annual rent relative to what you paid, before vacancy and operating expenses.')
            if _matches(text, r'\bnet yield\b'):
                answer += ('\n\nFor net yield, deduct vacancy and unpaid rent, service charges, management, maintenance, insurance and other annual owner operating costs from rent. '
                           'Divide the resulting NOI by purchase price, or total acquisition cost if fees are included. '
                           'Mortgage payments belong in financed cash flow and cash-on-cash returns, not property-level NOI.')
            return 'gross_yield', answer
    if _matches(text, _AREA):
        # Two explicitly labelled sizes; an omitted unit on the second size is
        # understood only when the first is explicitly in square feet.
        match = re.search(r'\bbrochure\s*(?:says|states|shows|lists|:)?\s*(?P<brochure>\d[\d,]*(?:\.\d+)?)\s*(?:sq\.?\s*ft|square feet)\b[^.!?]{0,70}?\blisting\s*(?:says|states|shows|lists|:)?\s*(?P<listing>\d[\d,]*(?:\.\d+)?)(?![\d.,]\d)\s*(?:sq\.?\s*ft|square feet)?',text,re.I)
        price = _unique(text, r'\b(?:at|purchase price|price|costs?)\s*(?:is\s+|of\s+|:\s*)?' + _money('price'), 'price')
        if match and price and not _matches(text,r'\b(?:sqm|sq\.?\s*m\b|square met(?:er|re)s)\b'):
            a,b=(Decimal(match[k].replace(',','')) for k in ('brochure','listing'))
            if min(a,b,price)>0:
                answer=(f'At {_aed(price)}:\n\n| Area source | Size | Price per sq ft |\n|---|---:|---:|\n| Brochure | {a:,} sq ft | AED {price/a:,.2f} |\n| Listing | {b:,} sq ft | AED {price/b:,.2f} |\n\n'
                        'Verify the registered title plan, unit identifier and which parts of the property each area includes. Do not treat either marketing figure as the registered area before verification.')
                rent=_unique(text,r'\b(?:projected|annual|yearly)\s+rent\s*(?:is\s+|of\s+|:\s*)?'+_money('rent'),'rent')
                if rent is not None and not _matches(text,r'\bmonthly\b'):
                    answer+=f' If the stated rent is annual, gross yield is {rent/price:.2%} under either area definition.'
                return 'unit_area',answer
    if _matches(text, _EXIT) and _matches(text,r'\b(?:annual|annually|per year)\b') and _matches(text,r'\b(?:capital gain|appreciation|growth)\b'):
        rates=list(re.finditer(_RATE,text,re.I)); periods=list(re.finditer(_YEARS,text,re.I))
        price=_unique(text,r'\b(?:on|initial (?:price|value|investment)|purchase price|starting (?:price|value))\s*(?:is\s+|of\s+|:\s*)?'+_money('price'),'price')
        if price and len(rates)==len(periods)==1 and not _matches(text,r'\b(?:simple|non.compounding|fees|withdrawals|contributions)\b'):
            rate=Decimal(rates[0]['rate'])/100; years=_years(periods[0])
            if 0<=rate<=1 and 1<=years<=50:
                value=price*(1+rate)**years
                return 'compound_growth', (f'**Hypothetical exit price: {_aed(value)}.**\n\n{_aed(price)} × (1 + {rate:.2%})^{years}, assuming annual compounding and no additional cash flows. '
                    'This calculation does not validate a guarantee or predict market value. Verify the written guarantee, responsible counterparty, financial capacity, security, conditions and enforceability before relying on it.')
    if _matches(text,_RECEIPTS) and _matches(text,r'\bpremium\b'):
        m=re.search(_RATE+r'\s+(?:on|of)\s+'+_money('basis'),text,re.I)
        periods=list(re.finditer(_YEARS,text,re.I))
        premium=_unique(text,_money('premium')+r'\s+premium\b','premium')
        if premium is None: premium=_unique(text,r'\bpremium\s+(?:of\s+|is\s+)?'+_money('premium'),'premium')
        if m and premium is not None and len(periods)==1 and len(list(re.finditer(_RATE,text)))==1 and not _matches(text,r'\b(?:compound|monthly|total return|one.time)\b'):
            basis=Decimal(m['basis'].replace(',',''))*_SCALE.get((m['basis_scale'] or '').lower(),1)
            rate=Decimal(m['rate'])/100; years=_years(periods[0])
            if basis>0 and 0<=rate<=1 and 1<=years<=50:
                annual=basis*rate; receipts=annual*years
                return 'premium_receipts',(f'Assuming the stated {rate:.2%} is paid each year on {_aed(basis)} (simple, non-compounded), '
                    f'annual receipts are **{_aed(annual)}** and total receipts over {years} years are **{_aed(receipts)}**. '
                    f'After the {_aed(premium)} premium, the nominal difference is **{_aed(receipts-premium)}** before time value and other costs. '
                    'This is conditional arithmetic, not verified income. Check the signed guarantee, payer, financial capacity, security, exclusions and remedies if payments stop.')
    return None


def covers_action(family, label):
    """Only merge action labels whose subject is actually answered."""
    patterns={
        'target_net_yield_price': (r'^(?:(?:can (?:you|i)|is it possible to) )?(?:give|calculate|determine|find) (?:one |the |a )?net yield\b',
                                   r'^(?:what|which) (?:purchase )?price\b.*\bnet yield\b'),
        'noi_yields': (r'\b(?:noi|net operating income|net yields?)\b',),
        'gross_yield': (_GROSS, r'\bnet yield\b.*\b(?:needs?|require|information|explain)\b|\b(?:needs?|require|explain)\b.*\bnet yield\b'),
        'unit_area': (_AREA,r'\b(?:what|which)\b.*\bverify\b.*\b(?:before|proceed|area|title|offer|negotiat)',r'\b(?:area|title|floor plan)\b.*\bverify\b'),
        'compound_growth': (_EXIT,r'\bguarantee\b.*\bcredible\b|\bcredible\b.*\bguarantee\b'),
        'premium_receipts': (_RECEIPTS,r'\bcounterparty risks?\b|\bguarantee\b.*\brisk'),
    }
    if _matches(label, r'\b(?:irr|internal rate of return|mortgage payment|amortization|cash.on.cash|break.even|monthly payment|transfer fee|visa|commute)\b'):
        return False
    return any(_matches(label,p) for p in patterns.get(family,())) and not _matches(label,_MARKET)


def record_gap_clause(label):
    """Recognize an age question only, not an independent date or refresh ask."""
    text = ' '.join(str(label or '').casefold().split()).rstrip(' .?!')
    return bool(re.fullmatch(
        r'(?:and |then )?(?:how far behind(?: today| the current date)?'
        r'(?: is (?:your |the |this |our )?(?:data |record )?coverage)?'
        r'|how (?:old|recent) is (?:that|this|the latest|the) (?:record|sale|transaction)'
        r'|how many days behind(?: today)? is (?:your |the |this )?coverage'
        r'|(?:what is|give|show) (?:the )?record[- ]date gap)', text))


def reuse_record_gap(item, label, evidence):
    """Reuse a same-turn receipt; never treat a sale date as ingestion time."""
    from datetime import date

    if not isinstance(evidence, dict) or item.get('requested_action') not in {'data_freshness', 'calendar_date'}:
        return None
    if not record_gap_clause(label):
        return None
    metric = str(item.get('requested_metric') or '')
    if _matches(metric, r'ingest|refresh|updat|lease|rent|sync'):
        return None
    filters = evidence.get('filters') or {}
    scope = filters.get('sales_scope') or {}
    pairs = {'beds':'bedrooms', 'budget_aed':'max_price', 'month':'month',
             'year':'year', 'months':'months', 'home_type':'property_type'}
    if any(item.get(k) not in (None, 'any') and item[k] != filters.get(v) for k, v in pairs.items()):
        return None
    if item.get('ready') is True and scope.get('status') != 'Existing':
        return None
    if item.get('ready') is False and scope.get('status') == 'Existing':
        return None
    name = str(evidence.get('place') or '').casefold().strip()
    if not name:
        return None
    if any(str(item[k]).casefold().strip() != name for k in ('place', 'project') if item.get(k)):
        return None
    # Planners may repeat an explicit, unchanged area in the gap action.
    # Other scope changes require their own lookup rather than borrowing this receipt.
    for c in item.get('constraints') or ():
        if c.get('operation') == 'keep':
            continue
        if (c.get('field') == 'area' and c.get('operation') == 'set'
                and str(c.get('value') or '').casefold().strip() == name):
            continue
        return None
    gap, sold, sale = evidence.get('record_date_gap_days'), evidence.get('latest_sale_date'), evidence.get('sale')
    if type(gap) is not int or gap < 0 or not isinstance(sale, dict) or not sale.get('transaction_id'):
        return None
    try:
        date.fromisoformat(str(sold))
    except (TypeError, ValueError):
        return None
    if sale.get('date') and str(sale['date'])[:10] != sold:
        return None
    return (f'The same recorded sale is {gap} calendar day{"s" if gap != 1 else ""} before today’s Dubai date ({sold} is the sale date). '
            'This is the record-date gap, not a verified ingestion delay.')
