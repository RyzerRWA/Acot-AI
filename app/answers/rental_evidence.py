"""Distinguish observed rental contracts from current listings and viewings."""
import re
from datetime import date

from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed
from app.answers.query_rewrite import has_exclusive_price_cap, named_location
from app.retrieval import propai_catalog
from app.retrieval.evidence_capture import record_evidence


_RENT = re.compile(r"\b(?:rentals?|rent(?:ing)?|leases?)\b", re.I)
_RENT_OFFER = re.compile(r"\b(?:rentals?|to rent|for rent|rental listings?|rent a|rent an)\b", re.I)
_OFFER = re.compile(r"\b(?:find|show|list|looking|need|want|book|view)\b", re.I)
_CURRENT = re.compile(
    r"\b(?:currently available|current rentals?|active listings?|current availability|available now|vacant|"
    r"view(?:ing)?(?: them| the unit)? today|dates? their availability)\b", re.I,
)
_SIGNED = re.compile(r"\b(?:achieved (?:annual )?rents?|(?:signed|registered|recorded) (?:rental )?(?:contracts?|leases?|rents?))\b", re.I)
_PERIOD = re.compile(r"\b(?:20\d\d|last \d+ (?:days|months|years)|(?:this|last) (?:month|quarter|year))\b", re.I)
_INHERIT = re.compile(r"\b(?:same|there|those|that area)\b", re.I)
_SIGNED_SWITCH = re.compile(r"\b(?:instead|switch|tell me (?:the )?(?:actual )?rents?|how much (?:was|were) paid)\b", re.I)


def _rental_budget(question):
    """Only a separately identified rent cap can filter a buy-and-rent request."""
    from app.answers.buyer_context import _amount
    from app.answers.intent_route import _BUY

    purchase = _BUY.search(question) or re.search(r"\b(?:bought|purchased|acquisition budget|sale price)\b", question, re.I)
    if not purchase:
        return parse_budget_aed(question), has_exclusive_price_cap(question)
    cap = re.search(
        r"\b(?:rent(?:al)? (?:budget|cap|ceiling)\s*(?:is|of|at|:)?|"
        r"rent(?:s|als)?\s+(?:under|below|up to|at most|no more than))\s*"
        r"(?:under\s+|below\s+|up to\s+)?(?P<amount>(?:AED\s*)?\d[\d,]*(?:\.\d+)?\s*(?:million|thousand|[mk])?)"
        r"(?!\w)\s*(?P<monthly>per month|a month|monthly)?",
        question, re.I,
    )
    if not cap:
        return None, False
    amount = _amount(cap["amount"])
    return (amount * 12 if amount and cap["monthly"] else amount), has_exclusive_price_cap(cap[0])


def rental_evidence_answer(question, memory, *, registered_rents=False, include_typical=False, selection=None):
    state = memory.get_dialogue_state()
    selection = selection or {}
    current = _RENT_OFFER.search(question) and _OFFER.search(question) and _CURRENT.search(question)
    same_rental_search = state.get("action") == "rental_evidence" and _INHERIT.search(question)
    signed = registered_rents or (
        _SIGNED.search(question) and not _PERIOD.search(question)
        and ((_OFFER.search(question) and (_RENT.search(question) or same_rental_search))
             or (same_rental_search and _SIGNED_SWITCH.search(question)))
    )
    if not (current or signed):
        return None
    prior = state if state.get("action") in {"rental_evidence", "availability", "search"} and _INHERIT.search(question) else {}
    place = selection.get("place") or extract_place(question) or prior.get("place")
    location = named_location(question)
    if location and re.search(r"\b(?:phase|district|cluster)\b", location, re.I):
        exact = propai_catalog.exact_catalog_area(location)
        if exact is None:
            return f"Which exact area do you mean by **{location}**?"
        place = exact[0]
    if not place or place.casefold() == "dubai":
        return "Which Dubai area or project should I check for rentals?"
    beds = parse_bedrooms(question)
    if len(beds) > 1:
        return "Which bedroom count should I use for this rental check?"
    bed = selection.get("beds")
    if bed is None:
        bed = beds[0] if beds else prior.get("beds")
    budget, exclusive_cap = _rental_budget(question)
    limit = selection.get("limit") or 5
    year, month = selection.get("year"), selection.get("month")
    date_filters = {}
    if type(year) is int and 1900 <= year < 2100:
        if type(month) is int and 1 <= month <= 12:
            date_filters = {"contract_from": date(year, month, 1),
                            "contract_before": date(year + (month == 12), month % 12 + 1, 1)}
        else:
            date_filters = {"contract_from": date(year, 1, 1), "contract_before": date(year + 1, 1, 1)}
    memory.set_dialogue_state({
        "action": "rental_evidence", "place": place, "beds": bed,
        "budget_aed": budget, "source_question": question, "limit": selection.get("limit"),
        "year": year, "month": month,
    })
    unit = "studio " if bed == 0 else f"{bed}-bedroom " if bed is not None else ""
    availability = ""
    if current:
        cap = f" {'under' if exclusive_cap else 'up to'} AED {budget:,} per year" if budget else ""
        availability = (
            f"I couldn’t verify currently available {unit}rentals in **{place}**{cap}. "
            "A registered lease shows what was paid for a past rental. For current availability, ask for the "
            "specific building and unit, a dated confirmation that it is available, and a confirmed viewing slot."
        )
        if not signed:
            return availability
    try:
        data = propai_catalog.list_rents(
            [place], bed, bed, limit=limit, annual_max=budget,
            exclusive_max=exclusive_cap, raise_on_error=True, include_median=include_typical,
            **date_filters,
        )
    except Exception:
        return f"I couldn’t check signed rents for **{place}** right now. Please try again."
    rows = data.get("listings") or []
    record_evidence("registered_rent_cohort", [
        {key: row[key] for key in ("building", "project", "bedrooms", "annual_rent_aed", "contract_start")
         if key in row} for row in rows
    ])
    if not rows:
        period = f" during {date_filters['contract_from']:%B %Y}" if date_filters and month else f" during {year}" if date_filters else ""
        return f"I found no matching registered {unit}rental contracts for **{place}**{period} in the available coverage."
    lines = [availability, ""] if availability else []
    median = data.get("median_annual_rent_aed")
    if median is not None and not date_filters:
        cap = f" {'below' if exclusive_cap else 'up to'} AED {budget:,}" if budget else ""
        lines += [f"The median in **{place}** is **AED {median:,} per year** across "
                  f"{data['matching_listings']:,} matching registered {unit}leases{cap} since {data['coverage_start']}.", ""]
    period = f" in {date_filters['contract_from']:%B %Y}" if date_filters and month else f" in {year}" if date_filters else ""
    lines += [f"**Recent registered {unit}rents in {place}{period}**", ""]
    for row in rows:
        name = row.get("building") or row.get("project") or row["title"]
        lines.append(f"- **{name}** · AED {row['annual_rent_aed']:,} per year · contract started {row['contract_start']}")
    lines += ["", "These are achieved rents on registered contracts. Current unit availability is unverified."]
    return "\n".join(lines)
