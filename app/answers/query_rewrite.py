"""Resolve explicit follow-up references before choosing the market lookup."""

import re

from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed


_AREA_REFERENCE = re.compile(
    r"\b(?P<preposition>in|within|near|around)\s+(?:there|here)\b|"
    r"\b(?:this|that)\s+(?:area|community|neighbou?rhood)\b|"
    r"\b(?:there|here)\b(?=\s*(?:[?!.;,]|$)|\s+(?:recently|lately|today|next|last|over|this|under|below)\b)",
    re.I,
)
_EXISTENTIAL = re.compile(r"\b(?:is|are|was|were|be)\s*$", re.I)
_BARE_FORECAST = re.compile(
    r"(?:(?:can|could|would) (?:you|u) )?(?:please )?(?:predict|forecast)(?: (?:the )?(?:prices?|trend))?",
    re.I,
)
_FORECAST_FOLLOWUP = re.compile(
    r"(?:and\s+)?(?:(?:what|how)\s+about\s+|(?:what\s+)?(?:about|for)\s+)?"
    r"(?:the\s+)?(?P<horizon>next\s+(?:month|quarter|year|\d+\s+(?:months?|quarters?|years?)))"
    r"(?:\s+(?:there|here|instead))*", re.I,
)
_BROWSE = re.compile(
    r"^(?:(?:now|actually|please)[,\s]+)*(?:show(?:\s+me)?|find(?:\s+me)?|list|browse|"
    r"(?:i(?:'m| am)\s+)?look(?:ing)?\s+for)\b", re.I,
)
_OTHER_ACTION = re.compile(
    r"\b(?:compare|rank|recommend|forecast|predict|yield|roi|invest(?:ment|ing)?|rent|rental|"
    r"rentals?|leases?|brochures?|amenities|handover dates?|agents?|brokers?|transactions?|sold|"
    r"recent sales|recorded sales|listings?|resales?|primary market|secondary market|best|cheapest)\b",
    re.I,
)
_DISPLAYED = re.compile(r"\b(?:these|those|them|your shortlist|on screen)\b", re.I)
_DEVELOPER_ONLY = re.compile(r"\b(?!ready\b|plan\b|resale\b|cash\b)[a-z][a-z0-9]*-only\b|\b(?:only by|developed by)\b", re.I)
_EXCLUSIVE_CAP = re.compile(r"\b(?:under|below|less than)\s+(?:AED\s*)?\d", re.I)
_AMOUNT = r"(?:AED|Dhs?\.?)?\s*\d[\d,.]*\s*(?:million|thousand|m|k)?\b"
_FLOOR = re.compile(
    rf"\b(?P<over>above|over|more than|greater than|exceeding)\s+(?P<a>{_AMOUNT})|"
    rf"\b(?:at least|minimum(?: of)?|starting (?:from|at))\s+(?P<b>{_AMOUNT})|"
    rf"(?P<c>{_AMOUNT})\s*(?:\+|(?:and|or) (?:above|over|more|up|higher)\b)", re.I)
_CEILING = re.compile(r"\b(?:under|below|up to|at most|max(?:imum)?|less than)\b", re.I)
_NEGATED = re.compile(r"(?:\b(?:no|not|never|cannot|without)\b|n['’]t\b)[^.;!?]{0,40}$", re.I)
_LOCATION = re.compile(
    r"\b(?:in|within|at)\s+(.+?)(?=\s+(?:under|below|up to|at most|above|over|with|instead|please)\b|"
    r"\s+(?:in\s+(?:the\s+)?(?:last|past|next|Q[1-4]|20\d{2}|January|February|March|April|May|June|July|August|September|October|November|December)\b)|"
    r"\.(?=\s+(?:what|which|how|when|why|can|could|would|tell|show|give)\b)|"
    r",(?!\s*(?:phase|district|cluster)\b)|[;?!]|$)",
    re.I,
)
_PLACE_EDIT = re.compile(
    r"^(?:(?:now|actually|please)[, ]+)?(?:switch|change|move)\s+to\s+"
    r"(?P<place>[^.?!;]+?)(?=\s+(?:but|and\s+keep|while|keep|still|instead|please)\b|[.?!;]|$)",
    re.I,
)
_BUDGET_EDIT = re.compile(
    r"\b(?:raise|increase|lower|reduce|change|update|set|adjust|make|cap)\b[^.?!;]{0,35}"
    r"\b(?:budget|spending cap|price limit|upper limit|maximum(?: price)?)\b"
    r"\s*(?:(?:to|at|is)\s+)?(?=(?:AED\s*)?\d)",
    re.I,
)
_ABANDONED_TASK = re.compile(
    r"(?:^|(?<=[.!?])\s*)(?:i(?:['’]m| am) done (?:with|looking at)|stop (?:showing|looking at)|"
    r"forget (?:about )?|leave)\s+(?:the\s+)?(?:previous\s+)?"
    r"(?:(?:recent|recorded|historical|completed|active|current)\s+)?"
    r"(?:sales|transactions|rentals|listings|projects|comparisons?|forecasts?|calculations?|agents)"
    r"(?:\s+(?:aside|for now))?(?=$|[.?!,;]|\s+and\s+(?:show|find|give|list|calculate|compare|recommend)\b)"
    r"[.?!,;\s]*(?:and\s+)?",
    re.I,
)
_EXPLICIT_ACTIONS = {
    "transactions": r"\b(?:transactions?|recorded sales|recent sales|sale history|what sold)\b",
    "rent": r"\b(?:rentals?|leases?|rents?|renting|rent)\b",
    "projects": r"\b(?:projects?|developments?)\b",
    "forecast": r"\b(?:forecast\w*|predict\w*|outlook)\b",
    "calculation": r"\b(?:calculate|recalculate|compute|work out|how much)\b",
    "comparison": r"\b(?:compare|versus|vs\.?)\b",
    "document": r"\b(?:brochures?|floor[ -]?plans?|documents?)\b",
    "recommendation": r"\b(?:recommend\w*|suggest\w*|shortlist)\b",
}
_TIME_WORDS = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"q[1-4]|20\d\d|today|tomorrow|now|(?:last|next|past|this)\s+(?:\d+\s+)?(?:months?|weeks?|years?|quarters?))\b", re.I,
)
_QUALIFIERS = re.compile(
    r"\b(?:only|except|exclude|without|under|below|above|up to|at most|at least|not|ready|off[- ]plan|"
    r"vacant|active|asking|signed|registered|renewal\w*|all[- ]in)\b", re.I,
)


def active_request(question: str) -> str:
    """Remove a separately stated instruction to abandon a previous task."""
    active = _ABANDONED_TASK.sub("", question).strip()
    return active if re.search(r"\w", active) else question


def validate_rewrite(original: str, rewritten: str | None) -> str:
    """Retain explicit constraints when a reference resolver expands the question."""
    if not rewritten or original == rewritten:
        return original
    result = rewritten.casefold()
    actions = set(key for key, pattern in _EXPLICIT_ACTIONS.items() if re.search(pattern, original, re.I))
    resolved_actions = set(key for key, pattern in _EXPLICIT_ACTIONS.items() if re.search(pattern, result, re.I))
    if not actions <= resolved_actions:
        return original
    if any(token.casefold() not in result for pattern in (_TIME_WORDS, _QUALIFIERS)
           for token in pattern.findall(original)):
        return original
    beds = parse_bedrooms(original)
    if beds and beds != parse_bedrooms(result):
        return original
    cap = parse_budget_aed(original)
    if cap is not None and parse_budget_aed(result) != cap:
        return original
    named = named_location(original)
    if named and not re.search(r"\b(?:there|here|this area|that area|same area)\b", named, re.I):
        place = extract_place(named)
        if named.casefold() not in result and (not place or place != extract_place(result)):
            return original
        if re.search(r"\b(?:phase|district|cluster)\b", named, re.I) and named.casefold() not in result:
            return original
    from app.answers.project_facts import explicit_fact_subject

    subject = explicit_fact_subject(original)
    if subject and subject.casefold() not in result:
        return original
    if re.search(r"[?;].+\b(?:what|which|how|who|where|when|give|show|explain)\b", original, re.I):
        if any(part.strip(" .?!").casefold() not in result for part in re.split(r"[?;]+", original) if part.strip(" .?!")):
            return original
    return rewritten


def rewrite_market_scope(question: str, memory) -> str:
    """Use durable area context only when the wording points back to it."""
    if memory is None:
        return question
    state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    horizon = _FORECAST_FOLLOWUP.fullmatch(question.strip(" .?!"))
    if horizon and state.get("action") == "predict" and state.get("place"):
        return f"Give me a price outlook for {state['place']} over the {horizon['horizon']}"
    reference = _AREA_REFERENCE.search(question)
    forecast = _BARE_FORECAST.fullmatch(question.strip(" .?!"))
    if not (reference or forecast) or extract_place(question):
        return question
    entities = getattr(memory, "active_entities", None) or {}
    place = entities.get("community") or entities.get("sub_community")
    if not place and len(state.get("catalog_areas") or ()) > 1:
        # A combined display label is not one location. A later project
        # selection can still establish its own verified community above.
        return question
    place = place or state.get("place")
    if not place or place.casefold() == "dubai":
        return question
    if forecast:
        return f"Give me a price outlook for {place}"
    text = reference[0]
    if text.casefold() in {"there", "here"} and _EXISTENTIAL.search(question[:reference.start()]):
        return question
    if reference["preposition"]:
        replacement = f"{reference['preposition']} {place}"
    elif text.casefold() in {"there", "here"}:
        replacement = f"in {place}"
    else:
        replacement = place
    return question[:reference.start()] + replacement + question[reference.end():]


def is_fresh_filtered_browse(question: str | None) -> bool:
    """A new shop request with its own bedroom and price filters."""
    text = (question or "").strip()
    return bool(
        _BROWSE.match(text) and not _OTHER_ACTION.search(text) and not _DISPLAYED.search(text)
        and parse_bedrooms(text) and parse_budget_aed(text) is not None
    )


def named_location(question: str) -> str | None:
    match = _LOCATION.search(question)
    return match[1].strip(" .,") if match else None


def changed_location(question: str) -> str | None:
    match = _PLACE_EDIT.search(question.strip())
    return match["place"].strip(" .,") if match else None


def is_absolute_budget_edit(question: str) -> bool:
    return bool(_BUDGET_EDIT.search(question))


def requires_developer_match(question: str) -> bool:
    return bool(_DEVELOPER_ONLY.search(question))


def price_floor(question: str | None, amount: int | None) -> str | None:
    """'gt' for "above AED 10 million", 'gte' for "10 million and above", None when this amount is a cap."""
    text = question or ""
    if amount is None or _CEILING.search(text):
        return None
    for match in _FLOOR.finditer(text):
        figure = match["a"] or match["b"] or match["c"]
        if parse_budget_aed(figure) == amount and not _NEGATED.search(text[:match.start()]):
            return "gt" if match["over"] else "gte"
    return None


def has_exclusive_price_cap(question: str) -> bool:
    return bool(_EXCLUSIVE_CAP.search(question))
