"""Turn a messy question into the request the search should run."""

import re


_SHORT_FORMS = (
    (r"\bjvc\b", "jumeirah village circle"),
    (r"\bjvt\b", "jumeirah village triangle"),
    (r"\bdip\b", "dubai investment park"),
    (r"\bdso\b", "dubai silicon oasis"),
    (r"\bbb\b", "business bay"),
    (r"\bhyd\b", "hyderabad"),
)

_PROJECT_WORDS = (
    (r"\bproperties\b", "projects"),
    (r"\bunits\b", "projects"),
    (r"\bproperty\b", "project"),
    (r"\bunit\b", "project"),
)

_LEAD = re.compile(
    r"^(?:please\s+)?"
    r"(?:show me about|show about|show me|show|list|find|"
    r"tell me about|tell about|tell me|give me|"
    r"suggest me|suggest|recommend me|recommend|"
    r"i need|i want|can you|can u|could you|what are|what is|what|which)\s+"
)

_BROWSE_LEAD = re.compile(
    r"^(?:please\s+)?(?:show me about|show about|show me|show|list|find|"
    r"tell me about|tell about|tell me|give me|"
    r"suggest me|suggest|recommend me|recommend)\b"
)

_ATTRIBUTE_TOKENS = {
    "price","prices","cost","costs","budget","budgets",
    "bedroom","bedrooms","handover","handovers",
    "amenity","amenities","status","size","sizes","date","dates","developer",
}

_GROUP_REFERENCE = re.compile(
    r"\b(?:their|them|these|those|which of|which ones|"
    r"each(?:\s+of)?(?:\s+the)?(?:\s+projects?)?|"
    r"every(?:\s+one)?(?:\s+of)?(?:\s+the)?(?:\s+projects?)?|"
    r"all(?:\s+of)?(?:\s+the)?(?:\s+projects?)?|"
    r"for\s+each(?:\s+project)?|"
    r"the projects|the properties)\b"
)


def contains_term(text: str, term: str) -> bool:
    """True when ``term`` appears as a word, not inside another word.

    A plain ``term in text`` check matches inside unrelated words:
    ``view`` inside ``review``, ``rent`` inside ``current`` or
    ``different``, ``law`` inside ``flaw``. Here a term must start at a
    word start. Short terms (4 letters or fewer) must also end at a word
    end, allowing a plural or simple verb ending (``views``, ``renting``).
    Longer terms may carry any ending, so ``recommend`` still matches
    ``recommendation`` and ``invest`` still matches ``investor``.
    Digits may touch the term, so ``2bedroom`` still matches ``bedroom``.
    """

    if not text or not term:
        return False
    escaped = re.escape(term)
    if len(term) <= 4:
        pattern = rf"(?<![a-z]){escaped}(?:s|es|ed|ing)?(?![a-z])"
    else:
        pattern = rf"(?<![a-z]){escaped}"
    return re.search(pattern, text) is not None


def contains_any_term(text: str, terms) -> bool:
    """True when any of ``terms`` appears in ``text`` as a word."""

    return any(contains_term(text, term) for term in terms)


def collapse_stretched_letters(text: str) -> str:
    """Collapse a letter repeated three or more times.

    ``hiiiii`` becomes ``hi``. A real double letter such as the one in
    ``Meydan`` stays, and digits are left alone.
    """

    return re.sub(r"([A-Za-z])\1{2,}", r"\1", text or "")


def _expand_short_forms(text: str) -> str:
    for pattern, replacement in _SHORT_FORMS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(
        r"\bjumeirah village\b(?!\s+(?:circle|triangle))",
        "jumeirah village circle",
        text,
    )
    return text


_DOMAIN_WORDS = (
    "property", "properties", "project", "projects",
    "community", "communities", "bedroom", "bedrooms",
    "apartment", "apartments", "price", "prices",
    "villa", "villas", "handover", "listing", "listings",
    "agent", "agents", "broker", "brokers",
    "transaction", "transactions",
    # Freshness / list wording — never rewrite "latest" → "lowest" (edit distance 2).
    "latest", "recent", "newest", "details",
    # Lifestyle wording — never rewrite "living" → "listing" (edit distance 2).
    "living", "live", "lifestyle",
    # Superlatives — "chepest" / "lowset" must become cheapest / lowest.
    "cheapest", "lowest", "highest", "average", "median",
    "expensive", "priciest", "minimum", "maximum",
)

# Real words that are never "corrected", but are not correction targets either (a target pulls
# look-alikes: "central" became "rental"). "rents" and "parents" were being rewritten to "agents".
_KEEP_WORDS = {
    "deal", "deals", "closed", "closing", "developed", "built", "crescent",
    "rent", "rents", "rental", "rentals", "renting", "tenant", "tenants", "lease", "leases",
    "yield", "yields", "sale", "sales", "sold", "parents", "family", "families", "schools", "central",
    "date", "dates", "rate", "rates", "area", "areas", "data",
    # Real comparatives/superlatives two edits from a domain word: "nearest hotel" became "newest hotel"
    # (a handover list), "closest" -> "lowest", "largest" -> "latest", "visas" -> "villas".
    "near", "nearer", "nearest", "nearby", "close", "closer", "closest", "big", "bigger", "biggest",
    "large", "larger", "largest", "small", "smaller", "smallest", "nice", "nicer", "nicest", "new", "newer",
    "old", "older", "oldest", "cheaper", "safest", "quietest", "busiest", "tallest", "hottest", "highest",
    "visa", "visas", "hotel", "hotels",
}

_GENERIC_WORDS = {
    "show", "me", "the", "a", "an", "all", "some", "any", "every",
    "of", "in", "at", "on", "and", "or", "for", "with", "to", "from",
    "their", "these", "those", "them", "please", "available", "options",
    "list", "find", "give", "tell", "about", "what", "which", "are", "is",
    "suggest", "recommend", "recommendation", "recommendations",
    "suggestion", "suggestions", "best", "top", "good",
    "invest", "investment", "investments", "investing", "u", "you",
    "property", "properties", "project", "projects",
    "community", "communities", "sub",
    "agent", "agents", "broker", "brokers",
    "bedroom", "bedrooms", "bed", "beds", "room", "rooms",
    "price", "prices", "cost", "costs", "aed", "rent", "rental", "rentals",
    "apartment", "apartments", "villa", "villas", "townhouse", "townhouses",
    "listing", "listings", "unit", "units", "home", "homes",
    "starting", "under", "below", "above", "near",
    "handover", "completion", "ready",
    "transaction", "transactions", "latest", "recent",
}

_CITIES = {
    "dubai", "abu dhabi", "sharjah", "ajman", "fujairah",
    "ras al khaimah", "umm al quwain",
}


def _edit_distance(left: str, right: str, limit: int = 2) -> int:
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _within_one_or_two_edits(left: str, right: str) -> bool:
    return _edit_distance(left, right) <= 2


def _word_stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 3:
        return word[:-2]
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    return word


_PLACE_WORD_LOCK = None


def _locked_place_words() -> set:
    """Tokens from real Dubai names. Never rewrite these into domain words."""
    global _PLACE_WORD_LOCK
    if _PLACE_WORD_LOCK is None:
        from app.listings.tools import ALIASES
        from app.retrieval.propai_catalog import _static_dubai_names

        words = set()
        for key, proper in ALIASES.items():
            words.update(str(key).lower().split())
            words.update(str(proper).lower().split())
        for key, proper in _static_dubai_names().items():
            words.update(str(key).lower().split())
            words.update(str(proper).lower().split())
        _PLACE_WORD_LOCK = {word for word in words if word.isalpha()}
    return _PLACE_WORD_LOCK


def _correct_domain_word(token: str) -> str:
    core, suffix = token, ""
    stripped = token.rstrip(".,!?;:")
    if stripped and stripped != token:
        core, suffix = stripped, token[len(stripped):]
    lowered = core.lower()
    if lowered in _DOMAIN_WORDS or lowered in _KEEP_WORDS or lowered in _GENERIC_WORDS or len(lowered) < 5:
        return token
    if any(ch.isdigit() for ch in lowered):
        return token
    # Proper nouns (Hanover Square) must not become domain words (handover).
    if len(core) >= 2 and core[0].isupper() and core[1:].islower():
        return token
    if lowered in _locked_place_words():
        return token
    scored = []
    for word in _DOMAIN_WORDS:
        dist = _edit_distance(lowered, word)
        if dist <= 2:
            scored.append((dist, word))
    if not scored:
        return token
    best = min(dist for dist, _word in scored)
    matches = [word for dist, word in scored if dist == best]
    stems = {_word_stem(word) for word in matches}
    if len(stems) > 1:
        return token
    token_plural = lowered.endswith("s")
    matches.sort(key=lambda word: (
        0 if word.endswith("s") == token_plural else 1,
        abs(len(word) - len(lowered)),
    ))
    return matches[0] + suffix


def _correct_domain_typos(text: str) -> str:
    return " ".join(_correct_domain_word(token) for token in text.split())


def repair_typed_question(text: str) -> str:
    """Fix mistyped domain words from known vocabulary. Does not list example typos."""

    if not text:
        return text
    return _correct_domain_typos(text)


_BEDROOM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}


def _normalize_bedrooms(text: str) -> str:
    # "one bedroom" / "two-bed" -> "1 bedroom" / "2 bed", so filters read it the same way as digits
    text = re.sub(
        r"\b(one|two|three|four|five|six)[\s-]*(?=bed)",
        lambda m: _BEDROOM_WORDS[m.group(1)] + " ",
        text,
    )
    text = re.sub(r"\b(\d+)\s*bed\s*rooms?\b", r"\1 bedroom", text)
    text = re.sub(r"\bbed\s+rooms?\b", "bedroom", text)
    return text


def _swap_project_words(text: str) -> str:
    for pattern, replacement in _PROJECT_WORDS:
        text = re.sub(pattern, replacement, text)
    return text


def _place_only(value: str) -> str:
    text = re.split(r"\b(?:and|with|plus)\b", value or "", maxsplit=1)[0]
    text = re.sub(
        r"\s+(?:to|for)\s+(?:invest(?:ment|ing)?|buy(?:ing)?)\b.*$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:communities|community|projects?|prices?|bedrooms?|"
        r"aed|apartments?|villas?|listings?|rentals?)\b",
        " ",
        text,
    )
    # Year-only "places" are handover filters, not communities.
    if re.fullmatch(r"20\d{2}", (text or "").strip()):
        return ""
    return re.sub(r"\s+", " ", text).strip(" ,")


def _clean_compare_name(value: str) -> str:
    text = re.split(
        r"\b(?:and tell|tell me|which is|which one|for investment|"
        r"to invest|better to|and say)\b",
        value or "",
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = text.strip()
    prefix = re.compile(
        r"^(?:the|all|please|rentals?|apartments?|projects?|listings?|"
        r"villas?|for rent|to rent|in)\s+",
        flags=re.IGNORECASE,
    )
    previous = None
    while previous != text:
        previous = text
        text = prefix.sub("", text, count=1).strip()
    text = re.sub(
        r"\s+(?:for rent|to rent|rentals?|apartments?|projects?|"
        r"listings?|and)$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", text).strip(" ,")


def bedroom_rental_pair(question: str):
    """Two bedroom counts to compare as rentals, and the place when one is named.

    ``Compare the 2 and 3 rentals in Business Bay`` is a 2-bedroom versus
    3-bedroom rental comparison. ``Compare 1 and 2 rentals`` with no place
    stays a follow-up about rows already on screen.
    """

    text = prepare_user_question(question)
    if not text:
        return None

    bed = r"bed(?:room)?s?"
    offered = r"(?:rentals?|listings?|apartments?|flats?|properties)"
    match = None
    for pattern in (
        rf"\b(\d+)\s*{bed}\s+(?:and|vs\.?|versus)\s+(\d+)\s*{bed}\b",
        rf"\b(\d+)\s*(?:{bed}\s+)?(?:and)\s+(\d+)\s*(?:{bed}\s+)?{offered}\b",
    ):
        match = re.search(pattern, text)
        if match:
            break
    if not match:
        return None

    left = int(match.group(1))
    right = int(match.group(2))
    if left == right or left > 12 or right > 12:
        return None

    place = ""
    located = re.search(r"\b(?:in|at)\s+(.+)$", text)
    if located:
        place = _place_only(located.group(1))
    names_bedrooms = bool(re.search(rf"\b{bed}\b", text))
    if not place and not names_bedrooms:
        return None
    return left, right, place


def _looks_like_project_compare_name(value: str) -> bool:
    """True for a project-like label, not beds/budget/browse fragments."""
    text = (value or "").strip()
    if len(text) < 3 or len(text) > 80:
        return False
    if re.search(
        r"\b(?:bed(?:room)?s?|studio|apartment|villa|townhouse|budget|aed|"
        r"million|rentals?|listings?|projects?|agents?|brokers?|sales?|"
        r"transactions?|family|invest|dubai)\b",
        text,
        re.I,
    ):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return False
    # Prefer multi-token or Camel/Title-ish names (Serenz, Aura Heights, AC3).
    tokens = re.findall(r"[A-Za-z0-9]+", text)
    return bool(tokens) and (len(tokens) >= 2 or (tokens[0][:1].isupper() if tokens[0] else False))


def comparison_pair(question: str):
    """Return the two names in a comparison, without the trailing request."""

    text = (question or "").strip()
    if not text:
        return None

    match = None
    for pattern in (
        r"\bcompare\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+)$",
        r"\b(.+?)\s+(?:vs\.?|versus)\s+(.+)$",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            break
    # Bare "Serenz by Danube and Aura Heights" after a compare clarify retry.
    if not match and not re.search(
        r"\b(?:show|find|list|how many|agents?|brokers?|sales?|transactions?)\b",
        text,
        re.I,
    ):
        bare = re.match(r"^(.+?)\s+and\s+(.+)$", text, flags=re.IGNORECASE)
        if bare:
            match = bare
    if not match:
        return None

    left = _clean_compare_name(match.group(1))
    right = _clean_compare_name(match.group(2))
    if not left or not right or left.lower() == right.lower():
        return None
    # Bare "A and B" must look like two project names, not "2 and 3 bedrooms".
    if not re.search(r"\b(?:compare|vs\.?|versus)\b", text, re.I):
        if not (
            _looks_like_project_compare_name(left)
            and _looks_like_project_compare_name(right)
        ):
            return None
    return left, right


def asks_one_fact(question: str) -> bool:
    """True when the question asks for one field rather than a browse list."""

    text = (question or "").lower()
    if not text or re.search(r"\b(?:compare|versus|vs|list|show me all)\b", text):
        return False
    return bool(
        re.search(
            r"\b(?:price|rent|rental|bedroom|bedrooms|size|sqft|"
            r"handover|developer|furnished|furnishing)\b",
            text,
        )
        and re.search(r"\b(?:what|whats|what's|how much|when|who)\b", text)
    )


def asks_for_listings(question: str) -> bool:
    """True only for advertised listing ads, not Prop-AI rent/project browse.

    "Show me 1 bedroom apartments for rent in Dubai Marina" is Prop-AI first
    (projects, recorded rents, sales). "Show me listings in JVC" is the ads table.
    """

    text = (question or "").lower()
    if not text:
        return False

    if re.search(r"\b(?:investment|yield|roi)\b", text):
        return False
    if re.search(r"\bprojects?\b", text) and not re.search(r"\blistings?\b", text):
        return False
    return bool(re.search(r"\blistings?\b", text))


def normalize_for_match(text: str) -> str:
    """Lowercase, collapse stretched letters, and expand short forms.

    Used before a name is compared with a stored row. The stored row is
    still the source of the answer.
    """

    if not text:
        return ""

    text = collapse_stretched_letters(text).lower().strip()
    text = text.replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _expand_short_forms(text)
    text = _swap_project_words(text)
    return re.sub(r"\s+", " ", text).strip()


# Spoken questions arrive with hesitations ("So, uh, explain about ..."). Left in,
# the commas make "so" and "uh" look like a list of project names.
# "um" but never "umm": Umm Suqeim and Umm Al Quwain are places.
_HESITATIONS = re.compile(r"\b(?:uh+|um|erm+|hmm+|ahh?)\b,?")
_LEAD_FILLERS = re.compile(r"^(?:(?:so|okay|ok|well|yeah|yes|and|like|alright|right)\b[\s,]*)+")


def _strip_speech_fillers(text: str) -> str:
    text = _HESITATIONS.sub(" ", text)
    text = re.sub(r"\s*,\s*(?:,\s*)+", ", ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    return _LEAD_FILLERS.sub("", text).strip(" ,")


def _collapse_voice_commas(text: str) -> str:
    """Voice STT often inserts commas between words of a place name.

    "Jumeirah, Village, Circle" and "Business, Bay" become normal place phrases.
    Real project lists like "Serenz, Azizi Ruby, Samana Waves" keep their commas
    because at least one part has more than one word.
    """
    if "," not in (text or ""):
        return text

    def join_run(match: re.Match) -> str:
        return re.sub(r"\s*,\s*", " ", match.group(0))

    # Three or more single-token comma parts: almost always a spoken place name.
    text = re.sub(
        r"\b[a-z0-9]+(?:\s*,\s*[a-z0-9]+){2,}\b",
        join_run,
        text,
    )
    # Two single words with a comma, in a place slot: "in Business, Bay" or
    # "Business, Bay projects". Not a hard-coded place list.
    text = re.sub(
        r"(?<=\b(?:in|at)\s)([a-z0-9]+)\s*,\s*([a-z0-9]+)\b",
        r"\1 \2",
        text,
    )
    text = re.sub(
        r"\b([a-z0-9]+)\s*,\s*([a-z0-9]+)(?=\s+projects?\b)",
        r"\1 \2",
        text,
    )
    return text


def _normalize_place_phrase(value: str) -> str:
    """Strip lead words and speech commas from a place-like phrase."""
    text = re.sub(r"\s*,\s*", " ", value or "")
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(?:the|about(?:\s+the)?)\s+", "", text).strip()


def prepare_user_question(text: str) -> str:
    """Read a messy or slang question as the plain request."""

    if not text:
        return ""

    text = collapse_stretched_letters(text).lower().strip()
    text = text.replace("\u2019", "'").replace("&", " and ")
    text = re.sub(r"[^a-z0-9,\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _normalize_bedrooms(text)
    text = repair_typed_question(text)
    # "hand over projects in 2028" → "handover projects in 2028"
    text = re.sub(r"\bhand[\s-]+over\b", "handover", text)
    text = re.sub(r"\b(?:yo|pls|lemme|wanna)\b", " ", text)
    text = _strip_speech_fillers(text)
    text = _collapse_voice_commas(text)
    text = re.sub(r"\bplease\b", " ", text)
    text = re.sub(r"\bgimme\b", "give me", text)
    text = re.sub(r"\bstuff\b", "projects", text)
    text = _expand_short_forms(text)
    text = _swap_project_words(text)
    return re.sub(r"\s+", " ", text).strip()


def display_phrase(value: str) -> str:
    words = str(value or "").split()
    return " ".join(
        word[:1].upper() + word[1:] if word else word
        for word in words
    )


def _strip_lead(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _LEAD.sub("", text).strip()
        text = re.sub(r"^(?:all|the)\s+", "", text).strip()
    text = re.sub(
        r"^(?:details for|information about|info about)\s+",
        "",
        text,
    ).strip()
    return text


def _clean_stem(value: str) -> str:
    stem = re.sub(r"\s+projects?$", "", (value or "").strip()).strip()
    return stem.strip(" ,")


def _name_parts(text: str) -> list:
    if "," not in (text or ""):
        return []

    parts = []
    for chunk in re.split(r",|\band\b", text):
        chunk = _strip_lead(chunk.strip())
        chunk = _clean_stem(chunk)
        if chunk and chunk not in {"and", "or"}:
            parts.append(chunk)
    return parts if len(parts) >= 3 else []


def is_attribute_phrase(text: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return bool(tokens & _ATTRIBUTE_TOKENS)


def is_group_attribute_question(question: str) -> bool:
    """A follow-up about price, handover, or bedrooms of the current projects.

    ``What are their handover dates?`` stays about those projects. It is
    not a search for a developer named ``handover dates``.
    """

    text = prepare_user_question(question)
    if not text or _BROWSE_LEAD.match(text):
        return False
    if not is_attribute_phrase(text):
        return False
    return bool(_GROUP_REFERENCE.search(text))


def interpret_search(question: str) -> dict:
    """Decide the search shape before any single entity is allowed to win."""

    raw = prepare_user_question(question)
    if not raw:
        return {"kind": "none"}

    compare = re.match(
        r"^compare\s+(.+?)\s+(?:and|vs|versus)\s+(.+)$",
        raw,
    )
    if compare:
        return {
            "kind": "compare",
            "names": [
                compare.group(1).strip(),
                compare.group(2).strip(),
            ],
        }

    pattern = re.search(
        r"(?:starting with|containing|contains)\s+(.+)$",
        raw,
    )
    if pattern:
        rest = pattern.group(1).strip()
        developer = None
        by_developer = re.match(r"^(.+?)\s+by\s+(.+)$", rest)
        if by_developer:
            stem = _clean_stem(by_developer.group(1))
            developer = by_developer.group(2).strip()
        else:
            stem = _clean_stem(rest)
        if stem:
            return {
                "kind": "name_pattern",
                "stem": stem,
                "developer": developer,
                "starts_with": "starting with" in raw,
            }

    parts = _name_parts(raw)
    if parts:
        return {"kind": "multi_name", "names": parts}

    body = _strip_lead(raw)

    by_name = re.match(r"^(.+?)\s+projects?\s+by\s+(.+)$", body)
    if by_name:
        return {
            "kind": "name_pattern",
            "stem": _clean_stem(by_name.group(1)),
            "developer": by_name.group(2).strip(),
            "starts_with": False,
        }

    developed = re.match(
        r"^projects?\s+(?:developed by|by)\s+(.+)$",
        body,
    )
    if developed:
        return {"kind": "developer", "developer": developed.group(1).strip()}

    does_have = re.match(
        r"^projects?\s+does\s+(.+?)\s+have$",
        body,
    )
    if does_have:
        return {"kind": "developer", "developer": does_have.group(1).strip()}

    belong = re.match(
        r"^projects?\s+belong to\s+(.+?)\s+in\s+(.+)$",
        body,
    )
    if belong:
        return {
            "kind": "developer_community",
            "developer": belong.group(1).strip(),
            "community": belong.group(2).strip(),
        }

    developer_place = re.match(
        r"^(.+?)\s+projects?\s+in\s+(.+)$",
        body,
    )
    if developer_place:
        developer = developer_place.group(1).strip()
        community = developer_place.group(2).strip()
        # Drop trailing intent words: "jvc to invest" → "jvc"
        community = re.sub(
            r"\s+(?:to|for)\s+(?:invest(?:ment|ing)?|buy(?:ing)?)\b.*$",
            "",
            community,
            flags=re.IGNORECASE,
        ).strip()
        developer_tokens = set(re.findall(r"[a-z0-9]+", developer.lower()))
        developer_is_filler = (
            not developer_tokens
            or developer_tokens <= _GENERIC_WORDS
            or is_attribute_phrase(developer)
        )
        # "handover projects in 2028" is a year filter, not a place named 2028.
        if re.fullmatch(r"20\d{2}", community or ""):
            return {"kind": "none"}
        if developer not in {"project", "projects"}:
            if developer_is_filler:
                if community:
                    return {
                        "kind": "community",
                        "community": community,
                    }
                return {"kind": "none"}
            return {
                "kind": "developer_community",
                "developer": developer,
                "community": community,
            }

    community = re.match(
        r"^projects?\s+(?:are\s+|available\s+|located\s+|that are\s+)*(?:in|at)\s+(.+)$",
        body,
    )
    if community:
        place = _normalize_place_phrase(_place_only(community.group(1)))
        if place:
            return {"kind": "community", "community": place}

    stem_only = re.match(r"^(.+?)\s+projects?$", body)
    if stem_only:
        stem = _normalize_place_phrase(_clean_stem(stem_only.group(1)))
        if stem and stem not in {"project", "projects"} and stem not in _GENERIC_WORDS:
            if len(stem.split()) == 1:
                return {"kind": "developer", "developer": stem}
            # "Name by Developer projects" stays a project pattern. Any other
            # multi-word "X projects" is treated as a place; retrieval matches
            # X against the live community catalog, then falls through to
            # project resolution when it is not a place.
            if " by " in stem:
                return {
                    "kind": "name_pattern",
                    "stem": stem,
                    "developer": None,
                    "starts_with": False,
                }
            if re.search(r"\ball\b", raw):
                from app.retrieval.propai_catalog import known_dubai_label

                if not known_dubai_label(stem):
                    return {"kind": "name_pattern", "stem": stem, "developer": None, "starts_with": False}
            return {"kind": "community", "community": stem}

    mentioned = _mentioned_name(raw)
    # "tell me about Morocco Cluster in International City" is a place,
    # not a project named that whole phrase. Let entity resolution win.
    place_phrase = re.match(
        r"^(.+?)\s+(?:in|at)\s+(.+)$",
        body,
    )
    if place_phrase and not re.search(r"\bprojects?\b", body):
        left = place_phrase.group(1).strip()
        right = _place_only(place_phrase.group(2))
        # "1 bedroom apartments for rent in Dubai Marina" is a place browse.
        if left and right and not _specific_tokens(left, right):
            return {"kind": "community", "community": right}
        if left and right and _specific_tokens(left):
            return {"kind": "none"}

    if body and _BROWSE_LEAD.match(prepare_user_question(question) or raw):
        if (
            body not in {"project", "projects"}
            and "project" not in body.split()[:1]
            and _specific_tokens(body)
            and not re.search(
                r"\b(?:invest(?:ment|ments|ing)?|yield|roi)\b",
                body,
            )
        ):
            return {"kind": "project", "name": body, "browse": True}

    if mentioned:
        return {"kind": "none", "mentioned_name": mentioned}

    return {"kind": "none"}


def _mentioned_name(text: str) -> str:
    match = re.search(
        r"(?:price|prices|cost|bedrooms?|handover|developer|status|"
        r"amenities|size|details|information|payment\s+plans?)\s+"
        r"(?:of|for|about)\s+(.+)$",
        text,
    )
    if not match:
        match = re.search(
            r"(?:create|show|give|tell(?:\s+me)?)\s+"
            r"(?:a\s+|the\s+|me\s+(?:a\s+|the\s+)?)?"
            r"payment\s+plans?\s+for\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
    if not match:
        return ""
    name = _clean_stem(match.group(1))
    if not name or name in {"these", "those", "them", "their"}:
        return ""
    return name


def subject_for(shape: dict) -> tuple:
    """Return the phrase to name when a search finds nothing, and its kind."""

    kind = (shape or {}).get("kind")
    if kind == "community":
        return display_phrase(shape.get("community")), "place"
    if kind == "developer":
        return display_phrase(shape.get("developer")), "developer"
    if kind == "developer_community":
        developer = display_phrase(shape.get("developer"))
        community = display_phrase(shape.get("community"))
        return f"{developer} projects in {community}", "developer_community"
    if kind == "name_pattern":
        return display_phrase(shape.get("stem")), "pattern"
    if kind == "project":
        return display_phrase(shape.get("name")), "project"
    if kind == "multi_name":
        names = [
            display_phrase(name)
            for name in (shape.get("names") or [])
            if name
        ]
        return ", ".join(names), "project"
    mentioned = (shape or {}).get("mentioned_name")
    if mentioned:
        return display_phrase(mentioned), "project"
    return "", ""


def _specific_tokens(text: str, place: str = "") -> list:
    place_tokens = set((place or "").lower().split())
    tokens = []
    for token in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if token.isdigit() or token in _GENERIC_WORDS or token in place_tokens:
            continue
        if token in _CITIES or any(token in city.split() for city in _CITIES):
            continue
        tokens.append(token)
    return tokens


def _bedroom_count(text: str):
    match = re.search(r"\b(\d+)\s+bedrooms?\b", text or "")
    if match:
        return int(match.group(1))
    words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    }
    match = re.search(
        r"\b(one|two|three|four|five|six)\s+bedrooms?\b",
        text or "",
    )
    if match:
        return words[match.group(1)]
    if re.search(r"\bstudio\s+bed", text or ""):
        return 0
    return None


def _mentioned_place(text: str) -> str:
    match = re.search(r"\b(?:in|at)\s+(.+)$", text or "")
    if not match:
        return ""
    return _place_only(match.group(1))


def catalog_request(question: str):
    """A browse that names no project: a city, a community list, or prices.

    ``Show me proprties in dubai and communities`` and
    ``show me the 1bed room AED, bedrooms and prices`` land here.
    A named tower, developer, or comparison stays on the existing search.
    """

    text = prepare_user_question(question)
    if not text or comparison_pair(text):
        return None
    if re.search(
        r"\b(?:invest(?:ment|ments|ing)?|compare|versus|vs|better|yield|roi)\b",
        text,
    ):
        return None
    # Year handover asks are filter retrieval, not catalog browse.
    if re.search(
        r"\b(?:hand[\s-]?over|completion)\b.*\b20\d{2}\b"
        r"|\b20\d{2}\b.*\b(?:hand[\s-]?over|completion)\b",
        text,
    ):
        return None
    if re.search(r"\b(?:first|second|third|these|those|them|their)\b", text):
        return None

    shape = interpret_search(text)
    kind = shape.get("kind")
    if kind in {"compare", "name_pattern", "developer_community"}:
        return None
    if kind == "multi_name" and any(
        _specific_tokens(name) for name in (shape.get("names") or [])
    ):
        return None
    if kind == "developer" and str(shape.get("developer") or "").lower() not in _GENERIC_WORDS:
        return None
    if shape.get("mentioned_name"):
        return None

    place = ""
    if kind == "community":
        place = str(shape.get("community") or "").strip()
        if place.lower() not in _CITIES:
            return None
    else:
        place = _mentioned_place(text)
        if place and place.lower() not in _CITIES and _specific_tokens(text, place):
            return None

    if kind == "project" and _specific_tokens(shape.get("name") or "", place):
        return None
    if _specific_tokens(text, place):
        return None

    asks_community = bool(re.search(r"\bcommunities\b", text))
    asks_project = bool(re.search(r"\bprojects?\b", text))
    asks_price = bool(re.search(r"\b(?:prices?|aed|cost|rent)\b", text))
    bedrooms = _bedroom_count(text)
    asks_bedroom = bedrooms is not None or bool(re.search(r"\bbedrooms?\b", text))

    if not (asks_community or asks_project or asks_price or asks_bedroom or place):
        return None

    listings = bool(re.search(r"\blistings?\b", text))
    projects = bool(asks_project and bedrooms is None)
    communities = asks_community
    if place and not listings and not projects and not communities:
        projects = True
        communities = True
    if not listings and not projects and not communities:
        if asks_bedroom or asks_price:
            # City-wide "2 bedroom apartments" is Prop-AI projects, not ads.
            return None
        projects = True

    return {
        "place": place,
        "communities": communities,
        "projects": projects,
        "listings": listings,
        "bedrooms": bedrooms,
    }
