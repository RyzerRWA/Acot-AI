"""Verified answers for common questions about one project."""

import re
from decimal import Decimal, InvalidOperation


_FACT_FIELDS = r"(?:(?:current|latest)\s+)?starting price|handover(?: date)?|developer|amenities|service charges?"
_FIELD_OF = re.compile(rf"(?:what (?:is|are) |show me |give me |tell me )?(?:the )?(?:{_FACT_FIELDS})\s+(?:of|for|at|in)\s+(.+)", re.I)
_DEVELOPER_ASK = re.compile(r"who (?:developed|built|is developing)\s+(.+)", re.I)
_HANDOVER_ASK = re.compile(r"when (?:will|does|is)\s+(.+?)\s+(?:hand\s*over|(?:be|become) ready|be handed over|due to hand over)", re.I)
_AMENITIES = r"(?:swimming pool|pool|gym|parking|balcon(?:y|ies)|playground|garden|court|sauna|spa)"
_AMENITY_ASK = re.compile(rf"does\s+(.+?)\s+(?:offer|have)\s+(.*?\b(?:{_AMENITIES}|amenit(?:y|ies))\b.*)", re.I)
_NAMED_PROJECT_ASK = re.compile(r"(?:tell me about|show me|give me details (?:of|for|about))\s+(?:the )?(?:project|building)\s+(.+)", re.I)
_NAMED_SALES_ASK = re.compile(r"(?:(?:show me|list|give me)\s+)?(?:the\s+)?(?:recent|latest|last\s+\d+)\s+(?:sales|transactions)(?:\s+details)?\s+(?:of|for|at|in)\s+(.+)", re.I)
_REFERENCE = re.compile(r"\b(?:this|these|those|their|them|each|which|any|here|there|the first|the second)\b", re.I)
_NUMBERS = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|m|k)\b)?", re.I)


def explicit_fact_subject(question: str) -> str | None:
    """A complete named subject in a direct fact request, even if it is missing."""
    text = question.strip(" .?!")
    for pattern in (_FIELD_OF, _DEVELOPER_ASK, _HANDOVER_ASK, _AMENITY_ASK, _NAMED_PROJECT_ASK, _NAMED_SALES_ASK):
        match = pattern.fullmatch(text)
        if match:
            name = match[1].strip(" .?!'\"")
            if len(name) >= 3 and re.search(r"[a-z]", name, re.I) and not _REFERENCE.search(name):
                return name
    return None


def asks_for_project_sales(question: str) -> bool:
    return bool(_NAMED_SALES_ASK.fullmatch(question.strip(" .?!")))


def project_choice(question: str, candidates: list[dict]) -> tuple[dict | None, str | None, list[str]]:
    """Use an explicitly named community to distinguish identical project names."""
    from app.retrieval.place_lock import norm_place
    from app.retrieval.propai_catalog import place_named

    outside_name = question
    for name in {str(item["name"]) for item in candidates}:
        outside_name = re.sub(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", " ", outside_name, flags=re.I)
    area = place_named(outside_name)
    if area and area.casefold() != "dubai":
        allowed = norm_place(area)
        within = [row for row in candidates if any(
            re.sub(r"\s*\([A-Z]{2,5}\)$", "", norm_place(str(row.get(key) or ""))) == allowed
            for key in ("master_project", "area", "community", "sub_community")
        )]
        if not within:
            name = candidates[0]["name"]
            return None, f'I couldn’t verify a project named **{name}** in **{area}**. Can you confirm the full name or community?', []
        candidates = within
    if len(candidates) == 1:
        return candidates[0], None, []
    labels = list(dict.fromkeys(
        f"**{item['name']}**" + (f" in {place}" if (place := item.get("master_project") or item.get("community") or item.get("area")) else "")
        for item in candidates
    ))
    if len(labels) == 1:
        return None, f"More than one project matches {labels[0]}. Which phase or developer do you mean?", []
    # A bare area reply can resolve the original question only when each
    # candidate is the same named project and the user has not specified an area.
    choices = []
    if not area and len({item["name"].casefold() for item in candidates}) == 1:
        choices = list(dict.fromkeys(
            place for item in candidates if (place := item.get("master_project") or item.get("area"))
        ))
    return None, "Which project do you mean? " + " or ".join(labels[:4]) + "?", choices


def verified_fact_answer(question: str, project: dict, sheet: dict) -> str | None:
    """Return only the requested fields and disclose fields that could not be verified."""
    name = project["name"]
    asked = question.casefold()
    if not any(pattern.fullmatch(question.strip(" .?!")) for pattern in (_FIELD_OF, _DEVELOPER_ASK, _HANDOVER_ASK, _AMENITY_ASK)):
        return None
    if re.search(r"\b(?:compare|versus|vs|cheapest|highest|median|average|roi|yield)\b", asked):
        return None
    details = []
    requests_developer = bool(re.search(r"\b(?:developer|who (?:developed|built|is developing))\b", asked))
    requests_handover = bool(re.search(r"\b(?:hand\s*over|handed over)\b", asked))
    requests_start = bool(re.search(r"\bstarting price\b", asked))
    requests_amenities = bool(re.search(r"\bamenit(?:y|ies)\b", asked) or _AMENITY_ASK.fullmatch(question.strip(" .?!")))
    requests_charge = bool(re.search(r"\bservice charges?\b", asked))
    if requests_developer:
        developer = project.get("developer")
        details.append(f"Developer: **{developer}**." if developer else "I don’t have a confirmed developer name.")
    if requests_handover:
        delivery = str(project.get("status_group") or sheet.get("delivery_status") or "").strip().casefold()
        status = str(project.get("offplan_status") or "").strip().casefold()
        due = str(project.get("end_date") or "")[:10]
        if delivery in {"completed", "handed over", "finished"} or status in {"ready", "completed"}:
            details.append("Handover status: completed.")
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", due):
            details.append(f"Recorded handover target: **{due}**. Actual completion is unconfirmed.")
        else:
            details.append("I don’t have a confirmed handover date.")
    if requests_start:
        from app.answers.intent_route import parse_bedrooms

        beds = parse_bedrooms(question)
        prices = []
        # Layout prices are project starting prices. Bedroom-filtered pricing
        # requires an exact layout type, so leave those requests to that reader.
        if beds:
            return None
        for row in sheet.get("layouts") or []:
            try:
                price = Decimal(str(row.get("starting_price_from", "")).replace(",", ""))
            except (InvalidOperation, AttributeError):
                continue
            if price.is_finite() and price > 0:
                prices.append(int(price))
        details.append(f"Recorded starting price: **AED {min(prices):,}**. Current availability is unconfirmed."
                       if prices else "I don’t have a verified starting price for this project.")
    if requests_amenities:
        amenities = [str(item).strip() for item in (sheet.get("amenities") or []) if isinstance(item, str) and item.strip()]
        if amenities:
            inquiry = _AMENITY_ASK.fullmatch(question.strip(" .?!"))
            if inquiry:
                feature = re.sub(r"^(?:a|an|the)\s+", "", inquiry[2], flags=re.I)
                acceptable = {feature.casefold()}
                if feature.casefold() in {"pool", "swimming pool"}:
                    acceptable.update({"pool", "swimming pool"})
                if re.fullmatch(_AMENITIES, feature, re.I) and any(
                    item.casefold().rstrip(".") in acceptable for item in amenities
                ):
                    details.append(f"Yes. The listed amenities include **{feature}**.")
                else:
                    details.append(f"I can’t confirm **{feature}**. Listed amenities include " + ", ".join(dict.fromkeys(amenities)) + ".")
            else:
                details.append("Listed amenities: " + ", ".join(dict.fromkeys(amenities)) + ".")
        else:
            details.append("I don’t have a confirmed amenity list for this project.")
    if requests_charge:
        details.append("I don’t have a verified annual service charge for the specific unit. The rate, billing period, and chargeable area are needed.")
    if not details:
        return None
    community = project.get("master_project") or project.get("area")
    title = f"**{name}**" + (f" in **{community}**" if community else "")
    return title + "\n\n" + "\n\n".join(details)


def has_unverified_numbers(answer: str, facts: str, question: str = "") -> bool:
    """Reject newly invented numbers while permitting user-provided values and rounded renderings of verified figures."""
    def numbers(text: str, allow_budget_scale: bool = False) -> set[Decimal]:
        text = re.sub(r"https?://[^\s<>()\"]+", "", text)
        has_budget_scale = allow_budget_scale and bool(
            re.search(r"\b(?:budget|price|cost|spend|under|upto|up\s+to|aed|dirham|m[iou]ll?i?on|mil|mln|k|m)\b", text, re.I)
        )
        values: set[Decimal] = set()
        for match in _NUMBERS.finditer(text):
            number, _, unit = re.match(r"([\d,.]+)(\s*)(\w*)", match[0]).groups()
            try:
                raw_val = Decimal(number.replace(",", ""))
            except InvalidOperation:
                continue
            scale = {"million": 1_000_000, "m": 1_000_000, "thousand": 1_000, "k": 1_000}.get(unit.lower(), 1)
            val = raw_val * scale
            values.add(val)
            # If user wrote e.g. "budget 5-9 mollion" (typo or shorthand), allow both 5 and 5,000,000 / 5,000.
            if has_budget_scale and scale == 1 and 0 < raw_val <= 500:
                values.add(raw_val * 1_000_000)
                values.add(raw_val * 1_000)
        return values

    def is_verified(val: Decimal, end_pos: int, text: str, verified: set[Decimal], has_rents_and_sales: bool) -> bool:
        if val in verified:
            return True
        if val > 100:
            for ref in verified:
                if ref > 100 and abs(val - ref) <= abs(ref) * Decimal("0.03"):
                    return True
        # Gross yield / percentage comparison directly following '%' when both rent and sale stats are in facts.
        tail = text[end_pos:end_pos + 2].lstrip()
        if tail.startswith("%") and has_rents_and_sales and Decimal(0) < val <= Decimal(25):
            return True
        return False

    verified = numbers(facts) | numbers(question, allow_budget_scale=True)
    if re.search(r"_12m\b|\blast_12m\b", facts):
        verified.add(Decimal(12))
    if re.search(r"_24m\b", facts):
        verified.add(Decimal(24))
    has_rents_and_sales = '"rents"' in facts and '"sales"' in facts
    prose = re.sub(r"https?://[^\s<>()\"]+", "", re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer))
    for match in _NUMBERS.finditer(prose):
        number, _, unit = re.match(r"([\d,.]+)(\s*)(\w*)", match[0]).groups()
        try:
            raw_val = Decimal(number.replace(",", ""))
        except InvalidOperation:
            continue
        scale = {"million": 1_000_000, "m": 1_000_000, "thousand": 1_000, "k": 1_000}.get(unit.lower(), 1)
        val = raw_val * scale
        if not is_verified(val, match.end(), prose, verified, has_rents_and_sales):
            return True
    return False
