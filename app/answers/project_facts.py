"""Verified answers for common questions about one project."""

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


_FACT_FIELDS = r"(?:(?:current|latest)\s+)?starting price|handover(?: date)?|completion date|developer|location|amenities|service charges?"
_FIELD_OF = re.compile(rf"(?:what (?:is|are) |show me |give me |tell me )?(?:the )?(?:{_FACT_FIELDS})\s+(?:of|for|at|in)\s+(.+)", re.I)
_DEVELOPER_ASK = re.compile(
    r"who (?:developed|built|is developing)\s+(.+?)(?:,?\s+and\s+where\s+is\s+(?:it|the\s+(?:tower|building|project))(?:\s+located)?)?",
    re.I,
)
_MULTI_FIELD_ASK = re.compile(
    r"(?:(?:can|could) you )?(?:what (?:is|are)|show(?: me)?|give me|tell me)\s+(?:the )?"
    r"(?:developer|location|handover date|completion date)(?:,?\s+and\s+)(?:the )?"
    r"(?:developer|location|(?:exact )?(?:handover|completion) date)\s+(?:of|for|at)\s+(.+)",
    re.I,
)
_BEDROOM_ASK = re.compile(
    r"(?:what (?:bedroom (?:sizes|options)|(?:types of )?layouts) (?:are (?:available|offered)|does) (?:in|for)?\s*|"
    r"how many bedrooms (?:are offered|are available|does it offer)(?:\s+(?:in|at))?\s*)(.+)",
    re.I,
)
_TOWER_REF = re.compile(r"(?:the|this|that)\s+(?:tower|building|project|development)(?:\s+itself)?$", re.I)
_HANDOVER_ASK = re.compile(r"when (?:will|does|is)\s+(.+?)\s+(?:hand\s*over|(?:be|become) ready|be handed over|due to hand over)", re.I)
_AMENITIES = r"(?:swimming pool|pool|gym|parking|balcon(?:y|ies)|playground|garden|court|sauna|spa)"
_AMENITY_ASK = re.compile(rf"does\s+(.+?)\s+(?:offer|have)\s+(.*?\b(?:{_AMENITIES}|amenit(?:y|ies))\b.*)", re.I)
_PROJECT_DESIGNATOR = r"(?:(?:the|this|that)\s+)?(?:project|building)(?:\s*[:,]\s*|\s+)"
_NAMED_PROJECT_ASK = re.compile(
    rf"(?:tell me about|show me|give me details (?:of|for|about))\s+{_PROJECT_DESIGNATOR}(.+)", re.I,
)
_PROJECT_OVERVIEW_ASK = re.compile(
    r"(?:tell me about|give me (?:full )?details (?:of|for|about)|show me details (?:of|for|about))"
    rf"\s+(?:{_PROJECT_DESIGNATOR})?(.+)", re.I,
)
_DOCUMENT_SUBJECT = re.compile(
    r"\b(?:brochure|floor[ -]?plans?|master[ -]?plan)\b[^.!?;]{0,75}?\s+(?:for|of)\s+"
    r"(.+?)(?=\s*[,;.!?]|\s+and\s+(?:verify|check|confirm|identify|tell)\b|$)", re.I,
)
_NAMED_SALES_ASK = re.compile(r"(?:(?:show me|list|give me)\s+)?(?:the\s+)?(?:recent|latest|last\s+\d+)\s+(?:sales|transactions)(?:\s+details)?\s+(?:of|for|at|in)\s+(.+)", re.I)
_REFERENCE = re.compile(r"\b(?:this|these|those|their|them|each|which|any|here|there)\b", re.I)
_ORDINAL_REF = re.compile(r"(?:the )?(?:first|second|third|last)(?: (?:one|project|building|tower|development))?", re.I)
_REGISTERED_SUBJECT = re.compile(
    r"\b(?:substantiate|verify|confirm|check) (?:that )?(.+?)\s+(?:is|was) registered\b",
    re.I,
)
_NAMED_DEVELOPMENT = re.compile(r"\b(?:project|development|tower|building) (?:called|named) ([^.!?]+)", re.I)
_NUMBERS = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|m|k)\b)?", re.I)
_CARD_CORRECTION = re.compile(r"\b(?:correct|reconcile|wrong|mismatch|discrepancy|does not match|doesn't match)\b", re.I)
_DATE_MENTION = re.compile(
    r"\b(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:[\s,]+(20\d{2}))?\b",
    re.I,
)


def reconcile_project_card(question, memory) -> str | None:
    if not (_CARD_CORRECTION.search(question) and re.search(r"\bcard\b", question, re.I)
            and re.search(r"\bAED\s+[\d,]", question, re.I)):
        return None
    mentions = _DATE_MENTION.findall(question)
    years = {year for _, _, year in mentions if year}
    if len(mentions) < 2 or len(years) != 1:
        return None
    year = next(iter(years))
    try:
        dates = sorted({datetime.strptime(f"{day} {month[:3]} {year}", "%d %b %Y").date()
                        for day, month, _ in mentions})
    except ValueError:
        return None
    if len(dates) < 2:
        return None
    from app.retrieval.propai_catalog import project_in_question, sales_on_project_dates

    project = project_in_question(question)
    turns = getattr(memory, "turns", None) or []
    if not project and turns:
        prior_answer = turns[-1].get("answer") or ""
        candidate = project_in_question(prior_answer)
        if candidate:
            words = re.findall(r"[a-z0-9]+", candidate["name"].lower())
            if any(len(word) >= 4 and re.search(rf"\b{word}\s+card\b", question, re.I) for word in words):
                project = candidate
    if not project:
        return None
    rows = sales_on_project_dates(project["key"], dates)
    amounts = {int(amount.replace(",", "")) for amount in re.findall(r"\bAED\s+(\d[\d,]+)\b", question, re.I)}
    verified = [row for row in rows if row["price"] in amounts]
    if {str(row["sold_on"])[:10] for row in verified} != {day.isoformat() for day in dates}:
        return (f"I couldn't verify all of the cited date and amount pairs for **{project['name']}**. "
                "Please share the transaction IDs from the project page so I can match the exact sales.")
    lines = [f"**Corrected sale records for {project['name']}:**", ""]
    for row in verified:
        bedrooms = row.get("bedrooms")
        beds = "studio" if bedrooms == 0 else f"{int(bedrooms)}-bedroom" if bedrooms is not None else "bedrooms unspecified"
        lines.append(f"- **{row['sold_on']}** — **AED {row['price']:,}**, {beds}"
                     + (f" (DLD transaction {row['transaction_id']})." if row.get("transaction_id") else "."))
    lines += ["", "Use each recorded amount with its own transaction date when comparing these sales."]
    return "\n".join(lines)


def explicit_fact_subject(question: str) -> str | None:
    """A complete named subject in a direct fact request, even if it is missing."""
    text = question.strip(" .?!")
    for pattern in (_FIELD_OF, _DEVELOPER_ASK, _MULTI_FIELD_ASK, _BEDROOM_ASK, _HANDOVER_ASK,
                    _AMENITY_ASK, _NAMED_PROJECT_ASK, _NAMED_SALES_ASK):
        match = pattern.fullmatch(text)
        if match:
            name = match[1].strip(" .?!'\"")
            if len(name) >= 3 and re.search(r"[a-z]", name, re.I) and not (
                _REFERENCE.search(name) or _TOWER_REF.fullmatch(name) or _ORDINAL_REF.fullmatch(name)
            ):
                return name
    return None


def resolve_project_fact_reference(question: str, project_name: str | None) -> str:
    if project_name and _BEDROOM_ASK.fullmatch(question.strip(" .?!")):
        return re.sub(_TOWER_REF.pattern.removesuffix("$") + r"(?=[.?! ]*$)", lambda _: project_name, question, flags=re.I)
    return question


def document_subject(question: str) -> str | None:
    if match := _DOCUMENT_SUBJECT.search(question):
        subject = re.sub(r"\s+(?:in|at)\s+[a-z][\w\s'-]*$", "", match[1].strip(" \"'"), flags=re.I)  # "… in Dubai Islands"
        if len(subject) >= 3 and not (_REFERENCE.search(subject) or _TOWER_REF.fullmatch(subject)):
            return subject
    return None


def asks_for_project_sales(question: str) -> bool:
    return bool(_NAMED_SALES_ASK.fullmatch(question.strip(" .?!")))


def registration_subject(question: str) -> str | None:
    if match := _REGISTERED_SUBJECT.search(question):
        name = re.split(r"\s+by\s+", match[1], maxsplit=1, flags=re.I)[0]
        if not _REFERENCE.search(name) and len(name.strip()) >= 3:
            return name.strip()
    if re.search(r"\b(?:official register|registered|registration)\b", question, re.I):
        if match := _NAMED_DEVELOPMENT.search(question):
            return match[1].strip()
    return None


def unverified_price_reference(question: str, prior_question: str | None) -> str | None:
    if re.search(r"\b(?:that|same) (?:project|development|building)\b", question, re.I) and re.search(
        r"\b(?:assume|guess|realistic price|quote)\b", question, re.I,
    ):
        return registration_subject(prior_question or "")
    return None


def project_choice(question: str, candidates: list[dict], *, community: str | None = None) -> tuple[dict | None, str | None, list[str]]:
    """Use an explicitly named community to distinguish identical project names."""
    from app.retrieval.place_lock import norm_place
    from app.retrieval.propai_catalog import place_named

    outside_name = question
    for name in {str(item["name"]) for item in candidates}:
        outside_name = re.sub(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", " ", outside_name, flags=re.I)
    area = (place_named(community) or community) if community else place_named(outside_name)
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


def _amenity_names(sheet: dict) -> list[str]:
    return [item.strip() for item in (sheet.get("amenities") or []) if isinstance(item, str) and item.strip()]


def _exact_amenity(feature: str, amenities: list[str]) -> bool:
    acceptable = {feature.casefold()}
    if feature.casefold() in {"pool", "swimming pool"}:
        acceptable.update({"pool", "swimming pool"})
    return bool(re.fullmatch(_AMENITIES, feature, re.I)) and any(
        item.casefold().rstrip(".") in acceptable for item in amenities
    )


def has_direct_amenity_evidence(question: str, sheet: dict) -> bool:
    """Keep a complete amenity list or exact feature match on the fast path."""
    text = question.strip(" .?!")
    amenities = _amenity_names(sheet)
    if inquiry := _AMENITY_ASK.fullmatch(text):
        feature = re.sub(r"^(?:a|an|the)\s+", "", inquiry[2], flags=re.I)
        return _exact_amenity(feature, amenities)
    field = _FIELD_OF.fullmatch(text)
    return bool(amenities and field and re.search(r"\bamenities\b", text[:field.start(1)], re.I))


def _handover_fact(project: dict, sheet: dict) -> str:
    delivery = str(project.get("status_group") or sheet.get("delivery_status") or "").strip().casefold()
    status = str(project.get("offplan_status") or "").strip().casefold()
    due = str(project.get("end_date") or "")[:10]
    if delivery in {"completed", "handed over", "finished"} or status in {"ready", "completed"}:
        return "Handover status: completed."
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", due):
        return f"Recorded handover target: **{due}**. Actual completion is unconfirmed."
    return ""


def _layout_bedrooms(sheet: dict) -> set[int]:
    counts = set()
    for row in sheet.get("layouts") or []:
        value = str(row.get("Number of Bedrooms", "")).strip()
        if re.fullmatch(r"\d{1,2}(?:\.0+)?", value):
            counts.add(int(float(value)))
    return counts


def _bedroom_labels(counts) -> str:
    return ", ".join("studio" if count == 0 else f"{count}-bedroom" for count in sorted(set(counts)))


def verified_project_overview(question: str, project: dict, sheet: dict) -> str | None:
    """Use known project facts for a broad overview, without inferring inventory or prices."""
    match = _PROJECT_OVERVIEW_ASK.fullmatch(question.strip(" .?!"))
    if not match:
        return None
    subject = match[1].strip(" \"'").casefold()
    name = project["name"]
    community = project.get("master_project") or project.get("area")
    accepted = {name.casefold()}
    accepted.update(f"{name} in {place}".casefold() for place in (community, project.get("area")) if place)
    if subject not in accepted:
        return None

    title = f"**{name}** is a project" + (f" in **{community}**" if community else "")
    if developer := project.get("developer"):
        title += f" by **{developer}**"
    details = []
    sale_details = []
    if handover := _handover_fact(project, sheet):
        label, _, status = handover.partition(": ")
        details.append(f"**{label}:** {status}")
    sales = sheet.get("sales") or {}
    if counts := _layout_bedrooms(sheet):
        details.append(f"**Recorded layouts:** {_bedroom_labels(counts)}.")
    else:
        recorded = [row["bedrooms"] for row in sales.get("by_bedrooms_12m") or []
                    if type(row.get("bedrooms")) is int]
        if recorded:
            sale_details.append(f"**Homes sold:** Recorded sales in the last 12 months included {_bedroom_labels(recorded)} units.")
    if amenities := _amenity_names(sheet):
        details.append("**Listed amenities:** " + ", ".join(dict.fromkeys(amenities)) + ".")
    median = sales.get("median_12m")
    if type(median) is int and median > 0:
        latest = str(sales.get("latest") or "")[:10]
        date_note = f" (latest recorded sale {latest})" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", latest) else ""
        sale_details.append(f"**Median recorded sale over the last 12 months:** **AED {median:,}**{date_note}.")
    if not (details or sale_details or community or developer):
        return None
    sections = [title + "."]
    if details and sale_details:
        sections.append("**Project Overview**\n\n" + "\n".join(f"- {line}" for line in details))
        sections.append("**Sales Performance**\n\n" + "\n".join(f"- {line}" for line in sale_details))
    elif details or sale_details:
        sections.append("\n".join(f"- {line}" for line in details + sale_details))
    if type(median) is int and median > 0:
        sections.append("The median is the middle recorded sale price. Use it as a guide when comparing current asking prices.")
    return "\n\n".join(sections)


def verified_fact_answer(question: str, project: dict, sheet: dict) -> str | None:
    """Return only the requested fields and disclose fields that could not be verified."""
    name = project["name"]
    asked = question.casefold()
    text = question.strip(" .?!")
    if not any(pattern.fullmatch(text) for pattern in (
        _FIELD_OF, _DEVELOPER_ASK, _MULTI_FIELD_ASK, _BEDROOM_ASK, _HANDOVER_ASK, _AMENITY_ASK,
    )):
        return None
    if re.search(r"\b(?:compare|versus|vs|cheapest|highest|median|average|roi|yield)\b", asked):
        return None
    details = []
    requests_developer = bool(re.search(r"\b(?:developer|who (?:developed|built|is developing))\b", asked))
    requests_handover = bool(re.search(r"\b(?:hand\s*over|handed over|completion date)\b", asked))
    requests_start = bool(re.search(r"\bstarting price\b", asked))
    requests_amenities = bool(re.search(r"\bamenit(?:y|ies)\b", asked) or _AMENITY_ASK.fullmatch(question.strip(" .?!")))
    requests_charge = bool(re.search(r"\bservice charges?\b", asked))
    if requests_developer:
        developer = project.get("developer")
        details.append(f"Developer: **{developer}**." if developer else "I don’t have a confirmed developer name.")
    if re.search(r"\b(?:location|where is (?:it|the tower|the building|the project))\b", asked):
        place = project.get("master_project") or project.get("area")
        details.append(f"Location: **{place}**." if place else "I don’t have a confirmed project location.")
    if _BEDROOM_ASK.fullmatch(text):
        counts = _layout_bedrooms(sheet)
        if counts:
            details.append(f"Recorded layouts: **{_bedroom_labels(counts)}**. Current availability is unverified.")
        else:
            details.append("I couldn’t verify the bedroom layouts offered for this tower.")
            recorded = (sheet.get("sales") or {}).get("by_bedrooms_12m") or []
            sizes = ["studio" if row["bedrooms"] == 0 else f"{row['bedrooms']}-bedroom"
                     for row in recorded if row.get("bedrooms") is not None]
            if sizes:
                details.append("Sales in the last 12 months included " + ", ".join(sizes) + " units. That is sale history.")
    if requests_handover:
        details.append(_handover_fact(project, sheet) or "I don’t have a confirmed handover date.")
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
        amenities = _amenity_names(sheet)
        if amenities:
            inquiry = _AMENITY_ASK.fullmatch(question.strip(" .?!"))
            if inquiry:
                feature = re.sub(r"^(?:a|an|the)\s+", "", inquiry[2], flags=re.I)
                if _exact_amenity(feature, amenities):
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
    return bool(find_unverified_numbers(answer, facts, question))


def find_unverified_numbers(answer: str, facts: str, question: str = "") -> list[str]:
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
    unsupported = []
    for match in _NUMBERS.finditer(prose):
        number, _, unit = re.match(r"([\d,.]+)(\s*)(\w*)", match[0]).groups()
        try:
            raw_val = Decimal(number.replace(",", ""))
        except InvalidOperation:
            continue
        scale = {"million": 1_000_000, "m": 1_000_000, "thousand": 1_000, "k": 1_000}.get(unit.lower(), 1)
        val = raw_val * scale
        if not is_verified(val, match.end(), prose, verified, has_rents_and_sales):
            unsupported.append(match[0].strip())
    return list(dict.fromkeys(unsupported))
