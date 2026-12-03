"""Keep explicit buyer requirements across turns in the same conversation."""

import re

from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed


_START = re.compile(r"\b(?:keep|start|create)\s+(?:a|my|our)\s+(?:running\s+)?(?:buyer\s+|family\s+)?brief\b", re.I)
_BRIEF_ASK = re.compile(
    r"\b(?:brief|(?:latest|current|final)\s+requirements|revised cap|what changed|what else stays|"
    r"areas are left|shortlist criteria|(?:keep|keeping)\s+the other area)\b", re.I,
)
_BUDGET_ASK = re.compile(r"\bwhat budget have i (?:explicitly )?(?:given|stated)\b", re.I)
_CAP_CHANGE = re.compile(r"\b(increase|raise|reduce|lower)\s+(?:the|my|our)\s+(?:budget|cap)\s+by\b", re.I)
_AREA_SWITCH = re.compile(r"\b(?:switch|change|replace)\s+from\b.+\bto\b", re.I)
_SCHOOL_WALK = re.compile(
    r"\bschool\s+(?:reachable|accessible)\s+(?:on foot|by walking)\b|"
    r"\bschool\s+(?:i|we|they)\s+(?:can|could)\s+walk to\b|\bwalk\w*\s+to\s+(?:the\s+)?school\b",
    re.I,
)
_METRO_WALK = re.compile(r"\bwalk\w*\s+to\s+(?:the\s+)?metro\b|\bmetro\s+within\s+walking distance\b", re.I)
_SCHOOL_BUS_OK = re.compile(r"\bschool bus\s+is\s+(?:fine|okay|ok|acceptable)\b", re.I)
_READY = re.compile(r"\b(?:exclude|no|avoid)\s+off[- ]plan\b|\bready[- ]only\b", re.I)
_CHANGE_BRIEF = re.compile(r"\b(?:change|update|switch) (?:the|my|our) brief to\b", re.I)
_TYPE_EDIT = re.compile(r"\b(?:make it|switch to|change to)\b[^.?!]{0,85}\b(?:instead|keep|same)\b", re.I)
_HOME_TYPE = re.compile(r"\b(apartment|flat|townhouse|villa)s?\b", re.I)
_SHAREABLE_DRAFT = re.compile(
    r"\b(?:draft|prepare|write|compose|put together)\b.{0,100}\b"
    r"(?:buyer|property|purchase|search|shortlist)\s+(?:brief|summary|criteria|note)\b", re.I | re.S,
)
_SHARING = re.compile(r"\b(?:consent|permission|shar\w+|anon\w+|personal (?:details|information))\b", re.I)
_REPLACE_AREA = re.compile(r"\b(?:replace|swap|substitute)\s+(?:from\s+)?([^.!?,;]{2,70}?)\s+(?:with|for|to)\s+([^.!?,;]{2,70})", re.I)


def _named_areas(question):
    from app.answers.area_comparison import areas_in

    return [name.title() if name.isupper() and len(name) > 4 else name for name in areas_in(question)]


def _empty_brief():
    return {"beds": None, "budget": None, "areas": [], "ready": False, "school_walk": False,
            "bus_allowed": False, "metro_walk": False, "history": []}


def _brief_areas(values, question, saved):
    if not values:
        return []
    from app.retrieval.propai_catalog import exact_catalog_area, known_dubai_label

    mentioned = _named_areas(question)
    known = {}
    for name in [*mentioned, *saved]:
        known[name.casefold()] = name
        if canonical := known_dubai_label(name):
            known[canonical.casefold()] = name
    resolved = []
    for value in values:
        if not isinstance(value, str):
            return None
        canonical = known_dubai_label(value)
        name = known.get(value.casefold()) or (known.get(canonical.casefold()) if canonical else None)
        if name is None and value.casefold() in question.casefold():
            match = exact_catalog_area(value)
            name = match[0] if match else canonical
        if name is None:
            return None
        if name not in resolved:
            resolved.append(name)
    return resolved


def is_shareable_brief_request(question):
    return bool(_SHAREABLE_DRAFT.search(question) and _SHARING.search(question))


def is_brief_area_edit(question, memory):
    saved = getattr(memory, "buyer_brief", None) or {}
    match = _REPLACE_AREA.search(question)
    return bool(match and any(area.casefold() == match[1].strip().casefold() for area in saved.get("areas", [])))


def draft_buyer_brief(question):
    """Draft from the current request without saving, disclosing or sharing buyer details."""
    areas = _named_areas(question)
    if not areas and (place := extract_place(question)) and place.casefold() != "dubai":
        areas = [place]
    budget, beds = parse_budget_aed(question), parse_bedrooms(question)
    home_type = _HOME_TYPE.search(question)
    financing = "Financing and timing: to confirm."
    if re.search(r"\b(?:cash[- ]only|pay in cash|all[- ]cash|without (?:a )?(?:loan|mortgage))\b", question, re.I):
        financing = "Financing: cash purchase."
    elif re.search(r"\b(?:mortgage|home loan|financing)\b", question, re.I):
        financing = "Financing: mortgage approval and lender valuation are required before committing."
    lines = [
        "**Buyer brief for review**",
        "- Area: " + (" or ".join(areas) if areas else "to confirm"),
        "- Property: " + (home_type[1].lower() if home_type else "type to confirm")
        + (f", {beds[0]} bedrooms" if len(beds) == 1 and beds[0] else ", studio" if beds == [0] else ""),
        f"- Maximum budget: AED {budget:,}" if budget else "- Maximum budget: to confirm",
        f"- {financing}",
        "",
        "**Before sharing**, get the buyer’s explicit consent to the specific recipient, purpose and version of this brief. "
        "Keep names, contact details, identification and lender documents private unless separately authorized.",
    ]
    return "\n".join(lines)


def apply_brief_resolution(question, memory, decision):
    """Apply a validated brief operation. A failed edit leaves the saved brief intact."""
    route = decision["route"]
    if route == "brief_draft":
        return draft_buyer_brief(question)
    saved = getattr(memory, "buyer_brief", None)
    if route == "brief_read":
        if decision.get("budget_only"):
            budget = (saved or {}).get("budget")
            if budget is None and not saved and getattr(memory, "turns", None):
                return None  # Let ordinary conversation recall inspect the conversation itself.
            if budget is None:
                return "You haven't stated a budget in this conversation."
            return f"Your stated maximum price is **AED {budget:,}**."
        if not saved:
            return "You haven't saved a buyer brief in this conversation."
        return _format_brief(saved, definition=decision.get("definition"), history=decision.get("history"),
                             verify=decision.get("verify"))
    if not saved and route != "brief_new":
        return "What criteria should I save in your buyer brief?"

    if route == "brief_check":
        conflicts = []
        unverified = []
        if decision.get("beds") is not None and saved.get("beds") not in {None, decision["beds"]}:
            conflicts.append(f"the {saved['beds']}-bedroom requirement")
        if saved.get("ready") and decision.get("ready") is False:
            conflicts.append("the ready-only requirement")
        if saved.get("home_type") and decision.get("home_type") not in {None, saved["home_type"]}:
            conflicts.append(f"the {saved['home_type']} requirement")
        if saved.get("budget") is not None:
            if decision.get("budget_aed") is None:
                unverified.append(f"price against your AED {saved['budget']:,} cap")
            elif decision["budget_aed"] > saved["budget"]:
                conflicts.append(f"the AED {saved['budget']:,} price cap")
        if saved.get("areas"):
            place = _brief_areas([decision["place"]], question, saved["areas"]) if decision.get("place") else None
            if not place:
                unverified.append("the exact area")
            elif place[0] not in saved["areas"]:
                conflicts.append("the requested areas")
        for present, label in ((saved.get("home_type") and not decision.get("home_type"), "property type"),
                               (saved.get("metro_walk"), "walking access to the metro"),
                               (saved.get("school_walk") or saved.get("bus_allowed"), "school walking or bus access")):
            if present:
                unverified.append(label)
        if conflicts:
            reply = "The option conflicts with " + " and ".join(conflicts) + "."
        else:
            reply = "The stated features don't conflict with your brief."
        return reply + (" Still to verify: " + ", ".join(unverified) + "." if unverified else "")

    current = {**_empty_brief(), **(saved if route == "brief_edit" else {})}
    before = current.copy()
    add = _brief_areas(decision.get("areas_add"), question, before["areas"])
    remove = _brief_areas(decision.get("areas_remove"), question, before["areas"])
    if add is None or remove is None or any(area not in before["areas"] for area in remove):
        return "Which area should I add or replace in your brief?"
    if decision.get("replace_areas"):
        current["areas"] = add
    elif len(add) == len(remove) == 1:
        current["areas"] = list(dict.fromkeys(add[0] if area == remove[0] else area for area in before["areas"]))
    elif add or remove:
        current["areas"] = list(dict.fromkeys([area for area in before["areas"] if area not in remove] + add))

    op = decision.get("budget_op")
    if op == "clear":
        current["budget"] = None
    elif op in {"set", "adjust", "increase", "decrease"}:
        stated_amount = parse_budget_aed(question)
        amount = decision.get("budget_aed")
        if op in {"set", "increase", "decrease"} and stated_amount is not None:
            amount = stated_amount
        if type(amount) is not int or (op != "set" and before["budget"] is None):
            return "What maximum price in AED should I set in your brief?"
        if stated_amount is not None and abs(amount) != stated_amount:
            return "Please confirm the amount in AED and whether it is the new cap or a change to the existing cap."
        if op == "increase":
            amount = abs(amount)
        elif op == "decrease":
            amount = -abs(amount)
        budget = amount if op == "set" else before["budget"] + amount
        if budget <= 0:
            return "What positive maximum price should I set in your brief?"
        current["budget"] = budget
    beds = decision.get("beds")
    if type(beds) is int and 0 <= beds <= 20:
        current["beds"] = beds
    for field in ("ready", "metro_walk"):
        if type(decision.get(field)) is bool:
            current[field] = decision[field]
    if school := decision.get("school"):
        current.update(school_walk=school == "walk", bus_allowed=school == "bus")
    if home_type := decision.get("home_type"):
        current["home_type"] = None if home_type == "any" else home_type
    if purpose := decision.get("purpose"):
        current["purpose"] = purpose

    changes = []
    if route == "brief_edit":
        if before["budget"] != current["budget"] and before["budget"] and current["budget"]:
            changes.append(f"Budget changed from AED {before['budget']:,} to AED {current['budget']:,}.")
        if before["areas"] != current["areas"] and before["areas"]:
            changes.append(f"Areas changed from {' or '.join(before['areas'])} to {' or '.join(current['areas']) or 'any area'}.")
        for field, label, value in (
            ("beds", "Bedroom count", str), ("home_type", "Property type", lambda v: v or "any"),
            ("purpose", "Purpose", _purpose_label),
            ("ready", "Readiness", lambda v: "ready homes only" if v else "off-plan is allowed"),
            ("school_walk", "Walking to school", lambda v: "required" if v else "optional"),
            ("bus_allowed", "School bus", lambda v: "acceptable" if v else "no longer specified"),
            ("metro_walk", "Walking to the metro", lambda v: "required" if v else "optional"),
        ):
            if before.get(field) != current.get(field):
                changes.append(f"{label} is now {value(current[field])}.")
        if before["budget"] and current["budget"] is None:
            changes.append("Removed the maximum price.")
        if not changes and before == current:
            return "Which requirement should I change in your buyer brief?"
    memory.buyer_brief = {**current, "history": [*current["history"], *changes][-20:]}
    return _format_brief(memory.buyer_brief, changes=changes, history=decision.get("history"),
                         verify=decision.get("verify"), definition=decision.get("definition"))


def answer_buyer_brief(question, memory):
    if memory is None:
        return None
    if is_shareable_brief_request(question):
        return draft_buyer_brief(question)
    current = getattr(memory, "buyer_brief", None)
    replace = bool(_CHANGE_BRIEF.search(question))
    home_type = _HOME_TYPE.search(question)
    type_edit = bool(current and home_type and _TYPE_EDIT.search(question))
    if not (_START.search(question) or _BRIEF_ASK.search(question) or _BUDGET_ASK.search(question)
            or _CAP_CHANGE.search(question) or replace or type_edit):
        return None
    if _BUDGET_ASK.search(question) and not current:
        previous = getattr(memory, "turns", None) or []
        if not previous:
            return "You haven't stated a budget in this conversation."
        return None
    changes = []
    amount = parse_budget_aed(question)
    if _START.search(question) or (replace and current is None):
        bedrooms = parse_bedrooms(question)
        current = {**_empty_brief(), "beds": bedrooms[0] if len(bedrooms) == 1 else None,
                   "budget": amount, "areas": _named_areas(question)}
        memory.buyer_brief = current
    if not current:
        return None
    if (re.match(r"\s*(?:show|find|list|recommend)\b", question, re.I)
            and not re.search(r"\b(?:update|recap|restate|summari[sz]e)\b", question, re.I)):
        return None
    if replace or type_edit:
        if home_type:
            current["home_type"] = "apartment" if home_type[1].casefold() == "flat" else home_type[1].casefold()
        if (bedrooms := parse_bedrooms(question)) and len(bedrooms) == 1:
            current["beds"] = bedrooms[0]
        if amount is not None:
            current["budget"] = amount
        if areas := _named_areas(question):
            current["areas"] = areas
        if re.search(r"\b(?:ready|existing|completed)\b", question, re.I):
            current["ready"] = True
        if re.search(r"\boff[- ]plan\b", question, re.I) and not _READY.search(question):
            current["ready"] = False

    cap_change = _CAP_CHANGE.search(question)
    if cap_change and amount is not None and current["budget"] is not None:
        before = current["budget"]
        after = before + amount if cap_change[1].lower() in {"increase", "raise"} else before - amount
        if after > 0:
            current["budget"] = after
            changes.append(f"Budget changed from AED {before:,} to AED {after:,}.")
    if _AREA_SWITCH.search(question):
        places = _named_areas(question)
        if len(places) == 2 and places[0] in current["areas"]:
            old, new = places
            current["areas"] = list(dict.fromkeys(new if area == old else area for area in current["areas"]))
            changes.append(f"{new} replaces {old}.")
    if _READY.search(question):
        current["ready"] = True
        changes.append("Ready homes only.")
    if _SCHOOL_WALK.search(question):
        current["school_walk"] = True
        current["bus_allowed"] = False
        changes.append("Walking access to school was added.")
    if _SCHOOL_BUS_OK.search(question):
        current["school_walk"] = False
        current["bus_allowed"] = True
        changes.append("Walking to school is no longer required. A school bus is acceptable.")
    if _METRO_WALK.search(question) and re.search(r"\b(?:must|mandatory|required)\b", question, re.I):
        current["metro_walk"] = True
        changes.append("Walking access to the metro is mandatory.")
    current["history"].extend(changes)

    if re.search(r"\b(?:violate|conflict|satisfy)\b", question, re.I):
        candidate_beds = parse_bedrooms(question)
        conflicts = []
        if candidate_beds and current["beds"] is not None and current["beds"] not in candidate_beds:
            conflicts.append(f"the {current['beds']}-bedroom requirement")
        if current["ready"] and re.search(r"\boff[- ]plan\b", question, re.I):
            conflicts.append("the ready-only requirement")
        if conflicts:
            return ("The option conflicts with " + " and ".join(conflicts)
                    + ". Check its exact price, location and walking route before judging the other requirements.")

    assumptions = bool(re.search(r"\b(?:recalled facts|from assumptions)\b", question, re.I))
    return _format_brief(
        current, changes=changes, verify=assumptions,
        history=bool(re.search(r"\b(?:superseded|details (?:were|have been) replaced|what was replaced|replaced details)\b", question, re.I)),
        definition="gross_yield" if re.search(r"\b(?:what is|define) gross (?:rental )?yield\b|\bhow gross (?:rental )?yield is calculated\b", question, re.I) else None,
    )


def _format_brief(current, *, changes=(), verify=False, history=False, definition=None):
    lines = list(changes)
    if definition == "gross_yield":
        lines.insert(0, "Gross rental yield is annual rent divided by purchase price, expressed as a percentage.")
    elif definition == "net_yield":
        lines.insert(0, "Net rental yield is annual rental income after operating expenses divided by the amount invested, expressed as a percentage.")
    lines.append("**What you told me**" if verify else "**Your current brief**")
    if current["budget"] is not None:
        lines.append(f"- Maximum price: **AED {current['budget']:,}**")
    if current["beds"] is not None:
        lines.append("- Home size: studio" if current["beds"] == 0 else f"- Home size: **{current['beds']} bedrooms**")
    if current["areas"]:
        lines.append(f"- Areas: **{' or '.join(current['areas'])}**")
    if current.get("home_type"):
        lines.append(f"- Property type: **{current['home_type']}**")
    if current.get("purpose"):
        lines.append(f"- Purpose: **{_purpose_label(current['purpose'])}**")
    if current["ready"]:
        lines.append("- Completion: ready homes only")
    if current["school_walk"] or current["bus_allowed"]:
        lines.append("- School: walking access required" if current["school_walk"] else "- School: a bus is acceptable")
    if current["metro_walk"]:
        lines.append("- Metro: walking access is mandatory")
    if history and current["history"]:
        lines += ["", "**Changes you made, oldest first:**",
                  *("- " + item.replace(" is now ", " became ") for item in current["history"]),
                  "The requirements above are the current ones. Later changes supersede earlier values."]
    if verify:
        checks = ["unit availability", "the exact asking price"]
        if current["ready"]:
            checks.append("completion status")
        if current["school_walk"] or current["bus_allowed"]:
            checks.append("the school route" if current["school_walk"] else "school bus coverage")
        if current["metro_walk"]:
            checks.append("metro walking time")
        lines += ["", "**Still to verify:** " + ", ".join(checks) + "."]
    return "\n".join(lines)


def _purpose_label(purpose):
    return purpose.replace("_", " ")
