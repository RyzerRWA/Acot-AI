"""Language selection and translation at the chat boundary."""

import logging
import re
from collections import Counter
from decimal import Decimal


_LOG = logging.getLogger(__name__)
_HINDI = re.compile(r"[\u0904-\u0939]")
_ROMAN_HINDI = re.compile(r"\b(?:dikhao|dikha(?:iye|o)|batao|bataiye|chahiye|kitna|kitni|kitne|kya hai|kripya|mujhe|namaste|dhanyavad)\b", re.I)
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
BEDROOM_NUMBERS = {
    word: n for words in (
        "zero one two three four five six seven eight nine ten eleven twelve",
        "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह",
        "shunya ek do teen chaar paanch chhe saat aath nau das gyarah barah",
    ) for n, word in enumerate(words.split())
}
BEDROOM_NUMBERS.update({"पांच": 5, "छः": 6, "char": 4, "panch": 5})
AMOUNT_SCALES = {
    "lakh": 100_000, "lakhs": 100_000, "लाख": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "करोड़": 10_000_000,
    "million": 1_000_000, "thousand": 1000, "हज़ार": 1000, "हजार": 1000,
    "k": 1000, "m": 1_000_000,
}
_SCALES = "|".join(sorted(AMOUNT_SCALES, key=len, reverse=True))
_AMOUNT = re.compile(rf"(\d+(?:\.\d+)?)(?:\s*({_SCALES})(?![\w\u0900-\u0963]))?", re.I)
_AREAS = {
    "दुबई मैरीटाइम सिटी": "Dubai Maritime City", "दुबई मेरिटाइम सिटी": "Dubai Maritime City",
    "दुबई मैरिटाइम सिटी": "Dubai Maritime City", "दुबई मरीना": "Dubai Marina",
    "जेवीसी": "JVC", "जे वी सी": "JVC", "बिज़नेस बे": "Business Bay", "बिजनेस बे": "Business Bay",
    "इंटरनेशनल सिटी": "International City", "इंटरनैशनल सिटी": "International City",
    "दुबई": "Dubai",
}
_HINDI_PHASE_NUMBERS = {"वन": "1", "एक": "1", "टू": "2", "दो": "2", "थ्री": "3", "तीन": "3"}
_HINDI_PHASE = re.compile(
    r"\b(?:फ़ेज़|फ़ेज|फेज़|फेज|phase)\s+(" + "|".join(_HINDI_PHASE_NUMBERS) + r"|\d+)(?=$|[\s,.!?।])",
    re.I,
)
_REQUESTS = (
    (r"(?:हाल की (?:बिक्री|बिक्रियाँ|बिक्री के सौदे|बिक्री के रिकॉर्ड)|(?:नवीनतम|ताज़ा|ताजा) बिक्री|recent sales|latest (?:sales|transactions))", "recent sales"),
    (r"(?:(?:प्रॉपर्टी|प्रॉपर्टीज़|प्रोजेक्ट|प्रोजेक्ट्स|परियोजनाएँ|परियोजनाएं)|projects|properties)", "projects"),
)
_GREETINGS = {"नमस्ते": "hello", "नमस्कार": "hello", "namaste": "hello", "धन्यवाद": "thanks", "dhanyavad": "thanks"}
HINDI_RETRY = "माफ़ कीजिए, अभी जवाब पूरा नहीं हो सका। कृपया फिर से पूछें।"
HINDI_CLARIFY = "कृपया बताइए कि आप किस इलाके या प्रोजेक्ट के बारे में क्या जानना चाहते हैं।"


def uses_hindi(text: str) -> bool:
    return bool(_HINDI.search(text or "") or _ROMAN_HINDI.search(text or ""))


def reply_language(question: str, preference: str | None) -> str:
    if preference in {"en", "hi"}:
        return preference
    # A customer's explicit output language can differ from the language of the question.
    request = re.search(
        r"(?:^|[.!?;,।]\s*|\b(?:and|please|could you|can you)\s+)(?:please\s+)?"
        r"(?:answer|respond|reply|explain|summarize|write)"
        r"(?:\s+(?:this|that|it|to me))?\s+in\s+(?:(?:plain|simple|clear)\s+)?"
        r"(english|hindi)(?=\s*(?:please\b|only\b|[.!?,;।]|$))",
        question or "", re.I,
    )
    if request:
        return "en" if request[1].casefold() == "english" else "hi"
    return "hi" if uses_hindi(question) else "en"


def simple_search_question(question: str) -> str | None:
    """Normalize bounded, frequent queries without paying for a translation."""
    text = " ".join(question.translate(_DIGITS).split()).strip(" .!?।")
    if text.casefold() in _GREETINGS:
        return _GREETINGS[text.casefold()]
    if text in {"और बिक्री दिखाओ", "अगली बिक्री दिखाओ"}:
        return "Show me more sales"
    for original, canonical in _AREAS.items():
        text = text.replace(original, canonical)
    text = _HINDI_PHASE.sub(lambda phase: f"Phase {_HINDI_PHASE_NUMBERS.get(phase[1], phase[1])}", text)
    if text in _AREAS.values() or re.fullmatch(r"International City[ ,]+Phase \d+", text, re.I):
        return text
    for pattern, intent in _REQUESTS:
        if intent == "recent sales" and re.fullmatch(rf"(?:वहाँ|वहां|wahan) (?:की )?{pattern} (?:दिखाओ|बताओ|dikhao)", text, re.I):
            return "Show me recent sales there"
        found = re.fullmatch(
            rf"(?:(?:मुझे|कृपया|mujhe|please) )?(?P<place>.+?) (?:में|में से|mein|me) (?:की )?"
            rf"{pattern}(?: (?:दिखाओ|दिखाएँ|दिखाएं|बताओ|बताइए|dikhao|dikhaao|batao))?",
            text, re.I,
        )
        if found and not uses_hindi(found["place"]):
            return f"Show me {intent} in {found['place']}"
        if re.fullmatch(rf"{pattern} (?:दिखाओ|दिखाएँ|दिखाएं|बताओ|बताइए|dikhao|dikhaao|batao)", text, re.I):
            return f"Show me {intent}"
    return None


def _numbers(value: str) -> Counter:
    value = value.translate(_DIGITS).replace(",", "")
    unit_words = r"bedrooms?|beds?|bhk|बेडरूम|बेड|शयनकक्ष"
    value = re.sub(rf"(?<!\S)({'|'.join(BEDROOM_NUMBERS)})(?=\s*-?\s*(?:{unit_words})(?:\s|\b|$))",
                   lambda match: str(BEDROOM_NUMBERS[match[1].casefold()]), value, flags=re.I)
    return Counter(Decimal(match[1]) * AMOUNT_SCALES.get((match[2] or "").casefold(), 1)
                   for match in _AMOUNT.finditer(value))


def _translation_fallback(answer, prepared):
    if prepared.get("structured_summary") is not None and answer.strip():
        return "इस जवाब का हिंदी अनुवाद सत्यापित नहीं हो सका। मूल जवाब नीचे है।\n\n" + answer
    return HINDI_RETRY


async def english_search_question(question: str, generate) -> str | None:
    if not uses_hindi(question):
        return question
    simple = simple_search_question(question)
    if simple is not None:
        return simple
    if generate is None:
        return None
    try:
        text = (await generate(
            "Translate the following Dubai property question into plain English for a search router. "
            "Return only the translated request. Preserve all names, amounts, dates, and filters. "
            "Keep Latin-script project and area names verbatim. Transliterate names written in Hindi. "
            "Preserve follow-up references and never infer an area or add a new request.\n\n" + question
        ) or "").strip()
    except Exception:
        _LOG.warning("Hindi search translation failed", exc_info=True)
        return None
    return validated_english_question(question, text)


def validated_english_question(question: str, text: str | None) -> str | None:
    if not text or uses_hindi(text):
        return None
    if _numbers(question) != _numbers(text):
        # A pasted numbered list can lose its item marker in translation.
        # Keep checking every amount, bedroom count and date in the request.
        body = re.sub(r"^\s*\d{1,2}[.)]\s+(?=[\u0900-\u097f])", "", question)
        if body == question or _numbers(body) != _numbers(text):
            return None
    from app.answers.intent_route import extract_place

    area = extract_place(question)
    if area and extract_place(text) != area:
        return None
    return text


def _hindi_sales(summary, answer: str, page=None) -> str | None:
    # Only render the standard sale list. Analytical answers still need their explanations.
    rows = summary.get("transactions") or []
    if not rows:
        return None
    if page:
        if answer != page["answer"]:
            return None  # Do not drop a later clarification or added evidence.
        header = page["place"]
        rows = sorted(rows, key=lambda row: str(row.get("date") or ""), reverse=True)
    elif answer.startswith(("Here are the recent transaction details for ",
                            "Here are more recent transaction details for ")):
        header = answer.splitlines()[0].removesuffix(":").split(" transaction details for ", 1)[1]
        limit = re.match(r"the last (\d+) (.+)", header, re.I)
        if limit:
            header = limit[2]
        if re.search(r"\b(?:sales in|bedroom)\b", header, re.I):
            return None  # The translated answer will retain these richer scope descriptions.
    else:
        return None
    if header == "these projects":
        label = "इन प्रोजेक्टों में दर्ज बिक्री"
    elif header.startswith("the projects in "):
        label = f"{header.removeprefix('the projects in ')} के दिखाए गए प्रोजेक्टों में दर्ज बिक्री"
    else:
        label = f"{header} में दर्ज बिक्री"
    lines = [f"**{label}**", ""]
    if page:
        which = "अगले" if page["more"] else "सबसे हाल के"
        lines.extend([f"{which} {len(rows)} सौदे, नई तारीख पहले।", ""])
    for row in rows:
        if row.get("price") is None or not row.get("date"):
            return None
        detail = [f"**{row['date']}**", f"AED {row['price']:,}"]
        if row.get("project"):
            detail.insert(0, str(row["project"]))
        beds = row.get("bedrooms")
        if beds is not None:
            detail.append("स्टूडियो" if beds == 0 else f"{beds} बेडरूम")
        if row.get("size_sqft"):
            detail.append(f"{row['size_sqft']:,} वर्ग फ़ुट")
        if page and (psf := row.get("price_per_sqft")) is not None:
            amount = psf if isinstance(psf, str) else f"{psf:,}"
            detail.append(f"AED {amount} प्रति वर्ग फ़ुट")
        lines.append("- " + " · ".join(detail))
    if page:
        if len({r["bedrooms"] for r in rows if r.get("bedrooms") is not None}) > 1:
            lines.extend(["", "एक जैसे बेडरूम वाले घरों की तुलना करें। अलग आकार के घरों के लिए प्रति वर्ग फ़ुट कीमत देखें।"])
        lines.extend(["", "ये दर्ज बिक्री के कुछ उदाहरण हैं। इस अवधि में हुई सभी बिक्री की संख्या इससे पता नहीं चलती। "
                      "आज की माँगी गई कीमत अलग से जाँचें।"])
        if page["months"]:
            lines.extend(["", f"अवधि पिछले {page['months']} महीने। इससे पुराने सौदे शामिल नहीं हैं।"])
    elif period := re.search(r"Period: last (\d+) months", answer, re.I):
        lines += ["", f"अवधि पिछले {period[1]} महीने।"]
    return "\n".join(lines)


def _hindi_projects(summary, answer: str) -> str | None:
    projects = summary.get("projects") or []
    place = summary.get("catalog_place")
    if not place or len(projects) < 2 or not answer.startswith("I found "):
        return None
    if any(summary.get(key) for key in ("budget_miss", "constraint_note", "split_launches")):
        return None
    if len(summary.get("applied_filters") or []) > 1:
        return None
    from app.answers.structured_answer import _handover_is_upcoming, _format_handover_month

    total = summary.get("project_total") or len(projects)
    lines = [f"**{place} में {total:,} प्रोजेक्ट मिले।** इनमें से {len(projects)} नीचे हैं।", ""]
    for project in projects:
        name = project.get("name")
        if not name:
            return None
        detail = [f"**{name}**"]
        developer = project.get("developer_name") or project.get("developer")
        if developer:
            detail.append(f"डेवलपर {developer}")
        price = project.get("price")
        kind = project.get("price_kind")
        if price is not None:
            if kind == "recent_sale":
                detail.append(f"पिछले 12 महीनों की मध्य बिक्री कीमत AED {int(price):,}")
            elif kind in {"starting_price", "starting"}:
                detail.append(f"शुरुआती कीमत AED {int(price):,}")
            else:
                return None
        sold = project.get("last_sold_on") or project.get("last_sale")
        if sold:
            detail.append(f"आखिरी दर्ज बिक्री {str(sold)[:10]}")
        low, high = project.get("bedroom_min"), project.get("bedroom_max")
        if low is not None and high is not None:
            if low == high:
                detail.append("स्टूडियो" if low == 0 else f"{low} बेडरूम")
            else:
                detail.append(f"{'स्टूडियो' if low == 0 else low} से {high} बेडरूम")
        handover = project.get("handover_time")
        if _handover_is_upcoming(handover):
            detail.append(f"हैंडओवर {_format_handover_month(handover)}")
        lines.append("- " + " · ".join(detail))
    return "\n".join(lines)


async def hindi_answer(answer: str, prepared: dict, generate) -> str:
    kind = prepared.get("small_talk")
    if kind == "greeting":
        return "नमस्ते! मैं दुबई की प्रॉपर्टी से जुड़े सवालों में आपकी मदद कर सकता हूँ। आप क्या जानना चाहते हैं?"
    if kind == "bye":
        return "फिर बात करेंगे। आपका दिन अच्छा हो!"
    if kind == "thanks":
        return "आपका स्वागत है। आपका दिन अच्छा हो!"
    if answer in {HINDI_RETRY, HINDI_CLARIFY}:
        return answer
    summary = prepared.get("structured_summary") or {}
    templated = _hindi_sales(summary, answer, prepared.get("_plain_sales_page")) or _hindi_projects(summary, answer)
    if templated:
        return templated
    if generate is None:
        return HINDI_RETRY
    try:
        localized = (await generate(
            "Translate the entire answer below into natural, conversational Hindi written in Devanagari. "
            "Keep the same level of detail and Markdown. Preserve every numeric value, date, AED amount, "
            "URL, project name, developer name, and area name verbatim. Preserve any uncertainty or limits. "
            "Keep a one-sentence answer to one sentence and preserve the conclusion, including any changed winner or tie. "
            "Return only the translated answer.\n\n" + answer
        ) or "").strip()
    except Exception:
        _LOG.warning("Hindi reply translation failed", exc_info=True)
        return _translation_fallback(answer, prepared)
    if not _HINDI.search(localized) or _numbers(localized) != _numbers(answer):
        return _translation_fallback(answer, prepared)
    if re.findall(r"https?://[^\s<>()]+", localized) != re.findall(r"https?://[^\s<>()]+", answer):
        return _translation_fallback(answer, prepared)
    return localized
