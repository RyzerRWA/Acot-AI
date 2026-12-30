"""Web answers (OpenAI web search) for what our records do not hold: area profiles, local life, rules and fees.

Our database holds prices and rents, not what a community feels like. One web search (~12s, ~13k tokens plus
the per-search fee) is cached on disk for 7 days per area, so every later ask about that area is instant and
gives the same text. Prices are kept out of the web text: figures come from our DLD records only, so the two
never disagree. Any failure returns None and the caller answers from the database alone.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from openai import OpenAI

from app.core.config import OPENAI_API_KEY, OPENAI_BASE_URL, chat_model

_CACHE_FILE = Path(__file__).resolve().parents[2] / "data" / "web_profile_cache.json"
_TTL_SECONDS = 7 * 86400
_INLINE_CITE = re.compile(r"\s*\(\[[^\]]*\]\((https?://[^)\s]+)\)\)")

_PROMPT = (
    "Search the web and write a short profile of {place}, Dubai, for someone deciding whether to live or invest "
    "there. Cover: what it is like to live in, who it suits, transport and metro access, schools and amenities "
    "nearby, and the main downsides. 4-6 short bullet points starting with a bold label, under 130 words. "
    "Do not quote any prices, rents, yields, sales numbers or growth figures. Support the local facts with relevant "
    "web citations. If you cannot verify the community, reply only: UNKNOWN"
)


def _load() -> dict:
    """Load cache; recover if two writers concatenated JSON objects."""
    try:
        raw = _CACHE_FILE.read_text(encoding="utf-8")
    except OSError:
        return {}
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except ValueError:
        pass
    # Concurrent saves can leave objectAobjectB — keep the newest entry per key.
    dec = json.JSONDecoder()
    idx = 0
    merged: dict = {}
    try:
        while idx < len(raw):
            while idx < len(raw) and raw[idx].isspace():
                idx += 1
            if idx >= len(raw):
                break
            obj, end = dec.raw_decode(raw, idx)
            idx = end
            if not isinstance(obj, dict):
                continue
            for key, value in obj.items():
                if not (isinstance(value, list) and len(value) >= 2):
                    continue
                prev = merged.get(key)
                try:
                    ts = float(value[0] or 0)
                except (TypeError, ValueError):
                    ts = 0.0
                if prev is None or ts >= float(prev[0] or 0):
                    merged[key] = value
    except ValueError:
        return {}
    return merged


_CACHE: dict[str, list] = _load()


def _save() -> None:
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _CACHE_FILE.with_suffix(".tmp")
        # Exclusive create avoids two processes appending via the same temp name.
        payload = json.dumps(dict(_CACHE), ensure_ascii=False)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        fd = os.open(tmp, flags, 0o644)
        try:
            os.write(fd, payload.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, _CACHE_FILE)
    except (OSError, RuntimeError) as exc:
        print(f"Web profile cache not saved: {exc}")


def _clean_url(url: str) -> str:
    parts = urlsplit(url)
    query = "&".join(p for p in parts.query.split("&") if p and not p.startswith("utm_"))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def _source_title(title: str | None, url: str) -> str:
    """A PDF's "title" is the first lines of its text ("DUBAI SUBSCRIBE 41°C ..."): show the site instead."""
    title = str(title or "").strip()
    if not title or "\n" in title or urlsplit(url).path.lower().endswith(".pdf"):
        return urlsplit(url).netloc.removeprefix("www.")
    return title[:90]


def _parse(response) -> dict | None:
    text = (response.output_text or "").strip()
    if not text or text.upper().startswith("UNKNOWN"):
        return None
    sources: dict[str, str] = {}
    for item in response.output:
        for part in getattr(item, "content", None) or []:
            for note in getattr(part, "annotations", None) or []:
                if getattr(note, "type", "") == "url_citation":
                    sources.setdefault(_clean_url(note.url), _source_title(note.title, note.url))
    # Inline "([site](url))" links clutter each bullet; the sources are listed once under the answer.
    text = _INLINE_CITE.sub("", text).strip()
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)\s]+\)", r"\1", text)  # any other link: keep its words only
    return {"text": text, "sources": [[title, url] for url, title in sources.items()][:4]}


_ANSWER_PROMPT = (
    "You are ACOT, a Dubai real estate assistant. Search the web and answer this question{near}: {question}\n"
    "Answer first in one direct sentence, then up to 5 short bullets with real names and specifics. Under 140 "
    "words. For rules, fees, visas and laws prefer official sources (Dubai Land Department, u.ae, ICP, RTA, "
    "KHDA) and note that rules can change. Name journey planners and verification services only if an official "
    "source confirms the service name and that it covers the requested task. Do not supply property prices, rents, yields, sales figures, project "
    "specifications or unit availability. Support your answer with relevant web citations. "
    "If the remaining question is outside Dubai or you cannot verify it, reply only: UNKNOWN"
)


def _search(key: str, prompt: str, ttl: float) -> dict | None:
    """Use a recent cited answer, or refresh it with an official Responses web search."""
    if not OPENAI_API_KEY or urlsplit(OPENAI_BASE_URL).hostname != "api.openai.com":
        return None  # web search is an OpenAI Responses tool; other gateways do not offer it
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1] if hit[1] and hit[1].get("sources") else None
    try:
        client = OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY, timeout=45, max_retries=1)
        response = client.responses.create(
            model=chat_model(),
            tools=[{"type": "web_search"}],
            reasoning={"effort": "low"},
            max_output_tokens=900,
            input=prompt,
        )
        result = _parse(response)
        if result and not result["sources"]:
            result = None
    except Exception as exc:
        print(f"Web search failed for {key}: {exc}")
        return None
    _CACHE[key] = [time.time(), result]
    _save()
    return result


def area_profile(place: str, key: str | None = None) -> dict | None:
    """{"text": markdown bullets, "sources": [[title, url], ...]} for one Dubai area, or None."""
    key = str(key or place or "").strip().upper()
    return _search(key, _PROMPT.format(place=place), _TTL_SECONDS) if key else None


def web_answer(question: str, place: str | None = None) -> dict | None:
    """A question our records cannot answer ("best restaurant near JVC", golden visa rules), from the web.
    Cached a day per wording, so asking again gives the same answer."""
    text = re.sub(r"[^a-z0-9 ]+", "", str(question or "").lower()).strip()
    if not text:
        return None
    near = f" (the user is asking about {place}, Dubai)" if place and str(place).lower() != "dubai" else ""
    key = f"Q2:{' '.join(text.split())}|{str(place or '').upper()}"
    return _search(key, _ANSWER_PROMPT.format(question=question, near=near), 86400)


_PUBLIC_PROMPT = (
    "You are ACOT, a Dubai real estate assistant. Our own platform data (DLD registers and our project catalogue) "
    "could not answer this question, so search the web and answer it from public sources: {question}\n"
    "Answer first in one direct sentence, then up to 5 short bullets with real names and specifics. Under 160 words. "
    "Keep the requested property type, project, unit type and price limit. Omit ambiguous substitutes. "
    "Keep each figure with its actual source, including in the opening sentence. Never extend an official "
    "range with an advertised figure. For layouts, distinguish interior space from total area including "
    "outdoor space. An advert is a lead to check, not confirmation that a unit is still available. "
    "Give each figure's date when known and say only whether it comes from the developer, a government body or an "
    "advertised listing. Never name websites, portals, domains or URLs and never list sources in the text. The reader "
    "cannot click anything in your text: never write link text such as 'here', 'Download' or 'Open the PDF'; if a "
    "brochure PDF exists, say it is attached below and cite the PDF itself. Advertised or asking prices are not registered sale prices: say so. Prefer official sources "
    "(Dubai Land Department, RTA, u.ae, developer websites). Reply in the language of the question. Support your "
    "answer with relevant web citations. If the question is not about Dubai or you cannot verify it, reply only: UNKNOWN"
)


_KNOWN_PROMPT = (
    "\nOur records already answered part of it: {known}\nAnswer only what that leaves open. Do not repeat, "
    "restate or contradict those facts."
)


def public_answer(question: str, known: str | None = None) -> dict | None:
    """Last resort when our records cannot answer: a cited public web answer, cached a day per wording.
    `known` is what our records already established; the search then covers only the rest."""
    text = re.sub(r"[^a-z0-9 ]+", "", str(question or "").lower()).strip()
    if not text:
        return None
    from app.answers.regulations import facts_block, relevant_facts

    prompt = facts_block(relevant_facts(question)) + _PUBLIC_PROMPT.format(question=question)
    key = f"P5:{' '.join(text.split())}"
    if known and known.strip():
        prompt += _KNOWN_PROMPT.format(known=known.strip())
        key += f"|{hashlib.sha256(known.strip().encode()).hexdigest()[:16]}"
    return _search(key, prompt, 86400)
