"""LLM answer writer for accepted answers.

The data executors and the response judge decide WHAT is true. This module only decides HOW it is said:
after the judge has accepted an answer, the LLM writes the final reply in a structured, detailed style
(direct answer, key details as bullets or a table, what the figures mean, caveats, one next step), using
the accepted answer plus EXTRA FACTS from the same records: the project rows already retrieved, the
judge's evidence receipts and, for a single-place market answer, a labelled snapshot (place_snapshot).
The judge does not see the rewrite, so a code check stands in for it:
- figures both ways: every figure of the accepted answer kept, and no figure that is not in the accepted
  answer, the extra facts or the question (1.5M, 900k and 1,500,000 are the same figure; 23 Dec 2026 and
  2026-12-23 are the same date);
- listed items: every listed project/area name kept, in the same order, each with only its own figures;
- the "Acot Recommend:" label and the agent (never broker) wording.
Any failure, timeout or empty reply keeps the accepted answer unchanged. The check cannot catch every
change of meaning in plain words (a reworded caveat, for example), so the paired evaluation reads samples.

Switch: ACOT_LLM_WRITER=1 (read on every call; off by default).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time

log = logging.getLogger("acot.answer_writer")

# Answers that are already written by an LLM, or that must stay word for word.
_SKIP_KINDS = frozenset({
    "public_web_search", "knowledge", "recall", "validation_limitation", "semantic_clarification",
    "project_information_clarification",
})
_ACCEPTED = frozenset({"PASS", "VALID_LIMITATION", "KEPT_WITH_CAVEAT"})
_LABEL = "Acot Recommend:"
# Words that change what a figure means. Each one the accepted answer uses must survive the rewrite.
_QUALIFIERS = ("before costs", "gross", "net", "median", "average", "estimate", "forecast", "guarantee",
               "historical", "asking price", "off-plan", "ready")
_MIN_CHARS, _MAX_CHARS = 20, 6000
_FACTS_CHARS = 6000

# A list marker at the start of a line ("1. ", "2) ") is layout, not a fact.
_LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
# 1,250,000 / AED490,000 / 5.6 / 2026 / 0.75 / 1.5M / 900k / 2 million / 1.2bn
_NUMBER = re.compile(r"(?<![\d.,])(\d[\d,]*(?:\.\d+)?)(?:\s?(k|thousand|m|mn|million|bn|billion))?(?![\w])", re.I)
_SCALE = {"k": 3, "thousand": 3, "m": 6, "mn": 6, "million": 6, "bn": 9, "billion": 9}
# A listed item's name: a bold phrase opening a line or list item ("1. **Marina Gate** · ...").
# A bold phrase alone on its line is a section heading ("**Off-plan**"), not an item.
_ITEM_NAME = re.compile(r"(?m)^\s*(?:\d{1,2}[.)]\s*|[-*•]\s*)?\*\*([^*\n]{2,80}?)\*\*(?=[^\S\n]*\S)")
# A project or place name: starts with a letter; a number only as its last word ("Maple 2", "Bliss 2").
_NAME_SHAPE = re.compile(r"[A-Za-z][^\d%:]*?(?:\s\d{1,2})?")
_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
# A month name is a date only beside a day or a year ("23 Dec", "Dec 2026"): "May" alone is a project name.
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH}(?=[\s,]|$)", re.I)
_MONTH_YEAR = re.compile(rf"\b{_MONTH},?\s+(?=\d{{4}}\b)", re.I)


def enabled() -> bool:
    return os.getenv("ACOT_LLM_WRITER", "0").strip().lower() in {"1", "true", "yes", "on"}


def _figures(text: str) -> list[str]:
    from decimal import Decimal, InvalidOperation

    found = []
    text = _DAY_MONTH.sub(lambda m: f"{m.group(1)} {_MONTHS[m.group(2)[:3].lower()]} ", text or "")
    text = _MONTH_YEAR.sub(lambda m: f"{_MONTHS[m.group(1)[:3].lower()]} ", text)
    for raw, unit in _NUMBER.findall(_LIST_MARKER.sub(" ", text)):
        value = raw.replace(",", "").rstrip(".")
        try:
            number = Decimal(value).scaleb(_SCALE.get(unit.casefold(), 0)) if value else None
        except InvalidOperation:
            number = None
        if number is not None:
            found.append(format(number.normalize(), "f"))
    return found


def numbers(text: str) -> set[str]:
    """Every figure in the text as a plain number (1.5M -> 1500000; 5.60 -> 5.6; 0.75 stays 0.75)."""
    return set(_figures(text))


def _whole(name: str) -> str:
    # "Anya" is not "Anya 2": a name ends where a number or roman numeral would extend it.
    return rf"(?<![\w]){re.escape(name)}(?![\w])(?![^\S\n]+(?:\d+|[IVX]+)\b)"


def _item_starts(text: str, name: str) -> list[int]:
    """Where the name opens a line, list item or table row ("1. **May**", "- May", "| May |")."""
    pattern = re.compile(rf"(?mi)^[^\S\n]*(?:\d{{1,2}}[.)][^\S\n]*|[-*•][^\S\n]*|\|[^\S\n]*)?(?:\*\*)?({_whole(name)})")
    return [m.start(1) for m in pattern.finditer(text or "")]


def item_names(draft: str, extra=()) -> list[str]:
    """Names of the listed items, in the order the draft shows them."""
    names = [n.strip(" ·-—") for n in _ITEM_NAME.findall(draft or "")
             if _NAME_SHAPE.fullmatch(n.strip(" ·-—")) and _LABEL not in n]
    names += [str(n).strip() for n in extra or () if n and _NAME_SHAPE.fullmatch(str(n).strip())]
    unique = {}
    for name in names:
        # A name that opens more than one item (a status word, a repeated label) cannot mark one item.
        if len(_item_starts(draft, name)) == 1:
            unique.setdefault(name.casefold(), name)
    return sorted(unique.values(), key=lambda n: _item_starts(draft, n)[0])


def _segments(text: str, names: list[str]) -> tuple[list[tuple[int, int]], str | None]:
    """Where each item starts and ends in the text; an item ends at the next item or the blank line after it."""
    starts, at = [], 0
    for name in names:
        position = next((p for p in _item_starts(text, name) if p >= at), None)
        if position is None:  # written inside a sentence rather than as its own item
            found = re.compile(_whole(name), re.I).search(text, at)
            position = found.start() if found else None
        if position is None:
            return [], f"item_order:{name}" if re.search(_whole(name), text, re.I) else f"dropped_item:{name}"
        starts.append(position)
        at = position + len(name)
    spans = []
    for index, start in enumerate(starts):
        if index + 1 < len(starts):
            end = starts[index + 1]
        else:
            gap = text.find("\n\n", start)
            end = gap if gap >= 0 else len(text)
        spans.append((start, end))
    return spans, None


def check(draft: str, rewrite: str, question: str, names=(), facts: str = "", item_facts=None) -> str | None:
    """None when the rewrite keeps the draft's figures and items and adds only supplied facts; else why not."""
    if not rewrite or not rewrite.strip():
        return "empty"
    item_facts = {str(k).casefold(): v for k, v in (item_facts or {}).items()}
    kept, written, asked = numbers(draft), numbers(rewrite), numbers(question)
    supplied = numbers(facts) | {n for text in item_facts.values() for n in numbers(text)}
    added = written - kept - asked - supplied
    if added:
        return f"added_numbers:{sorted(added)[:6]}"
    dropped = kept - written
    if dropped:
        return f"dropped_numbers:{sorted(dropped)[:6]}"
    if _LABEL in draft and _LABEL not in rewrite:
        return "dropped_label"
    if "broker" in rewrite.casefold() and "broker" not in draft.casefold():
        return "broker_word"
    for word in ("evidence", "verified answer", "extra facts", "receipt"):
        if word in rewrite.casefold() and word not in draft.casefold():
            return f"internal_word:{word}"
    for word in _QUALIFIERS:
        pattern = rf"\b{re.escape(word)}\b"
        if re.search(pattern, draft, re.I) and not re.search(pattern, rewrite, re.I):
            return f"dropped_qualifier:{word}"
    listed = item_names(draft, names)
    if len(listed) >= 2:
        old, _ = _segments(draft, listed)
        new, problem = _segments(rewrite, listed)
        if problem:
            return problem
        old_outside = numbers("".join(draft[a:b] for a, b in _gaps(old, len(draft))))
        new_outside = numbers("".join(rewrite[a:b] for a, b in _gaps(new, len(rewrite))))
        for name, (a, b), (c, d) in zip(listed, old, new):
            mine, shown = numbers(draft[a:b]), numbers(rewrite[c:d])
            if shown - mine - old_outside - asked - numbers(item_facts.get(name.casefold(), "")):
                return f"item_figures:{name}"  # a figure moved to the wrong item
            if mine - shown - new_outside:
                return f"item_dropped_figure:{name}"
    return None


def _gaps(spans, length):
    """The text outside the item spans (the lead-in and closing notes)."""
    at = 0
    for start, end in spans:
        if start > at:
            yield at, start
        at = max(at, end)
    if at < length:
        yield at, length


def skip_reason(prepared: dict, status: dict, answer: str, language: str | None) -> str | None:
    if not enabled():
        return "off"
    if (language or "en") != "en" or prepared.get("reply_language") not in (None, "en"):
        return "language"
    if status.get("verdict") not in _ACCEPTED or status.get("resolution") == "deterministic_greeting":
        return "verdict"
    if not prepared.get("use_fast"):
        return "llm_written"
    if (prepared.get("timing_ms") or {}).get("agent") is not None:
        return "agent_written"
    if prepared.get("advice_kind") in _SKIP_KINDS:
        return "kind"
    if prepared.get("small_talk") or prepared.get("repeat_answer"):
        return "small_talk"
    if prepared.get("action_status") == "clarification":
        return "clarification"
    if not answer or not (_MIN_CHARS <= len(answer) <= _MAX_CHARS):
        return "length"
    return None


_PROJECT_FIELDS = (
    ("developer", "developer"), ("community", "community"), ("sub_community", "sub-community"),
    ("project_status", "status"), ("handover_time", "handover date"), ("bedrooms", "bedrooms"),
    ("price_label", "price"), ("sales_count", "recorded sales in the last 12 months"),
    ("last_sold_on", "latest recorded sale date"), ("median_rent_aed", "median annual rent AED"),
    ("rent_contracts", "rent contracts"), ("gross_yield_pct", "gross rental yield %"),
    ("size_sqft", "size sq ft"), ("pool_type", "pool"), ("amenities", "amenities"),
)
_RECEIPT_SKIP_SOURCES = frozenset({"propai_places", "propai_projects", "sale_date_window"})
_RECEIPT_SKIP_KEYS = frozenset({"where", "sql", "sorted_by", "query_filters", "rows_returned", "definitions", "spec",
                                "question", "sample", "date_column", "status", "sources", "latest_kind", "filters"})


def _value(value) -> str | None:
    """A fact value written the way it may be shown (rounded once, here, never by the LLM)."""
    from datetime import date, datetime
    from decimal import Decimal

    if value is None or value == "" or value == [] or value == {}:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (datetime, date)):
        return str(value)[:10]
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        return f"{round(value):,}" if abs(value) >= 1000 else f"{value:.2f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10000 else str(value)
    if isinstance(value, dict):
        if "label" in value and value.get("label"):
            return str(value["label"])
        parts = [f"{k} {v}" for k, v in ((k, _value(v)) for k, v in value.items()) if v]
        return ", ".join(parts) or None
    if isinstance(value, (list, tuple)):
        parts = [v for v in (_value(item) for item in list(value)[:12]) if v]
        return "; ".join(parts) or None
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]00:00:00(?:\.0+)?", text):
        text = text[:10]
    return text[:300] or None


def project_facts(rows) -> dict[str, str]:
    """name -> that project's verified fields, one line each."""
    facts = {}
    for row in rows or ():
        if not isinstance(row, dict) or not row.get("name"):
            continue
        fields = [f"{label}: {v}" for key, label in _PROJECT_FIELDS if (v := _value(row.get(key)))]
        if fields:
            facts[str(row["name"])] = "; ".join(fields)
    return facts


def receipt_facts(evidence) -> str:
    """The judge's evidence receipts, without query plumbing."""
    lines = []
    for receipt in (evidence or {}).get("retrieval_receipts") or ():
        if not isinstance(receipt, dict) or receipt.get("source") in _RECEIPT_SKIP_SOURCES:
            continue
        data = receipt.get("data") or {}
        if not isinstance(data, dict):
            continue
        fields = [f"{k}: {v}" for k, v in ((k, _value(v)) for k, v in data.items()
                                           if k not in _RECEIPT_SKIP_KEYS and not str(k).endswith(("_id", "_url", "key")))
                  if v]
        if fields:
            lines.append(f"{receipt.get('source')}: " + " | ".join(fields))
    return "\n".join(lines)


async def _snapshot(prepared: dict, question: str, timeout: float = 6.0) -> str:
    from app.answers import place_snapshot

    scope = place_snapshot.scope_of(prepared, question)
    if not scope:
        return ""
    try:
        found = await asyncio.wait_for(asyncio.to_thread(place_snapshot.fetch_snapshot, scope), timeout)
    except Exception as exc:  # extra context only: the answer stands without it
        log.info("answer_writer snapshot skipped reason=%s", type(exc).__name__)
        return ""
    return place_snapshot.render(found) if found else ""


def _prompt(question: str, draft: str, facts: str = "") -> str:
    return f"""You write the final reply of ACOT, a Dubai real-estate assistant, in the style of an excellent
ChatGPT answer: complete, well structured, detailed and easy to read.

You get the USER QUESTION, the VERIFIED ANSWER (checked; every fact in it must stay) and EXTRA FACTS
(more verified figures from the same Dubai Land Department records; each line states its own scope).

STRUCTURE
1. Open with 1-2 sentences that answer the question directly, the key figure or name in bold.
2. Then give the detail in the shape that fits the question, as bullet points or a table:
   - a count, price, trend or other statistic: a "**Key details**" bullet list with the period, area,
     property type and the main figures, then the useful breakdowns from EXTRA FACTS (bedrooms, ready vs
     off-plan, busiest projects, previous period);
   - a comparison: a Markdown table, then bullets on the main differences;
   - a list of projects, areas or agents: a numbered list in the SAME order as the verified answer, every
     item kept, each with 2-5 short bullets of its own facts (price, sales, bedrooms, status or handover,
     developer, rent or yield when given);
   - a calculation: numbered steps showing the working, then the result in bold;
   - an explanation or advice: short paragraphs or bullets.
3. "**What this means:**" 2-3 bullets that explain the figures for a buyer or investor: higher or lower,
   rising or falling, more or fewer sales, ready or off-plan, which option is cheaper. Use only what the
   facts show. Do not describe lifestyle, location, views, schools, amenities or quality unless a fact
   states it.
4. The caveats from the verified answer, short, in italics.
5. End with one question that offers a useful next step.
Bold the key figures. Keep lines short. Never give a one-line or bare answer to a data question: use the
extra facts that help answer this question (pick the most useful breakdowns; "Key details" has at most
8 bullets). Say plainly when an extra fact covers a different scope from the main figure. Exception: when the verified answer asks a clarifying question or says the data was
not found, keep it short, say what is missing, and offer two or three ways forward.

DATA RULES (strict)
- Every number, price, percentage, date, count, name and BRN in the verified answer must appear in your
  reply, exactly as written there.
- Use only figures from the verified answer or the extra facts, copied exactly as written there. Never
  calculate, round, convert or estimate a new figure. A date may be written as "23 Dec 2026".
- When the same figure is in both, use the verified answer's version.
- Keep each figure's scope and qualifier: say which period, place, home type and bedrooms it covers;
  never present a 12-month figure as a 6-month one or a project figure as an area figure. Keep words
  such as median, average, gross, net, before costs, recorded, registered, estimate.
- Keep listed items in the verified answer's order; a figure of one item never goes under another item.
- Keep the label "**Acot Recommend:**" in bold, word for word, where the verified answer has it.
- Say "agent", never "broker"; never name an agent's company.
- Do not mention a verified answer, extra facts, evidence, a snapshot, receipts, tools or databases. Say "our
  records" or "Dubai Land Department (DLD) registered sales" instead.
- Output only the reply, in Markdown.

USER QUESTION:
{question}

VERIFIED ANSWER:
{draft}

EXTRA FACTS:
{facts or "(none)"}
"""


async def rewrite(llm, question: str, draft: str, *, names=(), facts: str = "", item_facts=None,
                  timeout: float = 20.0) -> tuple[str, str | None]:
    """(text to show, reason the draft was kept or None). Never raises."""
    started = time.perf_counter()
    packet = "\n".join(filter(None, [*(f"PROJECT {name}: {text}" for name, text in (item_facts or {}).items()), facts]))
    packet = packet[:_FACTS_CHARS]
    try:
        async with asyncio.timeout(timeout):
            written = await llm.generate(_prompt(question, draft, packet),
                                         max_output_tokens=min(4000, 1500 + len(draft) // 2 + len(packet) // 3))
    except TimeoutError:
        reason, written = "timeout", ""
    except Exception as exc:  # the accepted answer is always a safe reply
        reason, written = f"error:{type(exc).__name__}", ""
    else:
        written = (written or "").strip()
        reason = check(draft, written, question, names, facts=packet, item_facts=item_facts)
    elapsed = round((time.perf_counter() - started) * 1000)
    if reason:
        log.info("answer_writer kept_draft reason=%s ms=%s", reason, elapsed)
        return draft, reason
    log.info("answer_writer rewritten ms=%s draft_chars=%s new_chars=%s", elapsed, len(draft), len(written))
    return written, None


async def finish(components: dict, prepared: dict, status: dict, question: str, answer: str,
                 language: str | None) -> str:
    """The reply to show for an accepted answer: the LLM's wording when it keeps every figure."""
    if (why := skip_reason(prepared, status, answer, language)):
        if why != "off":
            log.info("answer_writer skipped reason=%s kind=%s", why, prepared.get("advice_kind"))
        return answer
    chain = prepared.get("rag_chain") or components.get("rag_chain")
    llm = getattr(chain, "llm", None)
    if llm is None:
        return answer
    started = time.perf_counter()
    rows = [row for row in (prepared.get("structured_summary") or {}).get("projects") or () if isinstance(row, dict)]
    shown = [row.get("name") for row in rows]
    item_facts = project_facts(rows)
    facts = "\n".join(filter(None, [receipt_facts(prepared.get("response_judge_evidence")) if not rows else "",
                                    await _snapshot(prepared, question)]))
    text, reason = await rewrite(llm, question, answer, names=shown, facts=facts, item_facts=item_facts)
    prepared["answer_writer"] = {"status": "kept_draft" if reason else "rewritten", "reason": reason}
    if (path := os.getenv("ACOT_LLM_WRITER_LOG")):  # local evaluation only: both texts of one turn
        import json

        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps({"question": question, "kind": prepared.get("advice_kind"), "reason": reason,
                                  "ms": round((time.perf_counter() - started) * 1000), "facts": facts,
                                  "item_facts": item_facts, "draft": answer, "rewrite": text},
                                 ensure_ascii=False, default=str) + "\n")
    return text
