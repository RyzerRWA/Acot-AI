"""Answer a follow-up about the results just shown, from those rows, with the LLM.

"Which of these are ready?", "the third one", "how many sales did the cheapest one have?", "their BRN":
the planner knows the question points at the list on screen, but a fixed handler may not cover the exact
wording and the judge then falls back to "Which earlier detail…?". The shown rows already hold the
verified facts, so the LLM answers from them, in display order, and a code check stands in for the judge:
every figure must come from the rows or the question, every bold name must be a shown name, and no
agency (broker company) is ever named. When the rows cannot answer, the LLM says so and the existing
reply stands.
"""

from __future__ import annotations

import asyncio
from datetime import date
import logging
import re

from app.answers.answer_writer import numbers, project_facts

log = logging.getLogger("acot.shown_results")
_NOT_ANSWERABLE = "NOT_IN_SHOWN_RESULTS"
_AGENT_FIELDS = (("brn", "BRN"), ("card_rank", "card rank"), ("card_expiry_date", "card valid until"))


def shown_rows(memory) -> tuple[str, list[dict]]:
    """("projects" | "agents", rows in display order) from the last answer the user saw, or ("", [])."""
    turns = getattr(memory, "turns", None) or []
    agents = (turns[-1].get("displayed_agents") if turns else None) or []
    if agents:
        return "agents", [dict(row) for row in agents if isinstance(row, dict) and row.get("name")]
    projects = [dict(row) for row in getattr(memory, "active_candidates", None) or ()
                if isinstance(row, dict) and row.get("name") and str(row.get("entity_type") or "project").lower() == "project"]
    return ("projects", projects) if projects else ("", [])


def _facts(kind: str, rows: list[dict]) -> str:
    if kind == "agents":
        lines = []
        for index, row in enumerate(rows, 1):
            bits = [f"{label}: {str(row[key])[:10] if key == 'card_expiry_date' else row[key]}"
                    for key, label in _AGENT_FIELDS if row.get(key)]
            lines.append(f"{index}. {row['name']}: " + "; ".join(bits))
        return "\n".join(lines)
    facts = project_facts(rows)
    lines = []
    for index, row in enumerate(rows, 1):
        bits = [_card_facts(row), facts.get(str(row["name"]), "")]
        lines.append(f"{index}. {row['name']}: " + "; ".join(b for b in bits if b) or "no further details")
    return "\n".join(lines)


def _money(value) -> str | None:
    return f"AED {value:,.0f}" if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _card_facts(row: dict) -> str:
    """Card fields saved under other names than the answer payload's (developer_name, price, bedroom_min/max)."""
    bits = []
    if (developer := row.get("developer_name") or row.get("developer")):
        bits.append(f"developer: {developer}")
    if (price := _money(row.get("price"))) and not row.get("price_label"):
        kind = "median recorded sale (last 12 months)" if row.get("price_kind") in {"recent_sale", "median_sale"} else "price"
        bits.append(f"{kind}: {price}")
    low, high = row.get("bedroom_min"), row.get("bedroom_max")
    if low is not None and not row.get("bedrooms"):
        bits.append(f"bedrooms: {low}" + (f" to {high}" if high not in (None, low) else ""))
    if (description := str(row.get("description") or "").strip()):
        bits.append(f"description: {description[:400]}")
    return "; ".join(bits)


def _prompt(question: str, kind: str, facts: str) -> str:
    what = "agents" if kind == "agents" else "projects"
    agent_rule = ('. Say "agent", never "broker"; never name an agency or company'
                  if kind == "agents" else ", and their developers when the facts give them")
    return f"""You are ACOT, a Dubai real-estate assistant. The user just saw the {what} listed below, numbered in
the order shown ("the first one" = 1). Answer the user's follow-up using ONLY these facts.

Write a clear, well-structured reply: the direct answer first (names and key figures in bold), then the
supporting facts as bullet points, then one short question offering a useful next step.

Rules:
- Use only the facts below. Copy every figure exactly; never calculate, round or estimate a new one,
  except to compare or rank the figures that are given (cheapest, most sales, ready or not).
- Name only {what} from the list{agent_rule}.
- Today is {date.today().isoformat()}. "Ready" in a status means the record lists it as ready; if its handover
  date is after today, say both facts plainly (listed as ready, handover date still ahead) instead of choosing one.
- If these facts cannot answer the question, reply with exactly {_NOT_ANSWERABLE} and nothing else.
- Output only the reply, in Markdown.

SHOWN {what.upper()}:
{facts}

USER FOLLOW-UP:
{question}
"""


def check(reply: str, question: str, kind: str, rows: list[dict], facts: str) -> str | None:
    if not reply or _NOT_ANSWERABLE in reply:
        return "not_answerable"
    if added := numbers(reply) - numbers(facts) - numbers(question) - {str(i) for i in range(1, len(rows) + 1)}:
        return f"added_numbers:{sorted(added)[:6]}"
    if "broker" in reply.casefold():
        return "broker_word"
    shown = {str(row["name"]).casefold() for row in rows} | {
        str(row.get(key)).casefold() for row in rows for key in ("developer", "developer_name", "community", "sub_community")
        if row.get(key)}
    for bold in re.findall(r"\*\*([^*\n]{2,80})\*\*", reply):
        name = bold.strip(" :·-—")
        if (not re.search(r"\d", name) and len(name.split()) <= 6 and name[:1].isupper()
                and name.casefold() not in shown and not any(name.casefold() in s or s in name.casefold() for s in shown)
                and not re.search(r"(?i)\b(?:ready|off-plan|yes|no|completed|handover|under construction|key details|what this means|all|none)\b", name)):
            return f"unknown_name:{name}"
    return None


async def answer(llm, question: str, memory, *, timeout: float = 15.0) -> str | None:
    """A reply built from the shown rows, or None when they cannot answer it (the existing reply stands)."""
    kind, rows = shown_rows(memory)
    if not rows or llm is None:
        return None
    facts = _facts(kind, rows[:20])
    if (ranks := shown_rankings(memory)):
        facts += "\nRANKINGS (computed): " + "; ".join(f"{k}: {v}" for k, v in ranks.items())
    try:
        async with asyncio.timeout(timeout):
            reply = (await llm.generate(_prompt(question, kind, facts), max_output_tokens=1800) or "").strip()
    except Exception as exc:  # the existing reply is always a safe fallback
        log.info("shown_results skipped reason=%s", type(exc).__name__)
        return None
    if (problem := check(reply, question, kind, rows[:20], facts)):
        log.warning("shown_results kept_fallback reason=%s", problem)
        return None
    log.info("shown_results answered kind=%s rows=%s", kind, len(rows))
    return reply


# Rankings of the shown cards, computed in code for every list (no phrase matching): the planner and the answer
# read "the cheapest one", "सबसे सस्ता", "الأرخص", "the one that sold most" against these, in any language.
_RANK_FIELDS = (("price", "price (median recorded sale)"), ("sales_count", "recorded sales"),
                ("gross_yield_pct", "gross rental yield %"), ("handover_time", "handover date"))


def _rank_value(row: dict, field: str):
    value = row.get(field)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if field == "handover_time" and isinstance(value, str) and value.strip():
        return value.strip()[:10]  # ISO dates compare as text
    return None


def shown_rankings(memory) -> dict | None:
    """{"lowest price (median recorded sale)": "Joy (2850000)", ...} for the projects on screen, or None."""
    kind, rows = shown_rows(memory)
    if kind != "projects" or len(rows) < 2:
        return None
    ranks = {}
    for field, label in _RANK_FIELDS:
        scored = [(value, row["name"]) for row in rows if (value := _rank_value(row, field)) is not None]
        if len(scored) < 2:
            continue
        for word, pick in (("lowest", min), ("highest", max)):
            best = pick(value for value, _ in scored)
            names = [name for value, name in scored if value == best]
            word = {"lowest": "earliest", "highest": "latest"}[word] if field == "handover_time" else word
            ranks[f"{word} {label}"] = f"{' and '.join(names)} ({best})"
    return ranks or None


def resolve_reference(question: str, memory) -> dict | None:
    """Kept for callers: the shown-list rankings (the planner decides which one the question means)."""
    return shown_rankings(memory)
