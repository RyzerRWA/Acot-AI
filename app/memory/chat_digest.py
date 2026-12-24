"""Three-layer chat memory, one per chat.

1. Recent: the last ConversationMemory.MAX_TURNS turns, word for word (kept in memory.turns).
2. Older: each turn that drops out of the recent window becomes one line (question -> key result), up to
   MAX_TOTAL_TURNS turns in all. Built by code from what was said and shown, with no model call.
3. Key facts: what the user told us about their search (budget, bedrooms, goal, shortlist...). The agent's
   `remember` tool fills them; they never drop out and are saved with each answer, so a reload restores them.
"""
from __future__ import annotations

import re

MAX_TOTAL_TURNS = 50
LONG_CHAT_NOTICE_EVERY = 10  # from turn 50 on, every 10th answer suggests a new chat for a new topic
FACT_FIELDS = ("budget_aed", "bedrooms", "property_type", "status", "areas", "buyer_goal", "shortlist", "notes")


def _plain(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", str(text or ""))  # links -> their label
    text = re.sub(r"[*_`#>|]", "", text)
    return " ".join(text.split())


def headline(answer: str, limit: int = 180) -> str:
    """The answer's opening statement: its first non-empty line, first sentence."""
    for line in str(answer or "").splitlines():
        line = _plain(line)
        if len(line) > 3 and not set(line) <= set("-: "):
            first = re.split(r"(?<=[.!?])\s+", line)[0]
            return first[:limit] + ("…" if len(first) > limit else "")
    return ""


def one_liner(turn: dict) -> str:
    """'asked -> key result [projects shown]' for a turn leaving the recent window."""
    asked = _plain(turn.get("user_question") or turn.get("question") or "")[:140]
    said = headline(turn.get("answer") or "")
    names = []
    for row in (turn.get("shown_projects") or turn.get("projects") or turn.get("candidate_names") or [])[:3]:
        name = row.get("name") if isinstance(row, dict) else row
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    line = asked + (f" -> {said}" if said else "")
    return line + (f" [shown: {', '.join(names)}]" if names else "")


def fold_dropped(memory, dropped: list[dict]) -> None:
    """Turns pushed out of the recent window join the older one-liners (capped)."""
    older = list(getattr(memory, "older_turns", None) or [])
    older += [line for line in (one_liner(t) for t in dropped) if line]
    keep = MAX_TOTAL_TURNS - getattr(memory, "MAX_TURNS", 8)
    memory.older_turns = older[-keep:]


def merge_facts(memory, facts: dict) -> dict:
    """The newest value of each fact wins; empty values clear nothing; lists are kept short."""
    current = dict(getattr(memory, "key_facts", None) or {})
    for field in FACT_FIELDS:
        if field not in facts:
            continue
        value = facts[field]
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            value = [str(v)[:80] for v in value if str(v).strip()][:8]
        elif isinstance(value, str):
            value = value.strip()[:200]
        current[field] = value
    memory.key_facts = current
    return current


def snapshot(memory) -> dict:
    """What is saved with each answer so a reload restores layers 2 and 3 exactly."""
    return {"key_facts": dict(getattr(memory, "key_facts", None) or {}),
            "turn_total": int(getattr(memory, "turn_total", 0) or len(getattr(memory, "turns", None) or [])) + 1}


def long_chat_notice(turn_number: int) -> str | None:
    if turn_number >= MAX_TOTAL_TURNS and (turn_number - MAX_TOTAL_TURNS) % LONG_CHAT_NOTICE_EVERY == 0:
        return ("_This chat is getting long. For a new topic, start a new chat; your budget, preferences and "
                "shortlist stay saved here._")
    return None
