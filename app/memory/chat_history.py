"""Reload a conversation's recent turns from the chats the backend already saves (read-only).

ACOT keeps conversation memory in the server process. A restart, a deploy, or the idle-session cleanup
empties it, and the next follow-up would start from nothing. The backend stores every turn in
acot.messages (the user's question and ACOT's full reply, linked by turn_id) under the conversation
whose ai_session_id is this session's id, so a new session memory is seeded from there.

Read-only. Closed chats are not reloaded. The question being answered right now has no ready reply yet,
so it is not included. Any failure leaves the memory empty, as before.
"""

from __future__ import annotations

import logging

log = logging.getLogger("acot.chat_history")

_AGENT_KEYS = ("name", "brn", "card_rank", "card_expiry_date")

_SQL = """
    select u.question as user_question,
           a.response_json ->> 'answer' as answer,
           a.response_json ->> 'standalone_question' as standalone_question,
           a.response_json -> 'data' -> 'projects' as projects,
           a.response_json -> 'data' -> 'brokers' as agents,
           a.response_json -> 'data' -> 'chat_memory' as chat_memory
    from acot.conversations c
    join acot.messages u on u.conversation_id = c.id and u.role = 'user' and u.status = 'ready'
    join acot.messages a on a.conversation_id = c.id and a.turn_id = u.turn_id
                        and a.role = 'assistant' and a.status = 'ready'
    where c.ai_session_id = %s and c.status <> 'closed'
    order by u.created_at desc
    limit %s
"""


def load_turns(session_id: str, limit: int = 8) -> list[dict]:
    """The session's last answered turns, oldest first; [] when there are none or the read fails."""
    if not session_id or session_id.startswith("guest:"):
        return []
    try:
        from app.database.postgres import fetch

        rows = fetch(_SQL, (session_id, int(limit)))
    except Exception as exc:  # memory is a help, never a reason to fail the chat
        log.warning("chat history not reloaded: %s", type(exc).__name__)
        return []
    turns = []
    for row in reversed(rows or []):
        asked, said = (row.get("user_question") or "").strip(), (row.get("answer") or "").strip()
        if not (asked and said):
            continue
        turn = {"user_question": asked, "standalone_question": (row.get("standalone_question") or asked).strip(),
                "answer": said, "reloaded": True}
        projects = [dict(p, entity_type="project") for p in row.get("projects") or () if isinstance(p, dict) and p.get("name")]
        if projects:
            turn["shown_projects"] = projects
        agents = [{k: a.get(k) for k in _AGENT_KEYS if a.get(k) not in (None, "")}
                  for a in row.get("agents") or () if isinstance(a, dict) and (a.get("name") or a.get("brn"))]
        if agents:
            turn["displayed_agents"] = agents  # name, BRN and rating only: the agency is never named
        if isinstance(row.get("chat_memory"), dict):
            turn["chat_memory"] = row["chat_memory"]
        turns.append(turn)
    return turns


def seed(memory, session_id: str, limit: int | None = None) -> int:
    """Fill an empty session memory with the saved chat: the recent turns word for word, older ones as one
    line each, and the latest saved key facts (app/memory/chat_digest.py). Returns how many turns were reloaded."""
    from app.memory.chat_digest import MAX_TOTAL_TURNS, fold_dropped

    if getattr(memory, "turns", None):
        return 0
    turns = load_turns(session_id, limit or MAX_TOTAL_TURNS)
    reloaded = len(turns)
    if turns:
        recent = getattr(memory, "MAX_TURNS", 8)
        older, turns = turns[:-recent], turns[-recent:]
        memory.older_turns = []
        if older:
            fold_dropped(memory, older)
        saved = next((t["chat_memory"] for t in reversed(older + turns) if isinstance(t.get("chat_memory"), dict)), {})
        memory.key_facts = dict(saved.get("key_facts") or {})
        memory.turn_total = max(int(saved.get("turn_total") or 0), len(older) + len(turns))
        memory.turns = turns
        memory.last_user_question = turns[-1]["user_question"]
        # The cards of the latest list shown, so "the second one" still points at the same project.
        if (shown := next((t["shown_projects"] for t in reversed(turns) if t.get("shown_projects")), None)):
            memory.active_candidates = [dict(row) for row in shown]
        log.info("chat history reloaded turns=%s", len(turns))
    return reloaded
