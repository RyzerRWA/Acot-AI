"""Three-layer chat memory: recent turns, older one-liners, key facts (app/memory/chat_digest.py)."""
import asyncio

from app.memory import chat_history
from app.memory.chat_digest import long_chat_notice, merge_facts, one_liner, snapshot
from app.memory.conversation_memory import ConversationMemory


def _ask(memory, n):
    memory.update(user_question=f"question {n} about Dubai Marina",
                  answer=f"**Answer {n}: DEC Towers yields 7.6%.**\n\n| table | row |", question_type="general")


def test_older_turns_become_one_liners_not_lost():
    memory = ConversationMemory()
    for n in range(1, 13):
        _ask(memory, n)
    assert len(memory.turns) == memory.MAX_TURNS == 8
    assert memory.turn_total == 12
    assert len(memory.older_turns) == 4
    assert memory.older_turns[0].startswith("question 1 about Dubai Marina -> Answer 1: DEC Towers yields 7.6%.")


def test_older_lines_capped_at_fifty_turns_in_all():
    memory = ConversationMemory()
    for n in range(1, 61):
        _ask(memory, n)
    assert len(memory.turns) + len(memory.older_turns) == 50
    assert memory.older_turns[0].startswith("question 11 ")


def test_key_facts_newest_value_wins_and_empty_never_clears():
    memory = ConversationMemory()
    merge_facts(memory, {"budget_aed": 2_000_000, "areas": ["Dubai Marina"], "buyer_goal": "yield investor"})
    merge_facts(memory, {"budget_aed": 1_800_000, "areas": [], "shortlist": ["DEC Towers"]})
    assert memory.key_facts == {"budget_aed": 1_800_000, "areas": ["Dubai Marina"], "buyer_goal": "yield investor",
                                "shortlist": ["DEC Towers"]}
    memory.clear()
    assert memory.key_facts == {} and memory.older_turns == [] and memory.turn_total == 0


def test_one_liner_keeps_question_headline_and_shown_projects():
    line = one_liner({"user_question": "best yield in Marina", "answer": "**Marina Pinnacle leads at 10.6%.** More.",
                      "shown_projects": [{"name": "Marina Pinnacle"}, {"name": "DEC Towers"}]})
    assert line == "best yield in Marina -> Marina Pinnacle leads at 10.6%. [shown: Marina Pinnacle, DEC Towers]"


def test_long_chat_notice_from_turn_fifty_every_ten():
    assert long_chat_notice(49) is None and long_chat_notice(51) is None
    assert long_chat_notice(50) and long_chat_notice(60)


def test_reload_restores_all_three_layers(monkeypatch):
    rows = []  # newest first, as the SQL returns them
    for n in range(20, 0, -1):
        rows.append({"user_question": f"q{n}", "answer": f"answer number {n}.", "standalone_question": f"q{n}", "projects": [],
                     "agents": [], "chat_memory": {"key_facts": {"budget_aed": 2_000_000}, "turn_total": n}})
    monkeypatch.setattr("app.database.postgres.fetch", lambda sql, params: rows[: params[1]])
    memory = ConversationMemory()
    assert chat_history.seed(memory, "chat-1") == 20
    assert [t["user_question"] for t in memory.turns] == [f"q{n}" for n in range(13, 21)]
    assert memory.older_turns[0] == "q1 -> answer number 1." and len(memory.older_turns) == 12
    assert memory.key_facts == {"budget_aed": 2_000_000} and memory.turn_total == 20
    assert snapshot(memory)["turn_total"] == 21


def test_agent_context_has_facts_older_lines_and_recent_turns():
    from app.agent.loop import _context_block

    memory = ConversationMemory()
    for n in range(1, 11):
        _ask(memory, n)
    merge_facts(memory, {"budget_aed": 2_000_000})
    block = _context_block(memory)
    assert "Key facts" in block and "2000000" in block
    assert "Earlier in this chat" in block and "- question 1 about Dubai Marina" in block
    assert "User: question 10 about Dubai Marina" in block


def test_remember_tool_saves_into_this_chat_only():
    from app.agent.tools import run_tool

    first, second = ConversationMemory(), ConversationMemory()
    asyncio.run(run_tool("remember", {"budget_aed": 1_500_000, "bedrooms": "2"}, {"memory": first}))
    assert first.key_facts == {"budget_aed": 1_500_000, "bedrooms": "2"} and second.key_facts == {}


def test_key_facts_travel_in_the_saved_response_data():
    from app.answers.structured_answer import build_frontend_response

    summary = {"projects": [], "chat_memory": {"key_facts": {"budget_aed": 1_500_000}, "turn_total": 3}}
    data = build_frontend_response("q", "q", "a", "general", summary, [])["data"]
    assert data["chat_memory"] == {"key_facts": {"budget_aed": 1_500_000}, "turn_total": 3}
    assert "chat_memory" not in build_frontend_response("q", "q", "a", "general", {"projects": []}, [])["data"]


def test_curly_apostrophe_negative_wording_is_caught():
    from app.agent.loop import rule_problems
    assert rule_problems("The earlier answer didn’t include its price, so I can’t quote it.")


def test_agent_cards_make_a_card_response_type():
    from app.answers.structured_answer import build_frontend_response

    summary = {"projects": [{"name": "Manchester Tower", "key": "MARSA DUBAI_DUBAI MARINA_MANCHESTER TOWER"}],
               "show_project_cards": True}
    assert build_frontend_response("details of Manchester Tower", "q", "a", "general", summary, [])["response_type"] \
        == "project_list"


def test_summary_is_never_shared_between_different_periods(monkeypatch):
    import asyncio

    import app.agent.tools as tools

    calls = []
    monkeypatch.setattr(tools, "_market_summary", lambda engine, fetch, spec, today: calls.append(spec) or {"p": spec.get("period")})

    async def main():
        ctx = {}
        a = tools._summary_task(None, None, {"mode": "rows", "places": ["Dubai Marina"], "period": "last_6_months"}, None, ctx)
        b = tools._summary_task(None, None, {"mode": "rows", "places": ["Dubai Marina"], "period": "2024"}, None, ctx)
        same = tools._summary_task(None, None, {"mode": "aggregate", "places": ["Dubai Marina"], "period": "2024",
                                                "group_by": ["bedrooms"]}, None, ctx)
        return await a, await b, same is b

    first, second, shared = asyncio.run(main())
    assert first == {"p": "last_6_months"} and second == {"p": "2024"} and shared and len(calls) == 2


def test_failed_name_lookup_is_not_remembered(monkeypatch):
    from app.retrieval import name_resolver as nr
    import app.retrieval.propai_catalog as cat

    nr._exact.cache_clear()
    nr._resolve.cache_clear()
    monkeypatch.setattr(cat, "exact_catalog_area", lambda name: (_ for _ in ()).throw(RuntimeError("pool timeout")))
    assert nr.is_exact("Marina Gate") is True and nr.resolve("Marina Gat") is None
    monkeypatch.setattr(cat, "exact_catalog_area", lambda name: name == "Marina Gate")
    monkeypatch.setattr(cat, "exact_project_candidates", lambda name: [])
    assert nr.is_exact("Marina Gate") is True and nr.is_exact("Marina Gat") is False
    nr._exact.cache_clear()
    nr._resolve.cache_clear()
