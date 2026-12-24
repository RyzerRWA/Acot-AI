"""Conversation memory keeps the whole chat: the planner sees both sides, and a new session reloads it."""

from app.answers.turn_resolve import conversation_transcript
from app.memory import chat_history
from app.memory.conversation_memory import ConversationMemory


def _memory(turns):
    memory = ConversationMemory(None)
    memory.turns = turns
    return memory


def test_planner_sees_what_both_sides_said_oldest_first():
    memory = _memory([
        {"user_question": "2 bed in JVC under 1.5m", "standalone_question": "2 bed apartments in JVC under AED 1.5m",
         "answer": "I found 8 projects. 1. **Binghatti Corner** AED 1,200,000"},
        {"user_question": "only ready ones", "answer": "Here are 5 ready projects in JVC."},
    ])
    shown = conversation_transcript(memory)
    assert [e["turn"] for e in shown] == [1, 2]
    assert shown[0]["user_meant"] == "2 bed apartments in JVC under AED 1.5m" and "Binghatti Corner" in shown[0]["acot"]
    assert "user_meant" not in shown[1] and shown[1]["acot"] == "Here are 5 ready projects in JVC."


def test_long_answers_are_trimmed_but_the_latest_keeps_more():
    long = "word " * 1000
    shown = conversation_transcript(_memory([{"user_question": "a", "answer": long}, {"user_question": "b", "answer": long}]))
    assert len(shown[0]["acot"]) == 501 and len(shown[1]["acot"]) == 1501


def test_new_session_memory_reloads_the_saved_chat(monkeypatch):
    rows = [  # newest first, as the query returns them
        {"user_question": "And the median?", "answer": "AED 2,160,000.", "standalone_question": None},
        {"user_question": "Apartments sold in Dubai Hills?", "answer": "757 sales.", "standalone_question": "x"},
    ]
    seen = {}

    def fetch(sql, params):
        seen["params"] = params
        return rows

    monkeypatch.setattr("app.database.postgres.fetch", fetch)
    memory = ConversationMemory(None)
    assert chat_history.seed(memory, "6f1c2d3e-0000-4000-8000-000000000000") == 2
    assert [t["user_question"] for t in memory.turns] == ["Apartments sold in Dubai Hills?", "And the median?"]
    assert memory.last_user_question == "And the median?" and seen["params"][1] == 50  # recent 8 + older one-liners
    assert chat_history.seed(memory, "6f1c2d3e-0000-4000-8000-000000000000") == 0  # never over a live memory


def test_reload_never_breaks_the_chat(monkeypatch):
    def down(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr("app.database.postgres.fetch", down)
    memory = ConversationMemory(None)
    assert chat_history.seed(memory, "6f1c2d3e-0000-4000-8000-000000000000") == 0 and memory.turns == []
    assert chat_history.load_turns("guest:abc") == [] and chat_history.load_turns("") == []


def test_reload_restores_the_cards_the_user_saw(monkeypatch):
    rows = [{"user_question": "Agents in Marina", "answer": "Here are 2 agents.", "standalone_question": None, "projects": None,
             "agents": [{"name": "Ana Lee", "brn": "11111", "agency_name": "Alpha Realty", "card_rank": "Five Star"}]},
            {"user_question": "Townhouses in AR3", "answer": "10 projects.", "standalone_question": None,
             "projects": [{"name": "May", "price": 3000000}, {"name": "Anya 2", "price": 3012500}], "agents": None}]
    monkeypatch.setattr("app.database.postgres.fetch", lambda sql, params: rows)
    memory = ConversationMemory(None)
    chat_history.seed(memory, "6f1c2d3e-0000-4000-8000-000000000000")
    assert [r["name"] for r in memory.active_candidates] == ["May", "Anya 2"]
    assert memory.turns[-1]["displayed_agents"] == [{"name": "Ana Lee", "brn": "11111", "card_rank": "Five Star"}]


def test_follow_up_about_the_shown_list_uses_only_the_shown_rows():
    from app.answers import shown_results

    memory = ConversationMemory(None)
    memory.turns = [{"user_question": "Townhouses in AR3", "answer": "10 projects."}]
    memory.active_candidates = [{"name": "May", "project_status": "Under Construction", "handover_time": "2027-09-30",
                                 "sales_count": 27}, {"name": "Anya", "project_status": "Secondary Ready", "sales_count": 48}]
    kind, rows = shown_results.shown_rows(memory)
    facts = shown_results._facts(kind, rows)
    assert facts.startswith("1. May:") and "2. Anya:" in facts
    good = "**Anya** is ready.\n- Anya: Secondary Ready, **48** recorded sales.\n\nWould you like its prices?"
    assert shown_results.check(good, "which are ready?", kind, rows, facts) is None
    assert shown_results.check("**Anya** had **52** sales.", "q", kind, rows, facts).startswith("added_numbers")
    assert shown_results.check("**Joy** is ready.", "q", kind, rows, facts) == "unknown_name:Joy"
    assert shown_results.check("NOT_IN_SHOWN_RESULTS", "q", kind, rows, facts) == "not_answerable"


def test_agent_follow_ups_never_name_the_agency():
    from app.answers import shown_results

    memory = ConversationMemory(None)
    memory.turns = [{"user_question": "agents", "answer": "x", "displayed_agents": [
        {"name": "Ana Lee", "brn": "11111", "card_rank": "Five Star", "agency_name": "Alpha Realty"}]}]
    kind, rows = shown_results.shown_rows(memory)
    assert kind == "agents" and "Alpha" not in shown_results._facts(kind, rows)
    assert shown_results.check("**Ana Lee** works at Alpha Real Estate Brokers.", "q", kind, rows, "11111") == "broker_word"


def test_rankings_of_the_shown_cards_are_computed_without_phrase_matching():
    from app.answers.shown_results import shown_rankings

    memory = ConversationMemory(None)
    memory.turns = [{"user_question": "Townhouses in AR3", "answer": "10 projects."}]
    memory.active_candidates = [{"name": "May", "price": 3000000, "sales_count": 27, "handover_time": "2027-09-30 00:00:00"},
                                {"name": "Anya", "price": 2900000, "sales_count": 48, "handover_time": "2026-10-31"},
                                {"name": "Joy", "price": 2850000, "sales_count": 26, "handover_time": "2022-08-30"}]
    ranks = shown_rankings(memory)
    assert ranks["lowest price (median recorded sale)"] == "Joy (2850000)"
    assert ranks["highest recorded sales"] == "Anya (48)"
    assert ranks["latest handover date"] == "May (2027-09-30)"
    memory.active_candidates = memory.active_candidates[:1]
    assert shown_rankings(memory) is None


def test_project_follow_ups_may_name_developers():
    from app.answers import shown_results

    memory = ConversationMemory(None)
    memory.turns = [{"user_question": "Townhouses in AR3", "answer": "10 projects."}]
    memory.active_candidates = [{"name": "May", "developer": "EMAAR DEVELOPMENT P.J.S.C."}, {"name": "Joy", "developer": "EMAAR DEVELOPMENT P.J.S.C."}]
    kind, rows = shown_results.shown_rows(memory)
    facts = shown_results._facts(kind, rows)
    prompt = shown_results._prompt("Who is the developer of each?", kind, facts)
    assert "never name an agency" not in prompt and "EMAAR" in facts
    assert shown_results.check("**May** and **Joy** are by **EMAAR DEVELOPMENT P.J.S.C.**", "q", kind, rows, facts) is None
