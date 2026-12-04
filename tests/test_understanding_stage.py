from types import SimpleNamespace as NS

import run
from app.answers.turn_resolve import _context_schema
from app.memory.conversation_memory import ConversationMemory


def test_planner_schema_requires_standalone_question():
    schema = _context_schema()
    assert "standalone_question" in schema["properties"] and "standalone_question" in schema["required"]


def test_record_understanding_keeps_standalone_or_falls_back_to_question():
    memory = NS()
    got = run._record_understanding("which suits a family", {"standalone_question": "Which shown JVC project suits a family?",
                                                             "task_relation": "review"}, memory)
    assert memory.last_understanding is got and got["standalone_question"].startswith("Which shown JVC")
    assert run._record_understanding("q", {"standalone_question": "  "}, memory)["standalone_question"] == "q"


def test_new_task_forgets_last_search_but_keeps_buyer_brief():
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Sports City"})
    memory.active_candidates = [{"name": "Old Tower"}]
    memory.buyer_context = {"budget_aed": {"value": 1_500_000, "quote": "1.5m"}}
    run._forget_previous_task(memory)
    assert memory.get_dialogue_state().get("action") == "general"
    assert not memory.get_dialogue_state().get("place") and memory.active_candidates == []
    assert memory.buyer_context["budget_aed"]["value"] == 1_500_000
