"""With the agent on, metro and report-style questions go to the agent, never to the old pipeline's shortcuts."""
import asyncio

import pytest

import run
from app.memory.conversation_memory import ConversationMemory


@pytest.mark.parametrize("agent_on, question, shortcut", [
    (True, "Give me a sales data summary for JVC", None),
    (True, "How far is the metro from Dubai Hills Mall?", None),
    (False, "Give me a sales data summary for JVC", "report"),
    (False, "How far is the metro from Dubai Hills Mall?", "metro"),
])
def test_old_shortcuts_run_only_without_the_agent(monkeypatch, agent_on, question, shortcut):
    monkeypatch.setenv("ACOT_AGENT", "1" if agent_on else "0")
    used = []

    async def metro(*_):
        used.append("metro")
        return {}, "metro answer", {"verdict": "PASS"}

    async def report(*_, **__):
        used.append("report")
        return {}, "report answer", {"verdict": "PASS"}

    async def main_path(*_, **__):
        used.append("main")
        return {}, "agent answer", {}, {"verdict": "PASS"}

    monkeypatch.setattr(run, "_metro_turn", metro if shortcut == "metro" else (lambda *_: asyncio.sleep(0)))
    monkeypatch.setattr(run, "_dld_query_rescue", report)
    monkeypatch.setattr(run, "_pending_project_information", lambda *_: False)
    monkeypatch.setattr(run, "looks_like_comparison", lambda *_: False)
    monkeypatch.setattr(run, "_review_and_repair", main_path)
    components = {"conversation_memory": ConversationMemory(None)}
    try:
        asyncio.run(run._validated_chat_turn(question, components, "en"))
    except Exception:
        pass  # only the route taken matters here, not the stubbed answer's finishing steps
    assert used[0] == (shortcut or "main")


def test_the_agent_is_on_unless_switched_off(monkeypatch):
    from app.agent import loop as agent

    monkeypatch.delenv("ACOT_AGENT", raising=False)
    assert agent.enabled()
    monkeypatch.setenv("ACOT_AGENT", "0")
    assert not agent.enabled()


def test_a_hindi_question_reaches_the_agent_without_planner_or_translation_calls(monkeypatch):
    from app.answers import turn_resolve

    monkeypatch.setenv("ACOT_AGENT", "1")
    calls, seen = [], []

    async def planner(*_, **__):
        calls.append("planner")

    async def translate(*_, **__):
        calls.append("translate")

    async def prepare(question, components, **kwargs):
        seen.append((question, kwargs.get("input_question")))
        return {"use_fast": True, "fast_answer": "x", "repeat_answer": True}

    async def generate(*_, **__):
        return ""

    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", planner)
    monkeypatch.setattr(run, "english_search_question", translate)
    monkeypatch.setattr(run, "_prepare_acot_turn", prepare)
    monkeypatch.setattr(run, "_llm_generate_from", lambda *_: generate)
    question = "JVC में 2 बेडरूम का किराया कितना है?"
    asyncio.run(run._prepare_chat_turn_once(question, {"conversation_memory": ConversationMemory(None)}, "hi"))
    assert calls == [] and seen == [(question, question)]


@pytest.mark.parametrize("agent_on", [True, False])
def test_old_recovery_never_reworks_an_agent_answer(monkeypatch, agent_on):
    monkeypatch.setenv("ACOT_AGENT", "1" if agent_on else "0")
    used = []
    memory = ConversationMemory(None)

    async def main_path(*_, **__):
        return ({"advice_kind": "agent"}, "No records were found for that filter.", {"conversation_memory": memory},
                {"verdict": "VALID_LIMITATION"})

    async def rescue(*_, **__):
        used.append("rescue")

    async def public(*_, **__):
        used.append("public")

    monkeypatch.setattr(run, "_metro_turn", lambda *_: asyncio.sleep(0))
    monkeypatch.setattr(run, "_review_and_repair", main_path)
    monkeypatch.setattr(run, "_dld_query_rescue", rescue)
    monkeypatch.setattr(run, "_public_search_turn", public)
    monkeypatch.setattr(run, "_pending_project_information", lambda *_: True)
    try:
        asyncio.run(run._validated_chat_turn("Average rent in a place with no data", {"conversation_memory": memory}, "en"))
    except Exception:
        pass
    assert ("rescue" in used) is (not agent_on)
