"""A broker's question about their own leads is answered from the CRM, and the answer check sees those leads (ACOT QA 18)."""
import asyncio
import json
from types import SimpleNamespace

import pytest

import run
from app.answers import response_validation as validation, turn_resolve
from app.memory.conversation_memory import ConversationMemory

QUESTION = "Which of my leads can I contact right now, what is each one's budget and area, and who should I call first?"
CRM_ANSWER = "Call Lead 40 first: accepted, up to AED 2M in Dubai Marina."
LEADS = [{"leadId": f"L{n}", "name": f"Lead {n}", "score": 9, "introStatus": "accepted",
          "wants": {"budget_max_aed": 2_000_000, "preferred_areas": ["Dubai Marina"]}} for n in range(1, 41)]


def components(reply, planner_calls, monkeypatch):
    prompts = []

    class Llm:
        async def generate(self, prompt, **_):
            prompts.append(prompt)
            return json.dumps(reply)

        async def generate_structured(self, *_, **__):
            raise AssertionError("not used: review is stubbed")

    async def planner(*_, **__):
        planner_calls.append(1)
        return {"requested_action": "general", "information_source": "market", "task_relation": "new"}

    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", planner)
    llm = Llm()
    return {
        "conversation_memory": ConversationMemory(llm), "rag_chain": SimpleNamespace(llm=llm), "audience": "broker",
        "hybrid_retriever": None, "context_builder": None, "investment_analyzer": None,
        "profile": {"companion": {"kind": "companion", "crm": {"leads": LEADS}, "index": LEADS, "claimProjects": []}},
    }


def ask(monkeypatch, verdict):
    payloads, planner_calls, rescues = [], [], []

    async def review(payload, _generate):
        payloads.append(payload)
        return dict(verdict)

    async def rescue(*_, **__):
        rescues.append(1)

    async def rewrite(*_, **__):
        return CRM_ANSWER

    monkeypatch.setattr(validation, "review", review)
    monkeypatch.setattr(validation, "regenerate", rewrite)
    monkeypatch.setattr(run, "_dld_query_rescue", rescue)
    monkeypatch.setattr(run, "_public_search_turn", rescue)
    parts = components({"market": False, "source": "crm", "answer": CRM_ANSWER, "leads": [{"leadId": "L40"}]},
                       planner_calls, monkeypatch)
    _, response = asyncio.run(run._validated_chat_turn(QUESTION, parts, "en"))
    return response, payloads, planner_calls, rescues


def test_lead_question_is_answered_from_the_crm_and_checked_against_every_lead(monkeypatch):
    response, payloads, planner_calls, rescues = ask(monkeypatch, {"verdict": "PASS"})
    assert response["answer"] == CRM_ANSWER
    assert response["companion"]["source"] == "crm"
    assert [lead["leadId"] for lead in response["companion"]["leads"]] == ["L40"]
    assert planner_calls == []  # the market planner can't see the leads, so it never gets the question
    leads = payloads[0]["evidence"]["broker_crm"]["crm"]["leads"]
    assert len(leads) == 40 and leads[-1]["wants"]["budget_max_aed"] == 2_000_000
    assert "broker_crm" not in payloads[0]["evidence"]["bounded_sections"]
    assert rescues == []


def test_a_rejected_lead_answer_never_asks_for_a_building_or_claims_market_data(monkeypatch):
    verdict = {"verdict": "FAIL", "stage": "response_generation", "reason": "x", "missing": [], "checks": {"numbers": "fail"}}
    response, _, _, rescues = ask(monkeypatch, verdict)
    assert "your leads" in response["answer"]
    assert "building" not in response["answer"]
    assert response["companion"]["source"] == "crm"
    assert rescues == []  # no DLD records or web answer in place of the broker's leads


def turn(monkeypatch, reply):
    parts = components(reply, [], monkeypatch)
    coverage = {}
    prepared = asyncio.run(run._broker_companion_turn("q", parts, coverage, {}, 0))
    return prepared, coverage, parts


@pytest.mark.parametrize(("reply", "carried"), [
    ({"market": True}, False),
    ({"market": False, "also_market": True, "answer": "Lead 1 fits."}, True),
])
def test_market_questions_still_go_to_the_market_answer(monkeypatch, reply, carried):
    prepared, coverage, parts = turn(monkeypatch, reply)
    assert prepared is None
    assert ("carry_companion" in coverage) is carried
    assert "companion" not in parts["profile"]  # asked once per question


def test_buyers_never_reach_the_broker_step(monkeypatch):
    parts = components({}, [], monkeypatch)
    parts["audience"] = "buyer"
    assert asyncio.run(run._broker_companion_turn("q", parts, {}, {}, 0)) is None


def test_a_mixed_question_sends_only_its_market_part_to_the_planner(monkeypatch):
    reply = {"also_market": True, "market_question": "What are 2 bedroom prices in Dubai Marina?", "answer": "Lead 1 fits."}
    parts, asked = components(reply, [], monkeypatch), []

    async def planner(question, *_, **__):
        asked.append(question)
        raise LookupError  # the market answer itself is covered elsewhere

    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", planner)
    with pytest.raises(LookupError):
        asyncio.run(run._prepare_acot_turn("What are 2 bedroom prices in Dubai Marina, and which of my leads fit?", parts))
    assert asked == ["What are 2 bedroom prices in Dubai Marina?"]


def test_the_answer_check_never_sees_internal_lead_ids(monkeypatch):
    _, payloads, _, _ = ask(monkeypatch, {"verdict": "PASS"})
    assert "leadId" not in json.dumps(payloads[0]["evidence"]["broker_crm"])


def test_a_retry_still_has_the_leads_and_sub_turns_do_not_ask_twice(monkeypatch):
    parts, seen = components({"also_market": True, "answer": "Lead 1 fits."}, [], monkeypatch), []

    async def inner(question, parts, *, coverage_context, **_):
        await run._broker_companion_turn(question, parts, coverage_context, {}, 0)
        seen.append("companion" in parts["profile"])
        return run._fast_answer(question, "Market answer.")

    monkeypatch.setattr(run, "_prepare_acot_turn_inner", inner)
    for _ in range(2):
        prepared = asyncio.run(run._prepare_acot_turn("q", parts))
        assert "Lead 1 fits." in prepared["companion_suffix"]
    assert seen == [False, False]


def test_a_failed_broker_step_leaves_market_questions_working(monkeypatch):
    parts = components({}, [], monkeypatch)

    async def broken(*_, **__):
        raise RuntimeError("model down")

    monkeypatch.setattr(parts["rag_chain"].llm, "generate", broken)
    assert asyncio.run(run._broker_companion_turn("q", parts, {}, {}, 0)) is None


def test_a_mixed_fallback_says_the_leads_part_is_missing(monkeypatch):
    asked = []

    async def failed(question, components, memory, language, **_):
        part = {"broker_companion": {"alsoMarket": True, "marketQuestion": "2 bed prices in Dubai Marina?", "answer": "x"}}
        return part, None, {"conversation_memory": memory}, {"verdict": "FAIL", "stage": "data_retrieval"}

    async def rescue(question, *_, **__):
        asked.append(question)
        return run._fast_answer(question, "AED 2.6M."), "AED 2.6M.", {"verdict": "PASS"}

    monkeypatch.setattr(run, "_review_and_repair", failed)
    monkeypatch.setattr(run, "_dld_query_rescue", rescue)
    _, response = asyncio.run(run._validated_chat_turn("2 bed prices in Dubai Marina, and which leads fit?",
                                                       components({}, [], monkeypatch), "en"))
    assert asked == ["2 bed prices in Dubai Marina?"]
    assert response["answer"].startswith("AED 2.6M.") and "part about your leads" in response["answer"]


def test_a_lead_question_is_answered_while_a_market_question_is_pending(monkeypatch):
    calls = []
    parts = components({"market": False, "source": "crm", "answer": CRM_ANSWER}, calls, monkeypatch)
    parts["conversation_memory"].set_dialogue_state({"action": "clarify", "pending_action": "sales_list"})
    prepared = asyncio.run(run._prepare_acot_turn(QUESTION, parts))
    assert prepared["broker_companion"]["source"] == "crm" and calls == []


def test_the_brokers_leads_are_not_saved_with_the_session(monkeypatch):
    from app.listings import session_store

    saved = []
    monkeypatch.setattr(session_store, "enabled", lambda: True)
    monkeypatch.setattr(session_store, "_ensure_table", lambda: None)
    monkeypatch.setattr(session_store, "execute", lambda sql, values: saved.append(values))
    profile = {"goal": "invest", "companion": {"kind": "companion", "crm": {"leads": LEADS}}}
    session_store.save("s1", [], profile)
    assert json.loads(saved[0][2]) == {"goal": "invest"}
    assert "companion" in profile  # this question's retry still needs it
