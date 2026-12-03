import asyncio
import json
from types import SimpleNamespace

import pytest

import run
from app.answers.conversation_recall import acknowledge_statement, render_recall, statement_evidence
from app.answers.turn_resolve import resolve_contextual_turn
from app.memory.conversation_memory import ConversationMemory


def test_recall_uses_only_whitelisted_buyer_spans_and_distinguishes_filters():
    memory = SimpleNamespace(buyer_brief=None, turns=[
        {"user_question": "Show homes under AED 900,000", "information_source": "market",
         "answer": "You bought Tower C for AED 900,000."},
        {"user_question": "I prefer a south-facing balcony."},
    ])
    plan = {"recall_fields": ["budget", "commitments", "preferences"], "recall_evidence": [
        {"field": "commitments", "turn": 1, "quote": "You bought Tower C"},
        {"field": "commitments", "turn": 1, "quote": "Show homes under AED 900,000"},
        {"field": "budget", "turn": 1, "quote": "under AED 900,000"},
        {"field": "preferences", "turn": 2, "quote": "I prefer a south-facing balcony."},
        {"field": "budget", "turn": 3, "quote": "My personal budget is AED 777,000"},
    ]}
    reply = render_recall(memory, plan)
    assert "no explicit property commitment" in reply
    assert "haven't stated a personal spending limit" in reply
    assert "search filter" in reply and "900,000" in reply and "south-facing balcony" in reply
    assert "Tower C" not in reply and "777,000" not in reply


@pytest.mark.parametrize("question", [
    "Can you read my own choices back to me?",
    "What maximum amount did I give you for myself, and what did I agree to?",
    "Which things did I actually commit to earlier?",
    "मेरी अपनी सीमा और फैसला क्या था?",
])
def test_semantic_source_prevents_market_fallthrough(monkeypatch, question):
    async def model(_prompt):
        return json.dumps({"route": "delegate", "information_source": "conversation", "task_relation": "review",
                           "recall_fields": ["budget", "commitments"], "recall_evidence": []})

    def reject(*_args, **_kwargs):
        pytest.fail("A conversation-only turn must not use market data")

    monkeypatch.setattr(run, "_llm_generate_from", lambda *_args: model)
    monkeypatch.setattr(run, "_route_market_turn", reject)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", reject)
    memory = ConversationMemory(None)
    memory.turns.append({"user_question": "Show recent sales in Dubai Marina."})
    memory.set_dialogue_state({"action": "sales_list", "place": "Dubai Marina"})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    prepared = asyncio.run(run._prepare_acot_turn(question, components))
    assert prepared["advice_kind"] == "recall"
    assert "personal spending limit" in prepared["fast_answer"]
    assert not prepared["structured_summary"]["projects"]
    response = run._finalize_acot_turn(prepared, prepared["fast_answer"], prepared["ask_started"])
    assert not response["data"].get("transactions")


def test_mixed_decision_preserves_explicit_market_action():
    async def model(_):
        return '{"route":"area_sales","information_source":"both","task_relation":"switch","recall_fields":["budget"]}'

    result = asyncio.run(resolve_contextual_turn("Recall my budget and show recorded sales in Remraam.", None, model))
    assert result["route"] == "area_sales" and result["recall_fields"] == ["budget"]


def test_buyer_statement_uses_latest_quotes_and_cannot_claim_a_completed_purchase():
    question = "I intend to make an offer on apartment 806, but I have signed nothing."
    decision = {"recall_evidence": [
        {"field": "commitments", "turn": 0, "quote": question},
        {"field": "commitments", "turn": 0, "quote": "I completed the purchase"},
        {"field": "budget", "turn": 1, "quote": "AED 900,000"},
    ]}
    evidence = statement_evidence(question, decision)
    answer = acknowledge_statement(evidence)
    assert question in answer
    assert "completed the purchase" not in answer and "900,000" not in answer
    memory = SimpleNamespace(turns=[{"user_question": question, "buyer_statements": evidence}])
    assert question in render_recall(memory, {"recall_fields": ["commitments"]})


def test_mixed_sales_use_new_area_and_explicit_limit_without_previous_availability(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "availability", "place": "Discovery Gardens", "beds": 0, "budget_aed": 545_000})
    monkeypatch.setattr("app.retrieval.propai_catalog.exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(run, "_execute_sales_from_state", lambda _, obj: obj.get_dialogue_state())
    question = "Repeat my preference and show six one-bedroom sales in Motor City."
    state = run._execute_contextual_market(question, memory, {
        "route": "area_sales", "information_source": "both", "task_relation": "switch",
        "place": "Motor City", "beds": None, "record_limit": 6,
    })
    assert state["action"] == "sales_list"
    assert state["place"] == "Motor City" and state["beds"] == 1 and state["limit"] == 6
    assert state["budget_aed"] is None


@pytest.mark.parametrize("route, expected", [("delegate", "clarify"), ("brief_edit", "brief_edit")])
def test_conversation_only_update_stays_off_market_without_saved_brief(route, expected):
    async def model(_):
        return json.dumps({"route": route, "information_source": "conversation", "task_relation": "continue"})

    result = asyncio.run(resolve_contextual_turn("Revise the criteria I've been giving you.", None, model))
    assert result["route"] == expected
