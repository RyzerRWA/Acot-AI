import asyncio
import json

import pytest

import run
from app.answers import net_income_comparison as comparison
from app.memory.conversation_memory import ConversationMemory


QUESTION = "Rank Arjan and JVC for net income on a 900k studio. Which building-level costs could reverse your ranking?"


@pytest.fixture
def area_names(monkeypatch):
    from app.answers import area_comparison

    monkeypatch.setattr(area_comparison, "_names", {
        "arjan": "ARJAN", "jumeirah village circle": "JUMEIRAH VILLAGE CIRCLE",
    })


def row(rent, matches=2):
    return {"sales": matches, "latest_sale": None, "rents": 15 * matches,
            "latest_rent": None, "matched_projects": matches, "rent": rent, "charge_entries": 0}


@pytest.mark.parametrize("pre_resolved", [True, False])
def test_budgeted_net_income_uses_matched_records_and_no_model(monkeypatch, area_names, pre_resolved):
    # The financial executor is model-free. A raw message may use one semantic
    # planning call; an already-resolved request must use none.
    decision = {
        "route": "delegate", "requested_action": "area_comparison",
        "requested_metric": "net_income", "information_source": "market",
        "subject": "area", "task_relation": "new", "beds": 0,
        "budget_aed": 900000, "home_type": "apartment",
        "entities": [{"kind": "area", "role": "target", "name": name}
                     for name in ("Arjan", "JVC")],
        "constraints": [], "secondary_actions": [], "actions": [],
    }
    planning_calls = []
    def wrong(*args, **kwargs):
        pytest.fail("Net-income execution must bypass area averages and answer-generation model calls")

    class Client:
        generate = wrong

        async def generate_structured(self, prompt, schema):
            assert "Resolve the latest ACOT message" in prompt
            planning_calls.append(prompt)
            return json.dumps(decision)

    calls = []

    def evidence(area, beds, low, high):
        calls.append((area, beds, low, high))
        return row(58_750) if area == "Arjan" else row(55_000, matches=10)

    monkeypatch.setattr(comparison, "_evidence", evidence)
    monkeypatch.setattr(run, "build_area_comparison", wrong)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(Client())
    result = asyncio.run(run._prepare_acot_turn(
        QUESTION, components, semantic_decision=decision if pre_resolved else None,
    ))
    assert len(planning_calls) == (0 if pre_resolved else 1)

    assert calls == [("Arjan", 0, 850_000, 950_000), ("Jumeirah Village Circle", 0, 850_000, 950_000)]
    assert result["question_type"] == "general"  # API also skips the paid analysis pass.
    answer = result["fast_answer"]
    assert "Arjan leads the matched sample on gross rent by AED 3,750" in answer
    assert "costs exceeded Jumeirah Village Circle’s by more than AED 3,750" in answer
    assert "matched sample is small in Arjan" in answer
    assert "net-income ranking needs verified building costs" in answer


def test_hard_cap_and_missing_matches_do_not_trigger_area_ranking(monkeypatch, area_names):
    def evidence(area, beds, low, high):
        assert (beds, low, high) == (1, 850_000, 900_000)
        return row(None, matches=0) if area == "Arjan" else row(72_000)

    monkeypatch.setattr(comparison, "_evidence", evidence)
    answer = comparison.answer_net_income_comparison("JVC vs Arjan for net yield on a 1-bed under AED 900,000")
    assert "Unavailable" in answer
    assert "cannot establish a rent lead or a break-even amount" in answer
    assert "leads the matched sample" not in answer


def test_regular_area_comparison_does_not_enter_net_income_path(monkeypatch):
    def wrong(*args, **kwargs):
        pytest.fail("The net-income path must not look up a standard area comparison")

    monkeypatch.setattr(comparison, "parse_area_comparison", wrong)
    assert comparison.answer_net_income_comparison("Compare Arjan and JVC for families") is None


@pytest.mark.parametrize("lookup_fails", [False, True])
def test_resolved_net_income_does_not_fall_back_to_area_averages(monkeypatch, area_names, lookup_fails):
    def wrong(*args, **kwargs):
        pytest.fail("An incomplete or unavailable net-income cohort must not use area averages")

    def missing(*args, **kwargs):
        if lookup_fails:
            raise RuntimeError("Test lookup failure")
        return None

    monkeypatch.setattr(run, "build_area_comparison", wrong)
    monkeypatch.setattr(comparison, "answer_net_income_comparison", missing)
    decision = {
        "route": "delegate", "requested_action": "area_comparison", "requested_metric": "net_income",
        "information_source": "market", "entities": [
            {"kind": "area", "role": "target", "name": "Arjan"},
            {"kind": "area", "role": "target", "name": "JVC"},
        ],
    }
    turn = asyncio.run(run._execute_plan_action(
        QUESTION, {"conversation_memory": None}, decision,
    ))
    assert turn["advice_kind"] == "net_income_comparison"
    assert turn["use_fast"]
    if lookup_fails:
        assert turn["timing_ms"]["evidence_lookup_error"] is True
        assert "couldn’t load" in turn["fast_answer"]
    else:
        assert "Area-wide averages cannot" in turn["fast_answer"]
