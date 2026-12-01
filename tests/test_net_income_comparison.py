import asyncio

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


def test_budgeted_net_income_uses_matched_records_and_no_model(monkeypatch, area_names):
    def wrong(*args, **kwargs):
        pytest.fail("Net-income comparison must bypass area averages and model calls")

    class Client:
        generate = wrong

    calls = []

    def evidence(area, beds, low, high):
        calls.append((area, beds, low, high))
        return row(58_750) if area == "Arjan" else row(55_000, matches=10)

    monkeypatch.setattr(comparison, "_evidence", evidence)
    monkeypatch.setattr(run, "build_area_comparison", wrong)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(Client())
    result = asyncio.run(run._prepare_acot_turn(QUESTION, components))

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
