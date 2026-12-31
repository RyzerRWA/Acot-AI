"""Project searches keep the budget as a ceiling, apply a handover year and cover all Dubai when no area is named."""
import asyncio

import pytest

import run
from app.answers.query_rewrite import PRICE_ABOVE
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog


@pytest.mark.parametrize("text, floor", [
    ("within AED 1.8M that hand over in 2027", False), ("AED 1.8M handing-over in 2027", False),
    ("homes over AED 2M", True), ("above 1M that hand over in 2027", True), ("starting at 1M", True),
])
def test_hand_over_is_not_a_price_floor(text, floor):
    assert bool(PRICE_ABOVE.search(text)) is floor
    assert bool(run._PRICE_FLOOR_ASK.search(text)) is floor


@pytest.mark.parametrize("text, years", [
    ("projects that hand over in 2027", {"min": 2027, "max": 2027}), ("that complete in 2027", {"min": 2027, "max": 2027}),
    ("with a 2027 handover", {"min": 2027, "max": 2027}), ("handover date is 2028", {"min": 2028, "max": 2028}),
    ("hand over by 2027", {"max": 2027}), ("hand over in 2027 or 2028", None), ("between 2026 and 2027 handover", None),
    ("remove the ones that hand over in 2027", None), ("sales in 2027", None),
])
def test_handover_year(text, years):
    assert run._handover_bound(text) == years


def test_first_search_uses_the_budget_as_a_maximum_and_the_handover_year(monkeypatch):
    seen = []
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _q: [])
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda payload, **_k: seen.append(payload) or ([], 0, None))
    question = "Show me off-plan 1-bedroom projects within AED 1.8M that hand over in 2027."
    memory = ConversationMemory(None)
    run._set_dialogue_state(memory, {"action": "search", "place": "Dubai", "beds": 1, "budget_aed": 1_800_000,
                                     "source_question": question}, replace=True)
    run._execute_search_from_state(question, memory)
    assert seen[0]["max_price"] == 1_800_000 and "min_price" not in seen[0]
    assert seen[0]["handover_year_min"] == seen[0]["handover_year_max"] == 2027


@pytest.mark.parametrize("areas, place", [([], "Dubai"), (["Arjan"], None)])
def test_linked_search_covers_dubai_only_when_no_area_is_named(monkeypatch, areas, place):
    from app.answers import area_comparison

    calls = []

    async def execute(question, components, item, **_kwargs):
        calls.append(item)
        return run._fast_answer(question, "None found.", projects=[], question_type="search")

    monkeypatch.setattr(area_comparison, "areas_in", lambda _q: areas)
    monkeypatch.setattr(run, "_execute_plan_action", execute)
    q1, q2 = "Name three ready projects", "compare their price"
    base = {"route": "delegate", "task_relation": "new", "information_source": "market", "place": None}
    asyncio.run(run._execute_compound_plan(f"{q1}, {q2}", {"conversation_memory": ConversationMemory(None)}, [
        {**base, "requested_action": "search", "quote": q1},
        {**base, "requested_action": "project_comparison", "quote": q2, "depends_on": 1},
    ], original_question=f"{q1}, {q2}"))
    assert calls[0]["place"] == place


def test_linked_rent_and_yield_use_the_project_market_comparison(monkeypatch):
    seen = {}

    async def compare(question, memory, decision, *, pending=None, **_kwargs):
        seen.update(decision=decision, pending=pending)
        return run._fast_answer(question, "table")

    monkeypatch.setattr(run, "_scoped_project_market_comparison", compare)
    rows = [{"name": "A", "id": "a"}, {"name": "B", "id": "b"}]
    decision = {"home_type": "any", "requested_metrics": ["median_sale_price", "median_annual_rent", "gross_yield"], "constraints": []}
    turn = asyncio.run(run._compare_search_results("compare", decision, (rows, {"action": "search", "beds": 1})))
    assert turn["fast_answer"] == "table"
    assert seen["pending"]["options"] == rows and seen["decision"]["beds"] == 1


@pytest.mark.parametrize("question, sort", [("projects near that budget", "priciest"), ("projects under 1M near Dubai Marina", "cheapest")])
def test_near_a_budget_shows_the_closest_prices_first(monkeypatch, question, sort):
    seen = []
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _q: [])
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda _p, **k: seen.append(k["sort"]) or ([], 0, None))
    memory = ConversationMemory(None)
    run._set_dialogue_state(memory, {"action": "search", "place": "Dubai", "budget_aed": 1_000_000, "source_question": question}, replace=True)
    run._execute_search_from_state(question, memory)
    assert seen == [sort]
