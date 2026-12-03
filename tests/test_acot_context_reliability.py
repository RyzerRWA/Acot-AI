"""Regression tests for the contextual reliability patch. Run in the ACOT repository."""
from datetime import date
from types import SimpleNamespace
import asyncio

import pytest
from app.answers import turn_resolve as router
from app.memory.dialogue_state import patch_dialogue_state


def memory(place="Jumeirah Village Circle", level="master"):
    return SimpleNamespace(get_dialogue_state=lambda: {
        "action": "sales_list", "place": place, "catalog_place_level": level, "limit": 8,
    })


@pytest.mark.parametrize("action,quote", [
    ("calendar_date", "what is today's date"),
    ("sales_count", "how many apartments sold"),
    ("sales_stat", "what is the median price"),
    ("search", "show me the projects"),
])
def test_single_grounded_action_is_authoritative(action, quote):
    decision = {"requested_action": "sales_list", "route": "area_sales",
                "actions": [{"requested_action": action, "quote": quote, "route": "delegate"}]}
    actions = router.requested_actions(quote, decision)
    selected = router.single_action_decision(decision, actions)
    assert selected["requested_action"] == action
    assert selected["actions"] == []
    assert decision["requested_action"] == "sales_list"


def test_partially_grounded_nonchart_compound_is_not_silently_promoted():
    decision = {"requested_action": "calendar_date", "actions": [
        {"requested_action": "calendar_date", "quote": "today's date"},
        {"requested_action": "sales_count", "quote": "not present in the request"},
    ]}
    actions = router.requested_actions("today's date", decision)
    assert router.single_action_decision(decision, actions) == decision


def test_record_age_does_not_replace_the_record_with_a_calendar_answer():
    decision = {"route": "delegate", "requested_action": "data_freshness",
                "requested_metric": "latest_sale_record", "place": "Remraam", "ready": True}
    age = {"route": "delegate", "requested_action": "calendar_date", "quote": "How old is that transaction"}
    result = router.single_action_decision({**decision, "actions": [age]}, [age])
    assert result == {**decision, "actions": []}
    independent_date = {**age, "quote": "What is the date in Dubai today"}
    result = router.single_action_decision({**decision, "actions": [independent_date]}, [independent_date])
    assert result["requested_action"] == "calendar_date"


def test_chart_keeps_existing_duplicate_list_elimination():
    quote = "chart those sales"
    decision = {"requested_action": "sales_list", "actions": [
        {"requested_action": "sales_list", "quote": quote, "route": "delegate"},
        {"requested_action": "chart", "quote": quote, "route": "delegate", "task_relation": "continue"},
    ]}
    assert router.single_action_decision(decision, router.requested_actions(quote, decision))["requested_action"] == "chart"


@pytest.mark.parametrize("relation", ["continue", "switch"])
def test_sale_freshness_inherits_only_verified_location(relation):
    decision = {"requested_action": "data_freshness", "requested_metric": "latest_sale_date",
                "task_relation": relation, "place": None, "project": None}
    resolved = router.contextual_freshness_decision(decision, memory())
    assert resolved["place"] == "Jumeirah Village Circle"
    assert resolved["requested_action"] == "data_freshness"
    assert "limit" not in resolved
    assert decision["place"] is None


@pytest.mark.parametrize("edit", [
    {"task_relation": "new"}, {"place": "Dubai"}, {"project": "Named Project"},
    {"subject": "shown_projects"}, {"requested_metric": "ingestion_date"},
    {"requested_action": "calendar_date"},
])
def test_freshness_does_not_override_explicit_or_unrelated_scope(edit):
    decision = {"requested_action": "data_freshness", "requested_metric": "latest_sale_date",
                "task_relation": "continue", "place": None, "project": None, **edit}
    assert router.contextual_freshness_decision(decision, memory()) == decision


def test_unverified_location_not_inherited():
    decision = {"requested_action": "data_freshness", "requested_metric": "latest_sale_date", "task_relation": "continue"}
    assert router.contextual_freshness_decision(decision, memory(level=None)) == decision


def test_preference_updates_and_explicit_clearing():
    state = patch_dialogue_state({"action": "search", "place": "Mudon"}, {
        "preferred_beds": 2, "search_preferences": {"budget_aed": "2900000"},
    })
    assert state["preferred_beds"] == 2
    assert state["beds"] is None
    assert state["search_preferences"] == {"budget_aed": "2900000"}
    cleared = patch_dialogue_state(state, {"preferred_beds": None, "search_preferences": None})
    assert cleared["preferred_beds"] is None
    assert cleared["search_preferences"] == {}
    assert cleared["place"] == "Mudon"


def test_actual_executor_scoped_latest_sale(monkeypatch):
    import run as acot_run
    from app.retrieval import propai_catalog as catalog

    calls = []
    monkeypatch.setattr(router, "market_today", lambda: date(2026, 12, 3))
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda p: (p, "master"))
    def latest(**filters):
        calls.append(filters)
        return {"sales": [{"date": "2026-11-30"}]}
    monkeypatch.setattr(catalog, "latest_sales", latest)
    def no_global(*args, **kwargs):
        pytest.fail("Scoped request must not query Dubai-wide data")
    monkeypatch.setattr(acot_run, "_data_freshness_turn", no_global)
    monkeypatch.setattr(acot_run, "record_evidence", lambda *args: None)
    decision = {"requested_action": "data_freshness", "requested_metric": "latest_sale_date",
                "task_relation": "continue", "place": None, "project": None}
    result = asyncio.run(acot_run._execute_plan_action("How recent are those sales?", {"conversation_memory": memory()}, decision))
    assert calls == [{"place": "Jumeirah Village Circle", "catalog_place_level": "master", "limit": 1}]
    assert result["action_status"] == "verified"
    assert result["structured_summary"]["data_freshness"]["latest_sale_date"] == "2026-11-30"
    assert "3 calendar days" in result["fast_answer"]
    assert "not the data ingestion date" in result["fast_answer"]
