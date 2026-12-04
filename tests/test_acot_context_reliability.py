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


def test_guarantee_verification_does_not_discard_computable_exit_value():
    question = ("A brochure claims 12% annual appreciation on AED 900k for four years. "
                "What is the implied exit value and is the guarantee credible?")
    claim = {"requested_action": "market_evidence", "route": "market_evidence",
             "requested_metric": "source_verification", "quote": "is the guarantee credible"}
    decision = {"requested_action": "calculate", "route": "delegate",
                "requested_metric": "exit_value", "actions": [claim]}
    assert router.single_action_decision(decision, [claim], question=question)["requested_action"] == "calculate"
    independent = {**claim, "quote": "verify the published sale record", "place": "Business Bay"}
    assert router.single_action_decision(
        {**decision, "actions": [independent]}, [independent], question=question,
    )["requested_action"] == "market_evidence"


def test_chart_keeps_existing_duplicate_list_elimination():
    quote = "chart those sales"
    decision = {"requested_action": "sales_list", "actions": [
        {"requested_action": "sales_list", "quote": quote, "route": "delegate"},
        {"requested_action": "chart", "quote": quote, "route": "delegate", "task_relation": "continue"},
    ]}
    assert router.single_action_decision(decision, router.requested_actions(quote, decision))["requested_action"] == "chart"


def test_shown_comparison_and_dependent_recommendation_use_one_action():
    first = {"requested_action": "project_comparison", "subject": "shown_projects",
             "quote": "Put my options side by side", "route": "delegate"}
    second = {"requested_action": "recommend", "subject": "shown_projects",
              "quote": "which would you pick", "route": "delegate"}
    decision = {"requested_action": "recommend", "subject": "shown_projects", "actions": [first, second]}
    merged = router.coalesce_shown_comparison(decision, [first, second])
    assert merged["requested_action"] == "project_comparison"
    assert merged["subject"] == "shown_projects" and merged["actions"] == []
    assert "quote" not in merged and len(decision["actions"]) == 2


@pytest.mark.parametrize("different_scope", [
    {"subject": "area", "place": "Business Bay"},
    {"requested_metric": "net_yield"},
    {"beds": 0},
    {"ready": False},
    {"constraints": [{"field": "budget_aed", "operation": "lt", "value": "1000000"}]},
    {"qualifiers": ["lowest ongoing costs"]},
    {"requested_action": "sales_list"},
])
def test_shown_comparison_preserves_independent_requests(different_scope):
    compare = {"requested_action": "project_comparison", "subject": "shown_projects"}
    other = {"requested_action": "recommend", "subject": "shown_projects", **different_scope}
    assert router.coalesce_shown_comparison({}, [compare, other]) is None


def test_current_shown_comparison_can_reference_the_intervening_sales_turn(monkeypatch):
    import run
    from app.answers import recommend

    cards = [{"name": "First Tower"}, {"name": "Second Tower"}]
    memory = SimpleNamespace(active_candidates=cards, get_dialogue_state=lambda: {"action": "sales_list"})
    calls = []

    def rank(rows, **options):
        calls.append(rows)
        return {"ranked": [], "winner": rows[0]}

    monkeypatch.setattr(recommend, "rank_projects", rank)
    monkeypatch.setattr(recommend, "format_compare_table", lambda rows, ranked: "Compared both displayed options.")
    compare = "After those transactions, how do the original options stack up"
    pick = "Which would you choose"
    question = f"{compare}? {pick}?"
    shown = {"subject": "shown_projects", "route": "delegate"}
    plan = {**shown, "requested_action": "project_comparison", "actions": [
        {**shown, "requested_action": "project_comparison", "quote": compare},
        {**shown, "requested_action": "recommend", "quote": pick},
    ]}
    components = {"conversation_memory": memory, "hybrid_retriever": None, "context_builder": None,
                  "investment_analyzer": None, "rag_chain": None}
    result = asyncio.run(run._prepare_acot_turn(question, components, semantic_decision=plan))
    assert result["question_type"] == "comparison"
    assert result["structured_summary"]["projects"] == cards
    assert calls == [cards]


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
