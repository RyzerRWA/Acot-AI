"""Buyer constraints must survive catalogue execution without leaking to a new task."""
import asyncio

import pytest

import run
from app.answers import intent_turns
from app.memory.conversation_memory import ConversationMemory
from app.memory.dialogue_state import normalize_dialogue_state
from app.retrieval import propai_catalog


@pytest.mark.parametrize("value", [False, "false", "off-plan"])
def test_explicit_offplan_scope_only(value):
    assert intent_turns.catalog_preferences({"ready": False}) == (False, {})
    decision = {"constraints": [{"field": "ready", "operation": "set", "value": value}]}
    assert intent_turns.catalog_preferences(decision) == (True, {})


def test_refinement_and_independent_search():
    prefs = {"waterfront": "required", "metro": "preferred"}
    state = normalize_dialogue_state({"action": "search", "offplan_only": True, "search_preferences": prefs})
    resolve = intent_turns.catalog_preferences
    assert resolve({"task_relation": "continue"}, state) == (True, prefs)
    assert resolve({"task_relation": "new"}, state) == (False, {})
    assert resolve({"task_relation": "continue", "scope": "fresh"}, state) == (False, {})
    assert resolve({"task_relation": "continue", "ready": True, "metro_walk": False}, state) == (
        False, {"waterfront": "required"})
    assert state["search_preferences"] == prefs


def test_waterfront_has_project_proof_before_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(propai_catalog, "fetch", lambda sql, args: calls.append((sql, args)) or [])
    propai_catalog.agent_projects({"offplan_only": True, "waterfront": "required"})
    sql, params = calls[0]
    assert "rag.chunks" in sql and "using (location_key)" in sql
    assert "p.usage = 'Residential'" in sql and "end_date >= current_date" in sql
    assert "status_group" in sql and list(propai_catalog._OFF_PLAN_STATUSES) in params
    calls.clear()
    propai_catalog.agent_projects({"waterfront": "preferred"})
    assert "rag.chunks" not in calls[0][0]


@pytest.mark.parametrize("action,transport", [
    ("market_evidence", {"metro_walk": True, "metric": "accessibility_route"}),
    ("recommend", {"qualifiers": ["near the metro"]}),
    ("recommend", {"constraints": [{"field": "feature", "operation": "prefer", "value": "metro proximity"}]}),
])
def test_budgeted_metro_shortlist(monkeypatch, action, transport):
    def pool(filters, **kwargs):
        assert filters["metro"] in {"required", "preferred"}
        assert filters["max_price"] == 950000
        return [
            dict(name=name, community=area, price=price, price_kind="recent_sale",
                 sale_evidence_scoped=True, sales_count=7, key=name, id=name,
                 metro_station={"km": 0.3, "station": "Station A"})
            for name, area, price in [("Too high", "West", 960000), ("First", "East", 950000),
                                      ("Duplicate", "East", 900000), ("Second", "South", 830000)]
        ], []

    monkeypatch.setattr(intent_turns, "_recommend_pool", pool)
    memory = ConversationMemory()
    plan = dict(requested_action=action, subject="area", kind="community_shortlist",
                place="Dubai", task_relation="new", budget_aed=950000, **transport)
    turn = asyncio.run(run._execute_plan_action(
        "Where could I buy near a station for AED 950,000?", {"conversation_memory": memory}, plan))
    assert [r["key"] for r in turn["structured_summary"]["projects"]] == ["First", "Second"]
    assert "straight-line" in turn["fast_answer"] and "0.3 km" in turn["fast_answer"]
    assert memory.get_dialogue_state()["last_result"]["communities"] == ["East", "South"]


def test_family_workplace_is_preference_only(monkeypatch):
    from app.answers import area_comparison
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: ["MOTOR CITY"])
    captured = {}

    def search(question, memory, **kwargs):
        captured.update(memory.get_dialogue_state())
        return {"fast_answer": "ok"}

    monkeypatch.setattr(run, "_execute_search_from_state", search)
    plan = dict(requested_action="search", subject="area", task_relation="new",
                purpose="family_home", beds=3, budget_aed=2500000, home_type="apartment")
    asyncio.run(run._execute_plan_action("I work in Motor City. Where can my family buy?",
                                        {"conversation_memory": ConversationMemory()}, plan))
    assert captured["place"] == "Dubai"
    assert captured["search_preferences"]["near_area"] == "MOTOR CITY"
    assert captured["budget_aed"] == 2500000 and captured["beds"] == 3


def test_capped_shortlist_footer_contains_only_selected_projects(monkeypatch):
    from app.answers import recommend

    projects = [dict(name=name, key=name, price=900000 + i * 10000, price_kind="recent_sale",
                     sales_count=20 - i, sale_evidence_scoped=True) for i, name in
                enumerate(["Birch", "Cedar", "Oak", "Maple", "Elm"])]
    monkeypatch.setattr(intent_turns, "eligible_shown_projects", lambda q, rows, state: rows)
    rank = recommend.rank_projects
    monkeypatch.setattr(recommend, "rank_projects", lambda rows, **kw: rank(rows, **{**kw, "attach_sales": False}))
    result = run._shortlist_recommend_turn("Shortlist two for me", ConversationMemory(),
                                           project_rows=projects, requested_goal="family", record_limit=2)
    shown = [p["name"] for p in result["structured_summary"]["projects"]]
    assert len(shown) == 2
    for p in projects:
        assert (p["name"] in result["fast_answer"]) == (p["name"] in shown)
