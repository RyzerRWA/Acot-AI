import asyncio

import pytest

from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog
from app.retrieval.place_lock import (
    contains_place_sql,
    drop_numbered_siblings,
    is_numbered_sibling,
    sales_place_sql,
)
from run import _prepare_acot_turn
from run import _inherit_place_for_home_browse, _transaction_turn
from app.answers.intent_route import is_incomplete_home_browse


def test_numbered_siblings_are_distinct_places():
    assert is_numbered_sibling("Arabian Ranches", "Arabian Ranches 2")
    assert is_numbered_sibling("Arabian Ranches", "Arabian Ranches 3")
    assert is_numbered_sibling("Arabian Ranches", "Arabian Ranches III")
    assert not is_numbered_sibling("Arabian Ranches", "Arabian Ranches")
    assert not is_numbered_sibling("Arabian Ranches 3", "Arabian Ranches")
    assert not is_numbered_sibling("Arabian Ranches", "Dubai Hills Estate")


def test_drop_numbered_siblings_keeps_the_asked_place():
    rows = [
        {"name": "Alma", "community": "Arabian Ranches"},
        {"name": "Anya", "community": "Arabian Ranches 3"},
        {"name": "Spring", "community": "Arabian Ranches 3"},
    ]
    kept = drop_numbered_siblings(rows, ["Arabian Ranches"])
    assert [row["name"] for row in kept] == ["Alma"]


def test_contains_place_sql_excludes_numbered_suffix():
    sql, params = contains_place_sql(["master_project"], ["Arabian Ranches"])
    assert "ILIKE" in sql
    assert "not" in sql.lower()
    assert any("ARABIAN RANCHES" in str(item).upper() for group in params for item in group)
    assert any("3" in str(item) or "[0-9]" in str(item) for group in params for item in group)


def test_sales_place_sql_requires_master_lock():
    sql, params = sales_place_sql(["Arabian Ranches"], ["WADI AL SAFA 6"])
    assert "master_project_prop_ai" in sql
    assert params[0] == ["ARABIAN RANCHES"]
    assert "WADI AL SAFA 6" in params[1]
    assert params[2] == ["ARABIAN RANCHES"]


def test_catalog_area_uses_full_indexed_label(monkeypatch):
    def fetch(sql, params):
        assert "norm = any" in sql
        assert params[0] == ["DUBAIMARITIMECITY"]
        return [{"label": "DUBAI MARITIME CITY", "level": "master"}]

    monkeypatch.setattr(catalog, "fetch", fetch)
    assert catalog.exact_catalog_area("Maritime City") == ("Dubai Maritime City", "master")
    assert catalog.exact_catalog_area("Dubai") is None


@pytest.mark.parametrize(("question", "keeps_filters"), [
    ("Tell me about Maritime City", False),
    ("Show me project in Maritime City", False),
    ("Show me Maritime City projects", False),
    ("What about Maritime City instead?", True),
    ("Switch to Maritime City", True),
    ("Maritime City", True),
])
def test_explicit_area_switch_replaces_jvc_with_exact_catalog_scope(monkeypatch, question, keeps_filters):
    place = "Dubai Maritime City"
    memory = ConversationMemory(None)
    memory.set_dialogue_state({
        "action": "search", "place": "Jumeirah Village Circle", "catalog_place_level": "master",
        "beds": 1, "budget_aed": 2_000_000, "exclude_names": ["Old JVC Card"],
    })
    memory.active_candidates = [{"name": "Old JVC Card", "community": "Jumeirah Village Circle"}]
    memory.active_entities["project"] = "Old JVC Card"
    memory.last_sale_projects = [{"name": "Old JVC Transaction"}]
    memory.pending_place_choice = "Jumeirah Village Circle"
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    calls = []

    def browse(filters, **kwargs):
        calls.append((filters, kwargs.get("skip_names")))
        return [{"name": "Maritime Example", "community": place}], 1, None

    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (place, "master") if name == "Maritime City" else None)
    monkeypatch.setattr(catalog, "developers_in_question", lambda _: [])
    monkeypatch.setattr(catalog, "latest_sale_record", lambda _: None)
    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    result = asyncio.run(_prepare_acot_turn(question, components))
    filters = {"communities": [place], "catalog_place_level": "master"}
    if keeps_filters:
        filters.update(bedrooms=1, max_price=2_000_000)
    if question.startswith("Tell me about"):
        assert calls == []
        assert result["retrieval_result"]["community_name"] == place
        assert place in result["fast_answer"] and "Jumeirah Village Circle" not in result["fast_answer"]
    else:
        assert calls == [(filters, None)]
        assert result["structured_summary"]["projects"][0]["community"] == place
    assert memory.get_dialogue_state()["place"] == place
    assert not memory.active_candidates and not memory.last_sale_projects
    assert memory.active_entities["project"] is None and memory.pending_place_choice is None


@pytest.mark.parametrize("explicit", [False, True])
def test_browsing_after_maritime_city_keeps_the_area(monkeypatch, explicit):
    place = "Dubai Maritime City"
    memory = ConversationMemory(llm_client=None)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    filters_seen = []

    def browse(filters, **kwargs):
        filters_seen.append(filters)
        return [{"name": "Maritime Test Project", "community": place}], 1, None

    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (place, "master") if name == place else None)
    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    first = asyncio.run(_prepare_acot_turn(place, components))
    assert "browse projects" in first["fast_answer"] and place in first["fast_answer"]
    if explicit:
        direct = asyncio.run(_prepare_acot_turn(f"show me the projects in {place}", components))
        assert direct["structured_summary"]["catalog_place"] == place
    followup = asyncio.run(_prepare_acot_turn("browsing projects", components))
    assert followup["structured_summary"]["projects"][0]["community"] == place
    assert filters_seen == [{"communities": [place], "catalog_place_level": "master"}] * (2 if explicit else 1)


def test_switched_area_stays_active_for_sales_even_without_projects(monkeypatch):
    place = "Dubai Maritime City"
    memory = ConversationMemory(llm_client=None)
    memory.set_dialogue_state({"action": "search", "place": "Jumeirah Village Circle", "beds": 1})
    memory.active_candidates = [{"name": "Old JVC Card", "entity_type": "project"}]
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    sales_filters = []

    def recent_sales(**kwargs):
        sales_filters.append(kwargs)
        return {"sales": [], "total": 0}

    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (place, "master") if name == place else None)
    monkeypatch.setattr(catalog, "browse_projects_near_budget", lambda *args, **kwargs: ([], 0, None))
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    monkeypatch.setattr(catalog, "latest_sales", recent_sales)
    projects = asyncio.run(_prepare_acot_turn(f"Now show me projects in {place} instead.", components))
    assert place in projects["fast_answer"]
    assert memory.get_dialogue_state()["place"] == place
    asyncio.run(_prepare_acot_turn("What about recent sales there?", components))
    assert len(sales_filters) == 1
    assert sales_filters[0]["place"] == place
    assert sales_filters[0]["catalog_place_level"] == "master"
    assert sales_filters[0]["bedrooms"] is None


@pytest.mark.parametrize("question", [
    "show me transaction details for this properties",
    "show me transaction details for these properties",
    "show me recent sales for those projects",
    "show me the sale history of these apartments",
])
def test_property_transaction_followup_preserves_action_and_current_cards(monkeypatch, question):
    memory = ConversationMemory(llm_client=None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Maritime City", "catalog_place_level": "master"})
    memory.active_candidates = [
        {"name": "Chelsea Residences by Damac", "community": "Dubai Maritime City", "entity_type": "project"},
        {"name": "Liv Maritime", "community": "Dubai Maritime City", "entity_type": "project"},
    ]
    memory.turns = [{"user_question": "Show me projects in JVC", "candidate_names": ["Oxford Cove"]}]
    calls = []

    def recent_sales(names, **kwargs):
        calls.append(names)
        return {"sales": [{"project": names[0], "date": "2026-11-25", "price": 2500000}], "count": 1}

    monkeypatch.setattr(catalog, "recent_sales", recent_sales)
    monkeypatch.setattr(catalog, "place_named", lambda text: None)
    monkeypatch.setattr(catalog, "project_named_in_question", lambda text: None)
    monkeypatch.setattr(catalog, "resolve_dubai_place", lambda text: None)
    assert not is_incomplete_home_browse(question)
    assert _inherit_place_for_home_browse(question, memory) == question
    turn = _transaction_turn(question, memory)
    assert calls == [["Chelsea Residences by Damac", "Liv Maritime"]]
    assert turn["structured_summary"]["transactions"][0]["project"] == "Chelsea Residences by Damac"
    assert not turn["structured_summary"]["projects"]
    calls.clear()
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda text: None)
    prepared = asyncio.run(_prepare_acot_turn(question, components))
    assert prepared["structured_summary"]["transactions"]
    assert not prepared["structured_summary"]["projects"]
    assert calls == [["Chelsea Residences by Damac", "Liv Maritime"]]
