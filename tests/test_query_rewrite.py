import asyncio

import pytest

import run
from app.answers import turn_resolve
from app.answers.query_rewrite import named_location, rewrite_market_scope
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


def components(memory):
    result = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    result["conversation_memory"] = memory
    return result


@pytest.mark.parametrize(("question", "expected"), [
    ("What sold there recently?", "What sold in Dubai Marina recently?"),
    ("What actually sold there lately?", "What actually sold in Dubai Marina lately?"),
    ("Show me recent sales in there", "Show me recent sales in Dubai Marina"),
    ("Will prices rise in that area next year?", "Will prices rise in Dubai Marina next year?"),
    ("Can you predict?", "Give me a price outlook for Dubai Marina"),
    ("Are there 2-bed options in JVC?", "Are there 2-bed options in JVC?"),
    ("Where will prices rise next year?", "Where will prices rise next year?"),
])
def test_scope_rewrite_works_without_recent_turns(question, expected):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Marina", "beds": 2})
    assert not memory.turns
    assert rewrite_market_scope(question, memory) == expected


@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
def test_recent_sales_followup_switches_from_stale_projects_to_the_area(monkeypatch, chat_judge):
    place = "International City Phase 3"
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": place, "catalog_place_level": "master"})
    memory.active_candidates = [{"name": "Prior Project", "community": place, "entity_type": "project"}]
    calls = []
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (place, "master") if name == place else None)
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": [
        {"project": "Matching Tower", "date": "2026-11-25", "price": 750_000},
    ]})
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    question = "What sold there recently?"
    out = asyncio.run(run.ask_acot(question, components(memory)))
    if chat_judge is not None:
        assert chat_judge == [out["answer"]]
    assert out["question"] == question
    assert out["data"]["transactions"][0]["project"] == "Matching Tower"
    assert not out["data"]["projects"]
    assert "Prior Project" not in out["answer"]
    assert calls[0]["place"] == place and calls[0]["catalog_place_level"] == "master"
    assert calls[0]["months"] == 12


def test_filter_rewrite_keeps_the_full_phase_name():
    assert named_location("Show me 2-beds in International City, Phase 3 under 2m") == "International City, Phase 3"
    assert named_location("Find a 2-bed in Dubai Hills. What must you know about school admission?") == "Dubai Hills"
    assert named_location("What were the sales in International City Phase 3 in October 2026?") == "International City Phase 3"


@pytest.mark.parametrize(("original", "invalid"), [
    ("Show recent studio transactions in International City Phase 3 in August 2026.",
     "Show recent studio transactions in International City in August 2026."),
    ("Show recent studio transactions in JVC in August 2026.",
     "Show recent studio transactions in JVC in the last 12 months."),
    ("Show rentals in JLT under AED 115,000.", "Show sales in JLT under AED 115,000."),
    ("Only recommend ready two-bedroom homes under AED 1.5m.", "Recommend two-bedroom homes under AED 2m."),
    ("Who developed 23 Marina, and where is the tower?", "Who developed Marina Tower?"),
])
def test_invalid_rewrite_keeps_the_original_question(original, invalid):
    from app.answers.query_rewrite import validate_rewrite

    assert validate_rewrite(original, invalid) == original


def test_forecast_followup_preserves_place_and_uses_new_horizon():
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "predict", "place": "Arjan"})
    question = "And what about next month there?"
    assert rewrite_market_scope(question, memory) == "Give me a price outlook for Arjan over the next month"


@pytest.mark.parametrize("chat_judge", [None, "VALID_LIMITATION"], indirect=True)
def test_fresh_filtered_browse_uses_explicit_constraints_and_clears_old_cards(monkeypatch, chat_judge):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "place": "Dubai Marina", "beds": 3, "budget_aed": 4_000_000})
    memory.active_candidates = [{"name": "Old Candidate", "community": "Dubai Marina", "entity_type": "project"}]
    monkeypatch.setattr(catalog, "developers_in_question", lambda text: ["EMAAR"] if "Emaar" in text else [])
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    calls = []
    monkeypatch.setattr(catalog, "browse_projects_near_budget", lambda filters, **kwargs: calls.append(filters) or ([], 0, None))

    async def no_model(*args, **kwargs):
        pytest.fail("A fresh browse with explicit filters should skip the model resolver")

    monkeypatch.setattr(turn_resolve, "_resolve_turn", no_model)
    answer = asyncio.run(run.ask_acot("Show me Emaar-only 2-beds under 2m", components(memory)))
    if chat_judge is not None:
        assert chat_judge == [answer["answer"]]
    assert "Old Candidate" not in answer["answer"] and "Dubai Marina" not in answer["answer"]
    assert "Emaar" in answer["answer"]
    assert calls == [{"bedrooms": 2, "developers": ["EMAAR"], "strict_developer": True,
                      "max_price": 2_000_000, "exclusive_max_price": True}]
    assert memory.get_dialogue_state()["action"] == "search"
    assert not memory.active_candidates


@pytest.mark.parametrize("chat_judge", [None, "VALID_LIMITATION"], indirect=True)
def test_forecast_uses_latest_named_area_instead_of_the_previous_recommendation(monkeypatch, chat_judge):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "place": "Jumeirah Village Circle", "budget_aed": 900_000})
    memory.active_entities["community"] = "Dubai Marina"
    seen = []
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    monkeypatch.setattr(run, "_market_numbers", lambda place: seen.append(place) or {})

    out = asyncio.run(run.ask_acot("Can you predict?", components(memory)))
    if chat_judge is not None:
        assert chat_judge == [out["answer"]]
    assert "Dubai Marina" in out["answer"]
    assert seen == ["Dubai Marina"]


def test_strict_budget_lookup_does_not_offer_above_budget_results(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "agent_projects", lambda filters, **kwargs: calls.append(filters) or ([], 0))
    filters = {"max_price": 2_000_000, "exclusive_max_price": True, "developers": ["EMAAR"], "strict_developer": True}
    assert catalog.browse_projects_near_budget(filters) == ([], 0, None)
    assert calls == [filters]


def test_strict_developer_search_prices_the_exact_project_key(monkeypatch):
    monkeypatch.setattr(catalog, "_SALE_FACTS", {})
    monkeypatch.setattr(catalog, "_SALE_FACTS_LOADED_AT", None)
    calls = []

    def fetch(sql, params):
        calls.append((sql, params))
        if "unique_projects" in sql:
            return [{"key": "p1", "location_key": "spring-arabian-ranches", "name": "Spring",
                     "developer": "Emaar", "master_project": "Arabian Ranches III"}]
        return [{"name": "SPRING-ARABIAN-RANCHES", "price": 1_800_000, "bedroom_min": 2, "bedroom_max": 2,
                 "last_sale": "2026-11-27"}]

    monkeypatch.setattr(catalog, "fetch", fetch)
    rows, _ = catalog.agent_projects({"developers": ["EMAAR"], "strict_developer": True,
                                      "bedrooms": 2, "max_price": 2_000_000, "exclusive_max_price": True})
    assert rows[0]["price"] == 1_800_000
    assert "band.band_key = upper(propai_projects.location_key)" in calls[0][0]
    assert "percentile_cont(0.5) within group (order by sale_price) < %s" in calls[0][0]
    assert "upper(btrim(developer_group)) = any" in calls[0][0]
    assert "upper(location_key_project) = any" in calls[1][0]
    assert calls[1][1] == (["SPRING-ARABIAN-RANCHES"], 2)
