import asyncio

import pytest

import run
from app.answers.clarify import enrich_resolution_from_state
from app.answers import turn_resolve
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.mark.parametrize("question", ["i want recent sales", "please give me recent sales", "i asked recent sales"])
def test_pending_area_choice_never_rewrites_sales_as_projects(question):
    memory = ConversationMemory(None)
    memory.pending_place_choice = "Dubai Marina"
    memory.set_dialogue_state({"action": "clarify", "place": "Dubai Marina"})
    prepared = run._apply_pending_place_choice(question, memory)
    assert "sales" in prepared.lower()
    assert "projects" not in prepared.lower()


def test_clarify_with_saved_area_does_not_default_to_project_search():
    resolved = enrich_resolution_from_state(
        {"action": "clarify", "source_question": "i want recent sales", "confidence": 0.4},
        {"action": "clarify", "place": "Dubai Marina"},
    )
    assert resolved["action"] != "search"


def test_area_reply_completes_pending_sales_task(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "pending_action": "sales_list",
                               "source_question": "show me recent sales", "beds": 1})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda text: ("Dubai Marina", "master"))
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **kwargs: calls.append(kwargs) or {"sales": []})
    result = run._catalog_area_turn("dubai marina", memory)
    assert calls and calls[0]["place"] == "Dubai Marina"
    assert calls[0]["bedrooms"] == 1
    assert memory.get_dialogue_state()["action"] == "sales_list"
    assert "Would you like" not in result["fast_answer"]


@pytest.mark.parametrize(("subject", "language"), [
    ("International City Phase Three.", "en"),
    ("International City, phase 3.", "en"),
    ("इंटरनेशनल सिटी फेज थ्री।", "hi"),
])
def test_spoken_place_reply_completes_transaction_clarification(monkeypatch, subject, language):
    place = "International City Phase 3"
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "area_market", "place": place})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    sale = {"project": "Phase 3 Tower", "date": "2026-11-25", "price": 575_000, "bedrooms": 1}
    calls = []

    def places(sql, params):
        if "from public.propai_places" in sql and "INTERNATIONALCITYPHASE3" in params[0]:
            return [{"label": place.upper(), "level": "master"}]
        return []

    monkeypatch.setattr(catalog, "fetch", places)
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": [sale]})
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    async def replay():
        first = await run.ask_acot("Uh what are the recent transaction details?", components)
        assert "area or project" in first["answer"].lower()
        assert memory.get_dialogue_state()["pending_action"] == "sales_list"
        assert not calls
        return await run.ask_acot(subject, components, language=language)

    answer = asyncio.run(replay())
    assert answer["data"]["transactions"] == [sale]
    assert not answer["data"]["projects"]
    assert place in answer["answer"] and "AED 575,000" in answer["answer"]
    if language == "hi":
        assert "में दर्ज बिक्री" in answer["answer"]
    assert len(calls) == 1
    assert calls[0]["place"] == place
    assert calls[0]["catalog_place_level"] == "master"
    assert calls[0]["months"] == 12


def test_verified_project_reply_uses_project_key_and_pending_sales_window(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "pending_action": "sales_list",
                               "source_question": "Recent sales for 1-bedroom units in the last 3 months"})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [{"name": "Marina Cove", "key": "verified-key"}])
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": []})

    result = run._catalog_area_turn("Marina Cove", memory)

    assert "Marina Cove" in result["fast_answer"]
    assert len(calls) == 1
    assert calls[0]["project_key"] == "verified-key"
    assert calls[0]["bedrooms"] == 1
    assert calls[0]["months"] == 3
    assert memory.get_dialogue_state()["pending_action"] is None


def test_citywide_recent_sales_is_executable_even_if_model_requests_area(monkeypatch):
    async def wrong(*args, **kwargs):
        return {"action": "clarify", "confidence": 0.4, "clarify_ask": "Which Dubai area?"}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", wrong)
    result = asyncio.run(turn_resolve.resolve_turn("show me the recent sales details in dubai", ConversationMemory(None)))
    assert result["action"] == "sales_list"
    assert result["place"] == "Dubai"
    assert result["confidence"] >= 0.7


@pytest.mark.parametrize("question", ["i want recent sales", "i asked recent sales", "I was asking for recent sales"])
def test_sales_correction_keeps_area_and_does_not_choose_stale_cards(monkeypatch, question):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "place": "Dubai Marina"})
    memory.active_candidates = [{"name": "Wrong Previous Card", "community": "Dubai Marina"}]

    async def wrong(*args, **kwargs):
        return {"action": "clarify", "subject": "shown_projects", "confidence": 0.4}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", wrong)
    result = asyncio.run(turn_resolve.resolve_turn(question, memory))
    assert result["action"] == "sales_list"
    assert result["subject"] == "area"
    assert result["place"] == "Dubai Marina"
    assert not result.get("project_refs")


@pytest.mark.parametrize("reader", ["recent_sales", "latest_sales", "count_sales"])
def test_recent_sales_sql_has_date_bound_before_paging(monkeypatch, reader):
    calls = []
    monkeypatch.setattr(catalog, "_exact_project_row", lambda *a: None)
    monkeypatch.setattr(catalog, "fetch", lambda sql, params: calls.append((sql, params)) or [])
    args = {"name": ["Marina Cove"]} if reader == "recent_sales" else {"place": "Dubai"}
    getattr(catalog, reader)(**args, months=12)
    sql, params = calls[-1]
    assert "instance_date >= current_date" in sql
    assert 12 in params
    assert "instance_date <= current_date" in sql
    if reader == "recent_sales":
        assert sql.index("instance_date >= current_date") < sql.index("where rn >")
    else:
        assert "Dubai" not in params


def test_recent_window_defaults_and_explicit_history():
    from app.answers.sales_window import sales_window

    assert sales_window("i want recent sales") == {"months": 12}
    assert sales_window("recent sales over the last 4 months") == {"months": 4}
    assert sales_window("sales in November 2026") == {"year": 2026, "month": 11}
    assert sales_window("sales in 2009") == {"year": 2009}
    assert sales_window("show me the full history") == {}
