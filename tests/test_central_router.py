import asyncio
import json

import pytest

from app.answers import turn_resolve
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog
from run import _prepare_acot_turn


def test_explicit_brief_uses_one_store_for_creation_edits_and_screening(monkeypatch):
    from app.answers import buyer_brief

    memory = ConversationMemory(None)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(buyer_brief, "_named_areas", lambda _: ["Al Furjan", "Arjan"])

    def turn(question, action, route, **slots):
        plan = {"route": route, "requested_action": action, "information_source": "conversation", **slots}
        return asyncio.run(_prepare_acot_turn(question, components, semantic_decision=plan))["fast_answer"]

    saved = turn("Save two-bedroom apartments in Al Furjan or Arjan up to AED 1.3m as our buyer brief.",
                 "brief_create", "brief_new", beds=2, home_type="apartment", budget_op="set",
                 budget_aed=1_300_000, areas_add=["Al Furjan", "Arjan"],
                 buyer_context_action="update", buyer_updates=[
                     {"field": "budget_aed", "operation": "set", "value": 1_300_000, "quote": "AED 1.3m"},
                 ])
    assert "Al Furjan or Arjan" in saved and memory.buyer_brief["budget"] == 1_300_000
    assert not getattr(memory, "buyer_context", None)
    updated = turn("Add AED 100k to the cap and keep ready homes only.", "brief_update", "brief_edit",
                   budget_op="increase", budget_aed=100_000, ready=True)
    assert "AED 1,400,000" in updated and memory.buyer_brief["areas"] == ["Al Furjan", "Arjan"]
    checked = turn("Does an off-plan studio fit this brief?", "brief_check", "brief_check", beds=0, ready=False)
    assert "2-bedroom" in checked and "ready-only" in checked
    assert memory.buyer_brief["beds"] == 2 and memory.buyer_brief["ready"] is True


def test_semantic_brief_applies_a_relative_edit_before_rendering(monkeypatch):
    from app.answers import buyer_brief

    question = "We can stretch another AED 175k. Refresh our home-buying checklist."

    class Client:
        async def generate(self, prompt):
            pytest.fail("Expected a structured route")

        async def generate_structured(self, prompt, schema):
            assert question in prompt and "1700000" in prompt
            assert schema["additionalProperties"] is False
            return json.dumps({"route": "brief_edit", "budget_op": "adjust", "budget_aed": 175000})

    memory = ConversationMemory(Client())
    memory.buyer_brief = {**buyer_brief._empty_brief(), "budget": 1700000,
                          "beds": 2, "areas": ["Dubai Marina"], "ready": True}
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(buyer_brief, "answer_buyer_brief", lambda *args: pytest.fail("Stale fast answer"))
    result = asyncio.run(_prepare_acot_turn(question, components))
    assert "AED 1,875,000" in result["fast_answer"]
    assert memory.buyer_brief["beds"] == 2 and memory.buyer_brief["ready"]
    assert memory.buyer_brief["areas"] == ["Dubai Marina"]
    assert ConversationMemory(None).buyer_brief is None


def test_invalid_brief_edit_has_no_partial_mutation(monkeypatch):
    from app.answers import buyer_brief

    memory = ConversationMemory(None)
    memory.buyer_brief = {**buyer_brief._empty_brief(), "budget": 1700000, "areas": ["Dubai Marina"]}
    original = memory.buyer_brief.copy()
    monkeypatch.setattr(buyer_brief, "_named_areas", lambda _: [])
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    answer = buyer_brief.apply_brief_resolution("Add Somewhere", memory, {
        "route": "brief_edit", "areas_add": ["Somewhere"], "budget_op": "adjust", "budget_aed": 175000,
    })
    assert "Which area" in answer and memory.buyer_brief == original


def test_semantic_market_switch_keeps_records_then_clears_obsolete_bedrooms(monkeypatch):
    import run

    class Client:
        async def generate(self, prompt):
            pytest.fail("Expected a structured route")

        async def generate_structured(self, prompt, schema):
            return json.dumps(next(decisions))

    decisions = iter([
        {"route": "area_sales", "scope": "continue", "place": "Arjan", "beds": 2},
        {"route": "project_browse", "scope": "fresh", "place": "Dubai Production City"},
    ])
    memory = ConversationMemory(Client())
    memory.set_dialogue_state({"action": "sales_list", "place": "Dubai Sports City", "beds": 0})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "master"))

    def sales(question, memory):
        state = memory.get_dialogue_state()
        assert (state["action"], state["place"], state["beds"]) == ("sales_list", "Arjan", 2)
        return run._transaction_reply(question, "Recorded Arjan sales")

    def browse(question, memory):
        state = memory.get_dialogue_state()
        assert (state["action"], state["place"], state["beds"]) == ("search", "Dubai Production City", None)
        return run._fast_answer(question, "Dubai Production City catalog", question_type="search")

    monkeypatch.setattr(run, "_execute_sales_from_state", sales)
    monkeypatch.setattr(run, "_execute_search_from_state", browse)
    first = asyncio.run(_prepare_acot_turn("Keep the completed deals view, only 2 beds over in Arjan.", components))
    second = asyncio.run(_prepare_acot_turn("Instead pull up the catalog for Dubai Production City.", components))
    assert first["fast_answer"] == "Recorded Arjan sales"
    assert second["fast_answer"] == "Dubai Production City catalog"


@pytest.mark.parametrize("question", [
    "Raise my budget to AED 4 million",
    "Please increase the budget to 4 million AED",
    "Change my budget to AED 4m",
])
def test_budget_edit_updates_memory_without_losing_other_filters(monkeypatch, question):
    import run

    memory = ConversationMemory(None)
    memory.set_dialogue_state({
        "action": "search", "place": "Dubai Marina", "beds": 2,
        "budget_aed": 3000000, "ready_only": True,
    })
    memory.active_candidates = [{"name": "Old project", "entity_type": "project"}]

    def execute(question, memory, **kwargs):
        state = memory.get_dialogue_state()
        assert state["place"] == "Dubai Marina"
        assert state["beds"] == 2 and state["ready_only"] is True
        assert state["budget_aed"] == 4000000
        assert not memory.active_candidates
        return {"fast_answer": "Updated budget"}

    monkeypatch.setattr(run, "_execute_dialogue_state", execute)
    result = asyncio.run(run._dialogue_followup_turn(question, memory, {}))
    assert result is not None


def test_compound_area_switch_requeries_exact_phase_and_keeps_studio(monkeypatch):
    import run

    memory = ConversationMemory(None)
    memory.set_dialogue_state({
        "action": "sales_list", "place": "Dubai Maritime City", "beds": 0,
        "catalog_place_level": "master", "offset": 12,
    })
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "area"))
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **kwargs: calls.append(kwargs) or {"sales": []})
    result = asyncio.run(run._dialogue_followup_turn(
        "Change to International City Phase 3. Still only studio transactions.", memory
    ))
    assert "International City Phase 3" in result["fast_answer"]
    assert calls[0]["place"] == "International City Phase 3" and calls[0]["catalog_place_level"] == "area"
    assert calls[0]["bedrooms"] == 0 and calls[0]["offset"] == 0


def test_reference_does_not_turn_attribute_question_into_recommendation_explanation(monkeypatch):
    import run

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Marina"})
    memory.active_candidates = [{"id": "p1", "name": "Example Tower", "developer_name": "Example Developer"}]
    assert asyncio.run(run._dialogue_followup_turn("Who developed these projects?", memory, {})) is None

    async def resolved(*args, **kwargs):
        return {"action": "attribute", "subject": "shown_projects", "attribute": "developer", "confidence": 0.95}

    monkeypatch.setattr(turn_resolve, "resolve_turn", resolved)
    result = asyncio.run(run._understood_turn("Who developed these projects?", memory, {}))
    assert "Example Developer" in result["fast_answer"]
    assert "ranked" not in result["fast_answer"]
    assert result["question"] == "Who developed these projects?"


@pytest.mark.parametrize("question", [
    "What deals closed for the buildings you displayed?",
    "Give me the recorded sales for their units",
    "show me transaction details for this properties",
])
def test_router_executes_transactions_for_trusted_displayed_projects(monkeypatch, question):
    memory = ConversationMemory(llm_client=None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Maritime City"})
    memory.active_candidates = [{"id": "trusted-key", "name": "Liv Maritime", "community": "Dubai Maritime City"}]

    async def resolved(*args, **kwargs):
        return {"action": "sales_list", "subject": "shown_projects", "confidence": 0.95}

    def recent(names, **kwargs):
        assert names == ["Liv Maritime"]
        return {"sales": [{"project": "Liv Maritime", "price": 2300000, "date": "2026-11-27"}]}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", resolved)
    monkeypatch.setattr(catalog, "place_named", lambda text: None)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda text: None)
    monkeypatch.setattr(catalog, "project_named_in_question", lambda text: None)
    monkeypatch.setattr(catalog, "resolve_dubai_place", lambda text: None)
    monkeypatch.setattr(catalog, "recent_sales", recent)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    prepared = asyncio.run(_prepare_acot_turn(question, components))
    assert prepared["structured_summary"]["transactions"][0]["project"] == "Liv Maritime"
    assert not prepared["structured_summary"]["projects"]


def test_unknown_displayed_reference_clarifies(monkeypatch):
    async def resolved(*args, **kwargs):
        return {"action": "sales_list", "subject": "shown_projects", "confidence": 0.95}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", resolved)
    monkeypatch.setattr(catalog, "place_named", lambda text: None)
    result = asyncio.run(turn_resolve.resolve_turn("their recorded sales", ConversationMemory(None)))
    assert result["action"] == "clarify"
    assert "Which projects" in result["clarify_ask"]


def test_structured_router_gets_current_cards_and_uses_strict_schema(monkeypatch):
    memory = ConversationMemory(None)
    memory.active_candidates = [{"id": "trusted-key", "name": "Liv Maritime", "community": "Dubai Maritime City"}]
    calls = []

    class Client:
        async def generate(self, prompt):
            pytest.fail("The production router must use structured generation")

        async def generate_structured(self, prompt, schema):
            calls.append(prompt)
            assert "trusted-key" in prompt and "Liv Maritime" in prompt
            assert "What deals closed for the displayed buildings?" in prompt
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
            return json.dumps({"action": "sales_list", "subject": "shown_projects", "confidence": 0.95})

    monkeypatch.setattr(turn_resolve, "offline_resolve_turn", lambda *args: None)
    monkeypatch.setattr(catalog, "place_named", lambda text: None)
    result = asyncio.run(turn_resolve.resolve_turn(
        "What deals closed for the displayed buildings?", memory, llm_generate=Client().generate
    ))
    assert result["action"] == "sales_list"
    assert result["project_refs"][0]["id"] == "trusted-key"
    assert len(calls) == 1


def test_router_validates_area_scope_for_filtered_search(monkeypatch):
    async def resolved(*args, **kwargs):
        return {"action": "search", "place": "Dubai Maritime City", "beds": 2, "budget_aed": 3000000}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", resolved)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda text: (text, "master"))
    result = asyncio.run(turn_resolve.resolve_turn("2-bedroom projects in Dubai Maritime City under 3m"))
    slots = turn_resolve.state_updates_from_resolution(result)
    assert slots["catalog_place_level"] == "master"
    assert slots["beds"] == 2 and slots["budget_aed"] == 3000000


def test_explicit_area_overrides_stale_area_in_filtered_model_search(monkeypatch):
    async def resolved(*args, **kwargs):
        return {"action": "search", "place": "Jumeirah Village Circle", "beds": 2, "budget_aed": 3_000_000}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", resolved)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: ("Dubai Maritime City", "master") if name == "Maritime City" else None)
    result = asyncio.run(turn_resolve.resolve_turn("2-bed projects in Maritime City under AED 3m"))
    assert result["place"] == "Dubai Maritime City" and result["catalog_place_level"] == "master"
    assert result["beds"] == 2 and result["budget_aed"] == 3_000_000


def test_filter_edit_restarts_paging_but_keeps_sales_scope():
    from app.answers.followup_resolve import apply_followup

    state = {"action": "sales_list", "place": "Dubai Marina", "beds": 1,
             "offset": 15, "exclude_names": ["Previously Shown"],
             "sales_scope": {"date_from": "2026-11-01", "date_to": "2026-12-01", "apartments": True}}
    result = apply_followup(state, {"kind": "continue", "action": "sales_list", "patch": {"beds": 2}})
    assert result["beds"] == 2 and result["offset"] == 0
    assert result["exclude_names"] == []
    assert result["sales_scope"] == state["sales_scope"]


def test_count_then_list_keeps_exact_cohort_filters(monkeypatch):
    import run
    from app.database import postgres

    memory = ConversationMemory(None)
    monkeypatch.setattr(postgres, "fetch", lambda *a: [{"n": 3, "m": 1500000, "last": "2026-11-25"}])
    result = run._cohort_turn("How many ready 1-bedroom apartments in JVC were sold in November 2026?", memory)
    assert result is not None
    state = memory.get_dialogue_state()
    assert state["action"] == "sales_count"
    assert state["month"] == 11 and state["year"] == 2026 and state["beds"] == 1
    assert state["sales_scope"]["apartments"] is True
    assert state["sales_scope"]["status"] == "Existing"
    calls = []

    def latest(**kwargs):
        calls.append(kwargs)
        return {"sales": [{"project": "Example", "price": 1500000, "bedrooms": 1, "date": "2026-11-25"}]}

    monkeypatch.setattr(catalog, "latest_sales", latest)
    result = asyncio.run(run._dialogue_followup_turn("Show me those sales", memory, {}))
    assert result is not None and calls
    assert calls[0]["month"] == 11 and calls[0]["bedrooms"] == 1
    assert calls[0]["sales_scope"] == state["sales_scope"]
    assert result["structured_summary"]["transactions"]


@pytest.mark.parametrize("reader", ["latest_sales", "count_sales"])
def test_cohort_sql_preserves_date_type_and_status(monkeypatch, reader):
    statements = []
    monkeypatch.setattr(catalog, "_exact_project_row", lambda *a: None)
    monkeypatch.setattr(catalog, "fetch", lambda sql, params: statements.append((sql, params)) or [])
    getattr(catalog, reader)(place="Jumeirah Village Circle", bedrooms=1, sales_scope={
        "date_from": "2026-11-01", "date_to": "2026-12-01", "apartments": True, "status": "Existing",
    })
    sql, params = statements[-1]
    assert "property_sub_type_en = 'Flat'" in sql
    assert "development_status = %s" in sql and "Existing" in params
    assert "instance_date >= %s" in sql and "2026-11-01" in params
    assert "instance_date < %s" in sql and "2026-12-01" in params
    assert "bedrooms = %s" in sql and 1 in params
