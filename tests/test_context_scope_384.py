"""Area, filter and period continuity at the planner/executor boundary."""
import asyncio
import pytest

import run
from app.memory.conversation_memory import ConversationMemory
from app.retrieval.evidence_capture import capture_evidence
from app.answers import area_comparison, response_validation


@pytest.fixture
def memory(monkeypatch):
    names = ("Business Bay", "Motor City", "Dubai Marina")
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [n for n in names if n in q])
    return ConversationMemory(None)


def prepare(memory, question, plan, *, repaired=False):
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components.update(conversation_memory=memory, _judge_staged=True, _reviewed_route=repaired)
    return asyncio.run(run._prepare_acot_turn(question, components, semantic_decision=plan,
                                              input_question=question))


@pytest.mark.parametrize("area", ["Motor City", "Dubai Marina", "Business Bay"])
@pytest.mark.parametrize("relation", ["new", "switch"])
def test_vacancy_to_viewing(memory, area, relation):
    first = {"requested_action": "market_evidence", "route": "market_evidence",
             "metric": "stock_share", "place": area, "beds": 2, "task_relation": "new"}
    run._evidence_metric_turn(f"What was the vacancy rate for two-bedroom flats in {area}?", memory, first)
    assert memory.get_dialogue_state()["place"] == area
    q = "Could I book a vacant two-bedroom home there for tomorrow at 3 pm?"
    plan = {**first, "place": area if relation == "switch" else None, "task_relation": relation,
            "metric": "unit_availability", "record_limit": 1, "timing": "tomorrow at 3 pm"}
    with capture_evidence() as receipts:
        reply = prepare(memory, q, plan, repaired=relation == "switch")
    lookup = next(r["data"] for r in receipts if r["source"] == "viewing_evidence_coverage")
    assert lookup["area"] == area and lookup["bedrooms"] == 2
    assert lookup["availability_confirmation_dates"] == []
    assert area in reply["fast_answer"] and "tomorrow at 3 pm" in reply["fast_answer"]
    assert area in response_validation.limitation(reply, "data_retrieval", "en")
    assert reply["response_judge_router"]["place"] == area
    assert memory.get_dialogue_state()["action"] == "availability"


def test_single_area_only_and_no_stale_location(memory):
    old = {"action": "search", "place": "Motor City", "beds": 2}
    plan = {"metric": "unit_availability", "task_relation": "new", "record_limit": 1}
    for q, state, edits in [
        ("Are there any vacant homes?", old, {}),
        ("Confirm a viewing there.", dict(old, catalog_areas=[("Motor City", "area"), ("Business Bay", "area")]), {}),
        ("Confirm a viewing there.", dict(old, action="sales_list", sale_project_key="key"), {}),
        ("Confirm a viewing there.", old, {"subject": "shown_projects"}),
        ("Confirm a viewing in Business Bay instead.", old, {"place": "Motor City"}),
    ]:
        memory.set_dialogue_state(state)
        result = run._evidence_metric_turn(q, memory, {**plan, **edits})
        assert "Motor City" not in result["fast_answer"]
        if "Business Bay" in q:
            assert "Business Bay" in result["fast_answer"]


@pytest.mark.parametrize("relation,question,place,prior_filters", [
    ("continue", "Show me the two most recent sales there with the same filters.", "Business Bay", True),
    ("new", "Start a separate search with no previous filters. Show me the two latest registered sales.", "Dubai", False),
    ("new", "Show me the two latest sales across all of Dubai.", "Dubai", False),
    ("switch", "Show me the two latest sales across all of Dubai.", "Dubai", False),
    ("switch", "Show the two latest sales in Motor City.", "Motor City", False),
    ("new", "Give me two deals in Motor City.", "Motor City", False),
])
def test_sales_scope_switch(memory, monkeypatch, relation, question, place, prior_filters):
    from app.retrieval import propai_catalog

    calls = []
    monkeypatch.setattr(propai_catalog, "exact_sales_area", lambda name: (name, "master"))
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **args: calls.append(args) or {"sales": []})
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "catalog_place_level": "master",
                               "beds": 2, "year": 2025, "month": 8, "budget_aed": 1_600_000,
                               "strict_budget": True, "sale_property_type": "apartment"})
    plan = {"route": "area_sales", "requested_action": "sales_list", "task_relation": relation,
            "subject": "unspecified", "information_source": "market", "record_limit": 2}
    prepare(memory, question, plan)
    assert len(calls) == 1
    actual = calls[0]
    assert actual["place"] == place and actual["limit"] == 2
    for field, value in [("bedrooms", 2), ("max_price", 1_600_000), ("property_type", "apartment"),
                         ("month", 8), ("year", 2025)]:
        assert actual.get(field) == (value if prior_filters else None)
    if prior_filters:
        assert actual["exclusive_max_price"]


@pytest.mark.parametrize("repaired", [False, True])
@pytest.mark.parametrize("bed", [0, 2, 4])
def test_lease_switch_same_filters_and_no_purchase_budget(memory, monkeypatch, repaired, bed):
    from datetime import date
    from app.retrieval import propai_catalog
    calls = []

    def leases(areas, minimum, maximum, **filters):
        calls.append((areas, minimum, maximum, filters))
        return {"listings": [{"title": "One", "contract_start": "2026-04-30", "annual_rent_aed": 97000}],
                "median_annual_rent_aed": 97000, "matching_listings": 1}

    monkeypatch.setattr(propai_catalog, "list_rents", leases)
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "beds": bed, "budget_aed": 1600000,
                               "catalog_place_level": "master", "year": 2026, "month": 4})
    decision = {"requested_action": "registered_rents", "route": "registered_rents", "task_relation": "switch",
                "subject": "area", "record_limit": 2, "include_typical": True, "information_source": "market"}
    reply = prepare(memory, "What about registered rental contracts there for the same period and bedroom type?",
                    decision, repaired=repaired)
    assert len(calls) == 1
    areas, low, high, query = calls[0]
    assert areas == ["Business Bay"] and low == high == bed and query["limit"] == 2
    assert query["annual_max"] is None
    assert (query["contract_from"], query["contract_before"]) == (date(2026,4,1),date(2026,5,1))
    assert all(word in reply["fast_answer"] for word in ("97,000", "April 2026", "Business Bay"))
    assert memory.get_dialogue_state()["budget_aed"] is None


def test_rent_period_edit_and_explicit_new_area(memory):
    from app.answers.plan_scope import registered_rent_scope

    prior = dict(action="rental_evidence", place="Motor City", beds=2, limit=3,
                 sales_scope={"date_from": "2026-01-01", "date_to": "2026-07-01"})
    plan = dict(requested_action="registered_rents", task_relation="continue", beds=0)
    kept = registered_rent_scope("Studios instead.", plan, prior)
    assert kept["sales_scope"] == prior["sales_scope"] and kept["beds"] == 0
    changed = registered_rent_scope("For May 2026.", dict(plan, month=5, year=2026), prior)
    assert changed["year"] == 2026 and changed["month"] == 5 and "sales_scope" not in changed
    fresh = registered_rent_scope("Show leases in Business Bay.", dict(plan, task_relation="new", beds=None), prior)
    assert fresh == {"place":"Business Bay", "beds":None}


@pytest.mark.parametrize("relation", ["switch", "new"])
def test_fresh_search_drops_copied_calendar_location_slots(memory, monkeypatch, relation):
    from app.retrieval import propai_catalog
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **args: calls.append(args) or {"sales": []})
    memory.set_dialogue_state(dict(action="rental_evidence", place="Motor City", year=2026, month=4, beds=1))
    plan = dict(route="area_sales", requested_action="sales_list", task_relation=relation, scope="fresh",
                subject="area", information_source="market", result_mode="start", place="Motor City",
                record_limit=2, month=4, year=2026, entities=[dict(kind="area", role="target", name="Motor City")],
                constraints=[dict(field="area", operation="set", value="Motor City"),
                             dict(field="month", operation="set", value="4"),
                             dict(field="year", operation="set", value="2026"),
                             dict(field="bedrooms", operation="clear", value="clear")])
    prepare(memory, "Start over without earlier filters. Give me the two newest sales.", plan)
    assert len(calls) == 1
    assert calls[0]["place"] == "Dubai" and calls[0]["limit"] == 2
    assert not any(calls[0].get(key) for key in ("year", "month", "bedrooms"))


@pytest.mark.parametrize("request_text,offset", [
    ("Show me the two most recent sales there with the same filters.", 0),
    ("Show me the next two sales.", 2),
    ("Show me the next two most recent sales.", 2),
])
def test_same_scope_order_and_cursor(memory, monkeypatch, request_text, offset):
    from app.retrieval import propai_catalog
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **args: calls.append(args) or {"sales": []})
    memory.set_dialogue_state(dict(action="sales_list", place="Motor City", year=2026, month=4,
                                   beds=1, limit=2, displayed_sales={"order": "newest", "next_offset": 2}))
    plan = dict(route="delegate", requested_action="page_next", task_relation="continue", scope="continue",
                subject="area", information_source="market", result_mode="advance", record_limit=2)
    response = prepare(memory, request_text, plan)
    validated = response["response_judge_router"]
    assert validated["requested_action"] == ("sales_list" if offset == 0 else "page_next")
    assert validated["result_mode"] == ("start" if offset == 0 else "advance")
    assert len(calls) == 1 and calls[0]["offset"] == offset
    assert calls[0]["place"] == "Motor City" and calls[0]["month"] == 4
    assert calls[0]["bedrooms"] == 1 and calls[0]["limit"] == 2


def test_new_scope_cannot_relabel_old_lease_filters_as_explicit_sales_edits(memory, monkeypatch):
    from app.retrieval import propai_catalog
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **args: calls.append(args) or {"sales": []})
    memory.set_dialogue_state(dict(action="rental_evidence", place="Motor City", year=2026, month=4,
                                   sale_property_type="apartment", beds=0))
    plan = dict(route="area_sales", requested_action="sales_list", task_relation="switch", scope="fresh",
                subject="area", information_source="market", result_mode="start", place="Motor City",
                record_limit=3, month=12, year=2026, home_type="apartment", beds=0,
                entities=[dict(kind="area", role="target", name="Motor City")],
                constraints=[dict(field=k, operation="set", value=v) for k, v in
                             [("area", "Motor City"), ("month", "12"), ("year", "2026"),
                              ("bedrooms", "0"), ("property_type", "apartment")]])
    response = prepare(memory, "Start over without earlier filters. Give me the three newest sales.", plan)
    validated = response["response_judge_router"]
    assert validated["place"] == "Dubai" and validated["constraints"] == []
    assert all(validated.get(k) is None for k in ("year", "month", "beds", "home_type"))
    assert len(calls) == 1 and calls[0]["place"] == "Dubai" and calls[0]["limit"] == 3
    assert all(calls[0].get(k) is None for k in ("year", "month", "bedrooms", "property_type"))


@pytest.mark.parametrize("fresh_receipt", [True, False])
def test_repeat_retry_uses_verified_sale_receipt(memory, monkeypatch, fresh_receipt):
    records = [{"project": "A", "date": "2026-04-01", "price": 1234567}]
    page = dict(place="Motor City", year=2026, month=4, order="newest",
                observed_at="earlier", records=records, next_offset=1)
    memory.set_dialogue_state(dict(action="sales_list", place="Motor City", year=2026,
                                   month=4, displayed_sales=page))
    memory.turns.append({"user_question": "One sale please", "answer": "Identical sale"})
    calls = []

    async def once(*args, **kwargs):
        calls.append(1)
        if fresh_receipt:
            memory.set_dialogue_state({**memory.get_dialogue_state(),
                                       "displayed_sales": dict(page, observed_at="later")})
        return dict(use_fast=True, fast_answer="Identical sale", sale_selection={"limit": 1},
                    structured_summary={"transactions": records})

    monkeypatch.setattr(run, "_prepare_chat_turn_once", once)
    asyncio.run(run._prepare_chat_turn("Give me the latest transaction for that month.",
                                      {"conversation_memory": memory}, "en"))
    assert len(calls) == (1 if fresh_receipt else 2)


@pytest.mark.parametrize("end,covered", [("2025-09-01", True), ("2025-10-01", False)])
def test_preserve_only_fully_outside_registered_rental_coverage(end, covered):
    plan = {"requested_action": "registered_rents"}
    evidence = {"retrieval_receipts": [{"source": "registered_rent_coverage",
                "data": [{"coverage_start": "2025-09-01", "contract_before": end}]}]}
    prepared = {"response_judge_router": plan, "response_judge_evidence": evidence}
    assert run._has_reviewed_results(prepared) is covered
    plan["secondary_actions"] = ["sales_list"]
    assert not run._has_reviewed_results(prepared)
