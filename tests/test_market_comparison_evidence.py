import asyncio
from datetime import date
from decimal import Decimal

import pytest

import run
from app.answers import area_comparison, turn_resolve
from app.answers.analytical_context import (
    area_comparison_evidence, area_median_yields, coalesce_area_comparison, comparison_bedrooms,
    coalesce_market_comparison, render_area_market_comparison, scope_from_state,
)
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog


def targets(kind, *names):
    return [{"kind": kind, "role": "target", "name": name} for name in names]


@pytest.mark.parametrize("bedrooms, home", [(0, "apartment"), (3, "townhouse"), (5, "villa")])
def test_community_investment_compares_the_same_cohorts(monkeypatch, bedrooms, home):
    calls = []

    def sales(**filters):
        calls.append(("sales", filters))
        return {"count": 15, "value": Decimal("1234567.50"), "last_sale": "2025-12-31"}

    def rentals(place, level, **filters):
        calls.append(("leases", {**filters, "place": place, "catalog_place_level": level}))
        return {"count": 0, "median": None} if place == "Area C" else {"count": 10, "median": 78000}

    def matched(clause, values, start, end, bed, *, property_type):
        assert (start, end, bed, property_type) == ("2025-01-01", "2026-01-01", bedrooms, home)
        return {"yield": 7.2, "sales": 8, "rents": 9, "projects": 1}

    monkeypatch.setattr(area_comparison, "areas_in", lambda _: ["Area A", "Area B", "Area C"])
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "area" if name == "Area B" else "master"))
    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "area_lease_comparison", rentals)
    monkeypatch.setattr(run, "_matched_yield_evidence", matched)
    memory = ConversationMemory()
    turn = asyncio.run(run._execute_plan_action(
        "Compare Area A, Area B and Area C for investment in 2025", {"conversation_memory": memory},
        {"requested_action": "area_comparison", "task_relation": "new", "information_source": "market",
         "requested_metric": "investment_performance", "beds": bedrooms, "home_type": home, "year": 2025},
    ))
    assert len(calls) == 6
    assert all(filters["bedrooms"] == bedrooms and filters["property_type"] == home for _, filters in calls)
    for source, filters in calls:
        dates = filters["sales_scope"] if source == "sales" else filters
        assert (dates["date_from"], dates["date_to"]) == ("2025-01-01", "2026-01-01")
        assert filters["catalog_place_level"] == ("area" if filters["place"] == "Area B" else "master")
    assert "AED 1,234,567.5" in turn["fast_answer"]
    assert "No matching leases" in turn["fast_answer"]
    assert "7.2%" in turn["fast_answer"]
    assert turn["comparison_has_internal_evidence"]
    assert memory.get_dialogue_state()["analysis_context"]["latest_kind"] == "market"


def test_project_sales_and_leases_survive_a_period_edit(monkeypatch):
    projects = ("First Building", "Second Building", "Third Building")
    rows = {name: {"name": name, "key": f"sale-{i}", "catalog_key": f"catalog-{i}", "master_project": "Market"}
            for i, name in enumerate(projects)}
    calls = []
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [rows[name]])
    monkeypatch.setattr(turn_resolve, "market_today", lambda: date(2026, 12, 9))

    def sales(**scope):
        calls.append(("sales", scope["project_key"], scope["bedrooms"], scope["property_type"], scope["sales_scope"]))
        return {"count": 12, "value": 2500000, "last_sale": "2026-06-10"}

    def leases(keys, *, bedrooms, property_type, date_from, date_to):
        calls.append(("leases", keys, bedrooms, property_type, {"date_from": date_from, "date_to": date_to}))
        return {keys[0]: {"count": 3, "median": 100000}}

    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    memory = ConversationMemory()
    initial = "Compare First Building, Second Building and Third Building from January through June 2026"
    turn = asyncio.run(run._execute_plan_action(initial, {"conversation_memory": memory}, {
        "requested_action": "project_comparison", "information_source": "market", "task_relation": "new",
        "subject": "named_project", "entities": targets("project", *projects), "evidence_sources": ["sales", "leases"],
        "beds": 3, "home_type": "townhouse",
    }))
    assert all(name in turn["fast_answer"] for name in projects)
    assert turn["comparison_has_internal_evidence"]
    assert "| Second Building | Unavailable | 0 |" in turn["fast_answer"]
    assert len(calls) == 4
    assert all(call[2:4] == (3, "townhouse") and call[4] == {
        "date_from": "2026-01-01", "date_to": "2026-07-01",
        **({"townhouse_catalog_scope": True} if call[0] == "sales" else {}),
    } for call in calls)
    memory.update(user_question=initial, answer=turn["fast_answer"], retrieval_result=turn["retrieval_result"])
    calls.clear()
    modified = asyncio.run(run._execute_plan_action(
        "Use July through November 2026 for the same comparison",
        {"conversation_memory": memory}, {"requested_action": "project_comparison", "information_source": "market",
                                         "task_relation": "continue", "subject": "shown_projects", "result_mode": "reuse",
                                         "constraints": [
                                             {"field": "from_date", "operation": "set", "value": "2026-07-01"},
                                             {"field": "to_date", "operation": "set", "value": "2026-12-01"},
                                         ]},
    ))
    assert all(name in modified["fast_answer"] for name in projects)
    assert len(calls) == 4
    assert all(call[2:4] == (3, "townhouse") and call[4] == {
        "date_from": "2026-07-01", "date_to": "2026-12-01",
        **({"townhouse_catalog_scope": True} if call[0] == "sales" else {}),
    } for call in calls)


def test_identical_area_subaction_is_coalesced_without_losing_deliverables():
    plan = {"requested_action": "area_comparison", "information_source": "market", "requested_metric": "gross_yield",
            "entities": targets("area", "Area A", "Area B"), "evidence_sources": ["sales", "leases"]}
    request = {**plan, "secondary_actions": ["area_comparison"], "actions": [
        {**plan, "deliverables": [{"kind": "comparison", "quote": "compare yearly yield"}]},
    ]}
    collapsed = coalesce_area_comparison(request)
    assert not collapsed["actions"] and not collapsed["secondary_actions"]
    assert collapsed["deliverables"] == request["actions"][0]["deliverables"]
    different = {**request, "actions": [{**plan, "requested_metric": "median_annual_rent"}]}
    assert coalesce_area_comparison(different) == different


def test_new_period_with_similar_comparison_text_keeps_verified_context(monkeypatch):
    memory = ConversationMemory()
    market = {"areas": [{"name": "Area A"}, {"name": "Area B"}], "scope": {"bedrooms": 4},
              "date_from": "2025-01-01", "date_to": "2026-01-01"}
    memory.set_dialogue_state({"action": "area_comparison", "analysis_context": market})
    old = "The recorded evidence is limited. " * 35
    memory.update(user_question="Compare rooms for a different year", answer=old,
                  retrieval_result={"_analytical_result": True})
    calls = []

    async def prepare(question, components, language, **kwargs):
        calls.append(question)
        comparison = {**market, "date_from": "2026-01-01", "date_to": "2026-07-01"}
        memory.set_dialogue_state({"action": "area_comparison", "analysis_context": comparison})
        return {**run._fast_answer(question, old + "The period is January through June."), "comparison_has_internal_evidence": True}

    monkeypatch.setattr(run, "_prepare_chat_turn_once", prepare)
    result = asyncio.run(run._prepare_chat_turn("Use the first half of 2026", {"conversation_memory": memory}, "en"))
    assert len(calls) == 1
    assert result["fast_answer"].endswith("January through June.")
    assert memory.get_dialogue_state()["analysis_context"]["date_to"] == "2026-07-01"


@pytest.mark.parametrize("information_source", ["conversation", "both"])
def test_market_explanation_preserves_the_price_tradeoff_and_costs(information_source):
    comparison = {
        "areas": [{"name": "Area A"}, {"name": "Area B"}],
        "scope": scope_from_state({"beds": 1, "sale_property_type": "apartment", "sales_window": {"months": 12}}),
        "market_measures": ["sales", "leases", "yield"],
        "sales_rows": [{"area": "Area A", "median_sale_price": 900000, "sales_count": 60},
                       {"area": "Area B", "median_sale_price": 1200000, "sales_count": 90}],
        "rental_rows": [{"area": "Area A", "median_annual_rent": 57000, "lease_count": 140},
                         {"area": "Area B", "median_annual_rent": 78000, "lease_count": 210}],
        "yield_rows": {"Area A": {"yield": 5.9}, "Area B": {"yield": 6.4}},
    }
    answer = render_area_market_comparison(comparison, explanation=True)
    assert answer.startswith("**Area B** led on indicative gross yield")
    assert "Area A had the lowest median recorded sale price (**AED 900,000**)" in answer
    assert "purchase fees" in answer and "service charges" in answer and "Vacancy" in answer
    assert "middle of those ratios" in answer
    comparison.update(status="verified", latest_kind="market", market_metric="gross_yield")
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "area_comparison", "analysis_context": comparison})
    reply = asyncio.run(run._contextual_analysis_turn("Explain the trade-off and costs", {"conversation_memory": memory}, {
        "requested_action": "area_comparison", "requested_metric": "explain_comparison",
        "information_source": information_source, "task_relation": "review",
    }))
    assert reply["fast_answer"] == answer
    assert reply["comparison_has_internal_evidence"]


def test_area_median_yields_require_a_price_and_rent_for_all_areas():
    sales = {"A": {"median_price_psf": 1000}, "B": {"median_price_psf": 1000}}
    leases = {"A": {"median_rent_psf": 60}, "B": {"median_rent_psf": 70}}
    assert area_median_yields(sales, leases) == {"A": {"yield": 6.0}, "B": {"yield": 7.0}}
    assert area_median_yields(sales, {"A": leases["A"]}) == {}
    assert area_median_yields(sales, {**leases, "B": {"median_rent_psf": None}}) == {}
    assert area_median_yields({"A": {"median_sale_price": 800000}}, {"A": {"median_annual_rent": 48000}}) == {}


def test_area_judge_evidence_labels_the_exclusive_query_boundary():
    state = {"date_from": "2026-01-01", "date_to": "2026-07-01"}
    evidence = area_comparison_evidence(state)
    assert "date_to" not in evidence
    assert evidence["comparison_period"] == {
        "first_day_included": "2026-01-01", "last_day_included": "2026-06-30", "sql_end_exclusive": "2026-07-01",
    }
    assert state["date_to"] == "2026-07-01"


def test_scoped_comparison_resolves_a_registered_title_and_preserves_display_order(monkeypatch):
    memory = ConversationMemory()
    registered = {
        "Cedar Tower": {"name": "Cedar Tower", "key": "cedar", "master_project": "Harbour"},
        "Harbour House": {"name": "Harbour House", "key": "harbour", "master_project": "Harbour"},
        "Canal Court": {"name": "Canal Court", "key": "canal", "master_project": "Harbour"},
    }
    calls = []
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [registered[name]] if name in registered else [])
    monkeypatch.setattr(propai_catalog, "comparison_building_candidates", lambda _: [])

    def leases(keys, **filters):
        calls.append((keys, filters))
        return {key: {"median": 85000 if key == "cedar" else 70000, "count": 34 if key == "cedar" else 13} for key in keys}

    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    question = "Compare registered annual rent at The Cedar, Harbour House and Canal Court."
    plan = {"requested_action": "project_comparison", "information_source": "market", "task_relation": "new",
            "requested_metrics": ["median_annual_rent", "rental_contract_count"], "evidence_sources": ["leases"],
            "entities": targets("project", "Canal Court", "The Cedar", "Harbour House")}
    turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, plan))
    receipt = turn["retrieval_result"]["_project_market_comparison"]
    assert [project["name"] for project in receipt["projects"]] == ["The Cedar", "Harbour House", "Canal Court"]
    assert calls[0][0] == ["cedar", "harbour", "canal"]
    assert "The Cedar is registered as Cedar Tower" in turn["fast_answer"]
    assert "The Cedar: 34" in turn["fast_answer"]
    memory.update(user_question=question, answer=turn["fast_answer"], retrieval_result=turn["retrieval_result"])
    followup = asyncio.run(run._execute_plan_action("Which of the first and third had higher rent?",
        {"conversation_memory": memory}, {"requested_action": "project_comparison", "information_source": "market",
        "task_relation": "continue", "subject": "shown_projects", "result_mode": "reuse", "result_positions": [1, 3],
        "requested_metric": "median_annual_rent", "evidence_sources": ["leases"]}))
    assert calls[1][0] == ["cedar", "canal"]
    assert "**The Cedar** had the highest median annual rent" in followup["fast_answer"]


@pytest.mark.parametrize(("question", "expected"), [
    ("Compare one- and two-bedroom flats.", [1, 2]),
    ("Compare 3, 4 and 5 bedroom villas.", [3, 4, 5]),
    ("Compare studios and one-bedroom apartments.", [1, 0]),
    ("Use a four-bedroom townhouse instead.", [4]),
])
def test_comparison_bedrooms_retains_coordinated_categories(question, expected):
    assert comparison_bedrooms(question) == expected


def test_project_breakdown_keeps_each_source_and_latest_project_cards(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "area_comparison", "analysis_context": {"areas": [{"name": "Old Area"}]}})
    monkeypatch.setattr(area_comparison, "areas_in", lambda _: [])
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [
        {"name": name, "key": name, "catalog_key": name, "master_project": "New Area"},
    ])
    calls = []

    def sales(**filters):
        calls.append(("sales", filters["bedrooms"], filters["sales_scope"]))
        return {"value": 500000 if filters["bedrooms"] == 1 else 900000, "count": 7}

    def leases(keys, **filters):
        calls.append(("leases", filters["bedrooms"], filters))
        return {"Project A": {"median": 55000, "count": 4}} if filters["bedrooms"] == 1 else {}

    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    question = "Compare Project A and Project B for one- and two-bedroom flats, January through June 2026."
    plan = {"requested_action": "project_comparison", "information_source": "market", "task_relation": "new",
            "evidence_sources": ["sales", "leases"], "home_type": "apartment",
            "entities": targets("project", "Project A", "Project B")}
    turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, plan))
    assert set((source, bed) for source, bed, _ in calls) == {("sales", 1), ("sales", 2), ("leases", 1), ("leases", 2)}
    assert all(filters["date_from"] == "2026-01-01" and filters["date_to"] == "2026-07-01" for _, _, filters in calls)
    assert "| Project A | 1-bedroom | **AED 500,000** | 7 | **AED 55,000** | 4 |" in turn["fast_answer"]
    assert "| Project B | 2-bedroom | **AED 900,000** | 7 | Unavailable | 0 |" in turn["fast_answer"]
    memory.update(user_question=question, answer=turn["fast_answer"], retrieval_result=turn["retrieval_result"])
    shown = asyncio.run(run._execute_plan_action("Show me the projects", {"conversation_memory": memory}, {
        "requested_action": "search", "subject": "unspecified", "information_source": "market", "task_relation": "new",
        "entities": targets("area", "Old Area"),
    }))
    assert [row["name"] for row in shown["structured_summary"]["projects"]] == ["Project A", "Project B"]
    assert "Old Area" not in shown["fast_answer"]
    assert shown["retrieval_result"]["_project_market_comparison"]["bedroom_groups"] == [1, 2]


def test_townhouse_leases_require_exact_catalog_link_before_widening_type(monkeypatch):
    calls = []
    def fetch(sql, params):
        calls.append((sql, params))
        return []
    monkeypatch.setattr(propai_catalog, "fetch", fetch)
    filters = {"bedrooms": 4, "date_from": "2026-01-01", "date_to": "2026-07-01"}
    propai_catalog.area_lease_comparison("Area A", "master", property_type="townhouse", **filters)
    propai_catalog.area_lease_comparison("Area A", "master", property_type="villa", **filters)
    assert "townhouse.location_key = propai_rents.location_key_project" in calls[0][0]
    assert "townhouse" not in calls[1][0]
    assert calls[0][1][-6:] == (4, 4, "townhouse", "townhouse", "2026-01-01", "2026-07-01")


def test_compound_comparison_coalesces_only_a_shared_scope():
    plan = {"requested_action": "project_comparison", "months": 6, "evidence_sources": ["sales"],
            "requested_metrics": ["median_sale_price"], "secondary_actions": ["registered_rents"]}
    leases = {"requested_action": "registered_rents", "months": 6, "evidence_sources": ["leases"],
              "requested_metrics": ["median_annual_rent", "rental_contract_count"]}
    combined = coalesce_market_comparison(plan, [leases])
    assert combined["evidence_sources"] == ["leases", "sales"]
    assert set(combined["requested_metrics"]) == {"median_sale_price", "median_annual_rent", "rental_contract_count"}
    assert not coalesce_market_comparison(plan, [{**leases, "months": 3}])
