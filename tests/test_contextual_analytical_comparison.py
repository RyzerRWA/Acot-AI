"""End-to-end executor/state checks for an aggregate-to-comparison conversation.

Mock catalog and lease reads; no live credentials or provider required.
"""
import asyncio
from decimal import Decimal

import pytest
import run
from app.answers import analytical_context as analysis, area_comparison
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.fixture
def session(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "sales_count", "place": "Dubai Marina", "catalog_place_level": "master",
                               "beds": 2, "sale_property_type": "apartment", "sales_window": {"months": 3},
                               "last_result": {"count": 132}, "limit": 8,
                               "displayed_sales": {"place": "Dubai Marina", "records": [{"price": 888888}]}})
    calls = []
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [a for a in ("Dubai Marina", "Business Bay", "Arjan") if a.casefold() in q.casefold()])
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda a: (a, "master"))
    def read(**kwargs):
        calls.append(kwargs)
        return {"count": 132 if kwargs["place"] == "Dubai Marina" else 200,
                "value": Decimal("2550000") if kwargs["place"] == "Dubai Marina" else Decimal("3000000"),
                "last_sale": "2026-12-01"}
    monkeypatch.setattr(catalog, "latest_sales", read)
    monkeypatch.setattr(run, "record_evidence", lambda *args: None)
    return memory, calls


def execute(memory, question, action, metric=None, **kwargs):
    decision = {"route": "delegate", "requested_action": action, "requested_metric": metric,
                "information_source": "market", "task_relation": "continue", "subject": "area", **kwargs}
    result = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, decision))
    if result is not None:
        memory.update(user_question=question, answer=result.get("fast_answer"), retrieval_result=result.get("retrieval_result"))
    return result


@pytest.mark.parametrize("period", ["month", "quarter", "year"])
def test_regroup_previous_pair_without_filter_edits(session, monkeypatch, period):
    memory, calls = session
    execute(memory, "Compare those figures with Business Bay", "area_comparison", "sale_statistics")
    previous = memory.get_dialogue_state()["analysis_context"]
    calls.clear()

    def grouped(**kwargs):
        calls.append(kwargs)
        return {"count": 12, "value": 850000, "periods": [
            {"period": "2026-01-01", "n": 12, "value": 850000}]}

    monkeypatch.setattr(catalog, "latest_sales", grouped)
    turn = execute(memory, f"Split those results by {period}", "area_comparison", "median_sale_price",
                   requested_metrics=["sale_count", "median_sale_price"], sales_group_by=period)
    assert {c["place"] for c in calls} == {"Dubai Marina", "Business Bay"}
    assert all(c["sales_group_by"] == period and c["months"] == 3 and c["bedrooms"] == 2
               and c["property_type"] == "apartment" for c in calls)
    assert memory.get_dialogue_state()["analysis_context"]["scope"] == previous["scope"]
    assert turn["fast_answer"].count("12 / 850,000") == 2


def test_reject_incomplete_periods_before_rendering():
    with pytest.raises(ValueError, match="Incomplete comparison"):
        analysis.sales_comparison_rows([("Central", "master")], {}, lambda **kw: {
            "count": 10, "value": 500000, "periods": [{"period": "2026-01-01", "n": 9, "value": 500000}]
        }, period="month")


@pytest.mark.parametrize("action", ["area_comparison", "sales_list"])
def test_contextual_comparison_queries_both_full_cohorts(session, action):
    memory, calls = session
    result = execute(memory, "Compare those figures with Business Bay", action, "sale_statistics")
    assert "132" in result["fast_answer"] and "200" in result["fast_answer"]
    assert "2,550,000" in result["fast_answer"] and "3,000,000" in result["fast_answer"]
    assert len(calls) == 2
    assert {c["place"] for c in calls} == {"Dubai Marina", "Business Bay"}
    assert all(c["bedrooms"] == 2 and c["property_type"] == "apartment" and c["months"] == 3 for c in calls)
    assert all(c["statistic"] == "median" and "limit" not in c for c in calls)
    state = memory.get_dialogue_state()
    assert state["action"] == "area_comparison" and state["displayed_sales"] is None
    assert state["analysis_context"]["latest_kind"] == "sales"
    assert not result["structured_summary"].get("transactions")


def compare(memory):
    return execute(memory, "Compare those figures with Business Bay", "area_comparison", "sale_statistics")


def test_explicit_community_comparison_and_explanation_use_verified_scope(session, monkeypatch):
    memory, calls = session
    initial = "Compare median sale prices for one-bedroom apartments in Arjan, Business Bay and Dubai Marina."
    decision = {"route": "delegate", "requested_action": "area_comparison", "requested_metric": "median_sale_price",
                "information_source": "market", "task_relation": "new", "subject": "area",
                "evidence_sources": ["sales"], "beds": 1, "home_type": "apartment", "months": 6,
                "entities": [{"kind": "area", "role": "target", "name": "Marina"}]}
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: ("Dubai Marina" if name == "Marina" else name, "master"))
    monkeypatch.setattr(catalog, "known_dubai_label", lambda name: "Dubai Marina" if name == "Marina" else name)
    read = catalog.latest_sales

    def sales(**filters):
        row = read(**filters)
        return {**row, "value": Decimal("3000000.50")} if filters["place"] == "Arjan" else row

    monkeypatch.setattr(catalog, "latest_sales", sales)
    result = asyncio.run(run._execute_plan_action(initial, {"conversation_memory": memory}, decision))
    assert [call["place"] for call in calls] == ["Dubai Marina", "Business Bay", "Arjan"]
    assert all(call["bedrooms"] == 1 and call["months"] == 6 and call["property_type"] == "apartment" for call in calls)
    assert "had the lowest typical recorded sale price" in result["fast_answer"]
    assert "AED 3,000,000.5" in result["fast_answer"]
    memory.update(user_question=initial, answer=result["fast_answer"], retrieval_result=result["retrieval_result"])
    saved = memory.get_dialogue_state()["analysis_context"]
    followup = "What do those differences mean for my budget?"
    review = {"route": "delegate", "requested_action": "area_comparison", "requested_metric": "explain_comparison",
              "information_source": "conversation", "task_relation": "review",
              "entities": [{"kind": "area", "role": "reference", "name": "Marina"}]}
    result = asyncio.run(run._execute_plan_action(followup, {"conversation_memory": memory}, review))
    assert "Dubai Marina" in result["fast_answer"] and "AED 2,550,000" in result["fast_answer"]
    assert "1-bedroom, apartment, last 6 months" in result["fast_answer"]
    assert "AED 3,000,000.5" in result["fast_answer"]
    assert len(calls) == 3
    assert memory.get_dialogue_state()["analysis_context"] == saved


@pytest.mark.parametrize("period", [
    {"months": 12},
    {"constraints": [
        {"field": "from_date", "operation": "set", "value": "2026-01-01"},
        {"field": "to_date", "operation": "set", "value": "2026-06-30"},
    ]},
])
def test_saved_comparison_bedroom_edit_preserves_other_filters_and_requeries_all_areas(session, period):
    memory, calls = session
    initial = "Compare recorded sale prices in Business Bay, Arjan and Dubai Marina."
    decision = {"route": "delegate", "requested_action": "area_comparison", "requested_metric": "median_sale_price",
                "information_source": "market", "task_relation": "new", "subject": "area",
                "evidence_sources": ["sales"], "beds": 2, "home_type": "apartment", **period}
    first = asyncio.run(run._contextual_analysis_turn(initial, {"conversation_memory": memory}, decision))
    assert first and len(calls) == 3
    assert "Source: Dubai Land Department sale records." in first["fast_answer"]
    prior = memory.get_dialogue_state()["analysis_context"]
    change = {**decision, "task_relation": "continue", "beds": 1,
              "constraints": [{"field": "bedrooms", "operation": "set", "value": "1"}]}
    change.pop("months", None)
    revised = asyncio.run(run._contextual_analysis_turn(
        "How do one-bedroom homes compare in those same areas?", {"conversation_memory": memory}, change,
    ))
    assert revised and len(calls) == 6
    assert "Source: Dubai Land Department sale records." not in revised["fast_answer"]
    assert calls[3:] == [{**call, "bedrooms": 1} for call in calls[:3]]
    saved = memory.get_dialogue_state()["analysis_context"]
    assert saved["areas"] == prior["areas"]
    assert saved["scope"] == {**prior["scope"], "bedrooms": 1}
    changed_target = {**change, "entities": [{"kind": "area", "name": "Downtown Dubai", "role": "target"}]}
    assert asyncio.run(run._contextual_analysis_turn(
        "Compare with Downtown Dubai instead.", {"conversation_memory": memory}, changed_target,
    )) is None
    assert len(calls) == 6


def test_net_income_followup_reuses_pair_and_charts_only_gross_rent(session, monkeypatch):
    memory, calls = session
    compare(memory)
    rent_calls = []
    def rents(*args):
        rent_calls.append(args)
        return [{"leases": 30, "median_rent": Decimal(150000)}, {"leases": 60, "median_rent": Decimal(125000)}]
    monkeypatch.setattr(run, "_unit_market_rows", rents)
    result = execute(memory, "Which would generate better rental income after expenses?", "area_comparison", "net_income")
    assert rent_calls == [([("Dubai Marina", "master"), ("Business Bay", "master")], 2, None, None, 3, None, None)]
    assert "150,000" in result["fast_answer"] and "125,000" in result["fast_answer"] and "25,000" in result["fast_answer"]
    assert "actual net income requires" in result["fast_answer"]
    assert memory.get_dialogue_state()["analysis_context"]["status"] == "gross_rent_only"
    chart = execute(memory, "Show those figures in a chart", "chart")
    bars = chart["structured_summary"]["chart"]["bars"]
    assert [b["value"] for b in bars] == [150000, 125000]
    assert "gross" in chart["structured_summary"]["chart"]["title"]
    net_chart = execute(memory, "Show net income in a chart", "chart", "net_income")
    assert not net_chart["structured_summary"].get("chart")
    assert len(calls) == 2  # neither the rental followup nor charts requery old sales


def test_missing_rents_do_not_fall_back_to_sale_chart(session, monkeypatch):
    memory, _ = session
    compare(memory)
    monkeypatch.setattr(run, "_unit_market_rows", lambda *a: [{"leases": 0, "median_rent": None}] * 2)
    execute(memory, "Which has better net income?", "area_comparison", "net_income")
    result = execute(memory, "Chart those figures", "chart")
    assert not result["structured_summary"].get("chart")
    assert "not have verified net-income" in result["fast_answer"]


def test_comparison_edit_preserves_unchanged_filters(session):
    memory, calls = session
    result = execute(memory, "Compare those figures with Business Bay for studios instead", "area_comparison", "sale_statistics",
                     beds=0, constraints=[{"field": "bedrooms", "operation": "set", "value": "0"}])
    assert result and all(c["bedrooms"] == 0 and c["months"] == 3 and c["property_type"] == "apartment" for c in calls)


def test_unsupported_comparison_filter_is_not_dropped(session):
    memory, calls = session
    result = execute(memory, "Compare those figures with Business Bay, only vacant units", "area_comparison", "sale_statistics",
                     constraints=[{"field": "vacant", "operation": "set", "value": "true"}])
    assert not calls
    assert "cannot apply" in result["fast_answer"]


def test_new_unrelated_turn_clears_implicit_comparison(session):
    memory, _ = session
    compare(memory)
    memory.update(user_question="What is the handover date of Example Tower?", answer="Not verified", retrieval_result={})
    assert analysis.active_analysis(memory.get_dialogue_state()) is None


def test_explicit_sales_count_chart_uses_full_aggregates(session):
    memory, calls = session
    compare(memory)
    result = execute(memory, "Chart the number of sales", "chart", "sale_count")
    assert result["structured_summary"]["chart"]["unit"] == "count"
    assert [b["value"] for b in result["structured_summary"]["chart"]["bars"]] == [132, 200]
    assert len(calls) == 2


def test_separate_new_browse_and_financial_comparison_not_absorbed(session):
    memory, _ = session
    state = memory.get_dialogue_state()
    assert not analysis.wants_scoped_comparison("Show me sales in Business Bay", state, {"requested_action": "sales_list"})
    assert not analysis.wants_scoped_comparison("Compare Arjan and JVC for net income", state,
        {"requested_action": "area_comparison", "requested_metric": "net_income", "task_relation": "new"})
    assert not analysis.wants_scoped_comparison("Compare those figures and give me today's date", state,
        {"requested_action": "area_comparison", "secondary_actions": ["calendar_date"]})


def test_query_failure_is_not_replaced_by_sample(session, monkeypatch):
    memory, _ = session
    def fail(**kwargs):
        raise RuntimeError("Test unavailable")
    monkeypatch.setattr(catalog, "latest_sales", fail)
    result = compare(memory)
    assert result["timing_ms"]["evidence_lookup_error"] is True
    assert not result["structured_summary"].get("transactions")
    chart = execute(memory, "Chart those figures", "chart")
    assert not chart["structured_summary"].get("chart")


def test_memory_normalization_copies_and_clears_comparison(session):
    memory, _ = session
    compare(memory)
    state = memory.get_dialogue_state()
    state["analysis_context"]["areas"].clear()
    assert len(memory.get_dialogue_state()["analysis_context"]["areas"]) == 2
    memory.clear()
    assert memory.get_dialogue_state()["analysis_context"] is None


def test_chart_refuses_changed_cohort(session):
    memory, calls = session
    compare(memory)
    result = execute(memory, "Chart those figures for 3 bedrooms", "chart", "sale_count", beds=3)
    assert not result["structured_summary"].get("chart")
    assert "changes the previous scope" in result["fast_answer"]
    assert len(calls) == 2


def test_legacy_median_keeps_verified_count_cohort(session, monkeypatch):
    memory, _ = session
    monkeypatch.setattr(catalog, "project_named_in_question", lambda *a: None)
    monkeypatch.setattr(catalog, "place_named", lambda *a: None)
    monkeypatch.setattr(catalog, "resolve_dubai_place", lambda a: a)
    monkeypatch.setattr(run, "extract_place", lambda *a: None)
    monkeypatch.setattr(run, "_transaction_place", lambda *a: None)
    monkeypatch.setattr(run, "_active_projects", lambda *a: [])
    monkeypatch.setattr(run, "parse_bedrooms", lambda *a: [])
    monkeypatch.setattr(run, "parse_budget_aed", lambda *a: None)
    from app.answers import sales_window, intent_route
    monkeypatch.setattr(sales_window, "sales_window", lambda *a, **kw: {})
    monkeypatch.setattr(intent_route, "_property_type_from_text", lambda *a: None)
    calls = []
    def scoped(question, mem, **kwargs):
        calls.append((mem.get_dialogue_state(), kwargs))
        return {"fast_answer": "Scoped median"}
    monkeypatch.setattr(run, "_execute_sales_from_state", scoped)
    answer = run._cheapest_sale_turn("What's the typical selling price?", slots={"stat": "median", "months": 3}, conversation_memory=memory)
    assert answer["fast_answer"] == "Scoped median"
    state, options = calls[0]
    assert state["beds"] == 2 and state["sale_property_type"] == "apartment" and state["sales_window"] == {"months": 3}
    assert state["place"] == "Dubai Marina" and state["catalog_place_level"] == "master"
    assert options == {"strict_scope": True, "statistic": "median"}
