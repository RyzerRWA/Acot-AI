"""Market-operation transitions, explicit scope overrides, and repeat-sale evidence."""
import asyncio
from decimal import Decimal
import pytest
import run
from app.answers import area_comparison, analytical_context
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.fixture
def session(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "place": "Arjan", "catalog_place_level": "master", "budget_aed": 900000})
    calls = []
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [a for a in ("Arjan", "Business Bay", "JVC") if a.casefold() in q.casefold()])
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda a: (a, "master"))
    monkeypatch.setattr(run, "_outside_dubai_market_reply", lambda q: "Dubai only" if "London" in q else None)
    def read(**kw):
        calls.append(kw)
        return {"count": 42, "value": Decimal(1100000), "last_sale": "2026-12-01"}
    monkeypatch.setattr(catalog, "latest_sales", read)
    monkeypatch.setattr(run, "record_evidence", lambda *a: None)
    return memory, calls


def execute(memory, question, action="sales_stat", metric="market_activity", **kw):
    decision = {"route": "delegate", "requested_action": action, "requested_metric": metric,
                "information_source": "market", "subject": "area", "task_relation": "new", **kw}
    return asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, decision))


@pytest.mark.parametrize("level", ["master", None])
def test_market_activity_inherits_verified_area_after_search(session, level):
    mem, calls = session
    mem.set_dialogue_state({"action": "search", "place": "Arjan", "catalog_place_level": level, "budget_aed": 900000})
    turn = execute(mem, "How active has the resale market been lately?", constraints=[{"field": "sale_segment", "operation": "set", "value": "repeat_sales"}], months=3)
    assert "42" in turn["fast_answer"] and "1,100,000" in turn["fast_answer"]
    assert "repeat sales" in turn["fast_answer"]
    assert calls[0]["place"] == "Arjan" and calls[0]["catalog_place_level"] == "master"
    assert calls[0]["months"] == 3 and calls[0]["sales_scope"] == {"repeat_sales": True}
    assert "max_price" not in calls[0]  # a new operation is not a browse-budget edit


def test_repeat_filter_survives_bedroom_count_period_and_median(session):
    mem, calls = session
    execute(mem, "How active is the resale market?", months=3)
    execute(mem, "Only one-bedroom apartments", "sales_count", "sale_count", beds=1, home_type="apartment", task_relation="continue")
    execute(mem, "Count the last six months", "sales_count", "sale_count", months=6, task_relation="continue")
    turn = execute(mem, "What did buyers typically pay?", "sales_stat", "median_sale_price", task_relation="continue")
    assert len(calls) == 4
    assert all(c["sales_scope"]["repeat_sales"] is True for c in calls)
    assert [c["months"] for c in calls] == [3, 3, 6, 6]
    assert all(c["bedrooms"] == 1 and c["property_type"] == "apartment" for c in calls[1:])
    assert "repeat sales" in turn["fast_answer"]
    assert mem.get_dialogue_state()["sales_scope"]["repeat_sales"] is True


def test_explicit_other_area_not_overwritten_by_implicit_context(session):
    mem, calls = session
    execute(mem, "Sales activity in Business Bay", months=3)
    assert calls[0]["place"] == "Business Bay"
    assert "sales_scope" not in calls[0]


def test_outside_market_does_not_inherit_dubai_area(session):
    mem, calls = session
    turn = execute(mem, "Sales activity in London", months=3)
    assert not calls and "Dubai only" in turn["fast_answer"]


def test_explicit_all_sales_clears_repeat_scope(session):
    mem, calls = session
    execute(mem, "Resale market activity", months=3)
    execute(mem, "Include all recorded sales", "sales_count", "sale_count", task_relation="continue",
            constraints=[{"field": "sale_segment", "operation": "clear", "value": "all_sales"}])
    assert calls[0]["sales_scope"]["repeat_sales"]
    assert "sales_scope" not in calls[1]
    assert mem.get_dialogue_state()["sales_scope"] is None


def test_same_scope_comparison_retains_repeat_sales(session):
    mem, calls = session
    execute(mem, "Resale activity", months=6, beds=1, home_type="apartment")
    turn = execute(mem, "Compare those figures with JVC", "area_comparison", "sale_statistics", task_relation="continue")
    assert {c["place"] for c in calls[-2:]} == {"Arjan", "JVC"}
    assert all(c["sales_scope"]["repeat_sales"] and c["months"] == 6 for c in calls[-2:])
    assert "recorded repeat sales only" in turn["fast_answer"]
    scope = mem.get_dialogue_state()["analysis_context"]["scope"]
    assert "repeat sales" not in analytical_context.scope_label(scope, rental=True)


def test_repeat_sales_predicate_requires_recorded_history():
    clauses, _ = catalog._cohort_sales_scope({"repeat_sales": True}, None)
    assert "num_times_sold >= 2" in clauses
    assert "last_sale_date < instance_date" in clauses
    assert not any("development_status" in c for c in clauses)
    all_clauses, _ = catalog._cohort_sales_scope({}, None)
    assert "num_times_sold >= 2" not in all_clauses
