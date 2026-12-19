from datetime import date

import pytest

from app.answers.plan_scope import registered_rent_scope
from app.answers.rental_evidence import rental_evidence_answer
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.mark.parametrize("level", ["master", "area", None])
def test_verified_location_precedes_limit_without_sibling_expansion(monkeypatch, level):
    queries = []
    monkeypatch.setattr(catalog, "exact_sales_area", lambda p: (p, level) if level else None)
    monkeypatch.setattr(catalog, "_official_areas", lambda _: pytest.fail("Unexpected area expansion"))

    def fetch(sql, params):
        queries.append((sql, params))
        return [{"n": 0}] if "count(*)" in sql else []

    monkeypatch.setattr(catalog, "fetch", fetch)
    rental_evidence_answer("Show registered studio contracts", ConversationMemory(None),
                           registered_rents=True, selection={"place": "Motor City", "beds": 0, "limit": 2})
    assert len(queries) == 2
    for sql, params in queries:
        assert ["apartment", "flat"] in params
        assert "lower(btrim(property_type))" in sql
        assert ("upper(btrim(area_name_prop_ai))" in sql) == (level == "area")
        assert ["MOTOR CITY"] in params
    assert queries[1][1][-1] == 2


def test_period_before_coverage_never_becomes_zero(monkeypatch):
    monkeypatch.setattr(catalog, "list_rents", lambda *a, **kw: pytest.fail("Out of coverage query"))
    memory = ConversationMemory(None)
    response = rental_evidence_answer("What about leases?", memory, registered_rents=True,
                                     selection=dict(place="Dubai Marina", beds=3, month=7, year=2025))
    assert all(term in response for term in ("2025-07-01", "2025-07-31", "01 September 2025", "unknown"))
    assert memory.get_dialogue_state()["month"] == 7


def test_covered_part_keeps_home_type_and_dates(monkeypatch):
    def fetch(areas, lo, hi, **kw):
        assert kw["property_types"] == ["villa"] and kw["exact_location"]
        assert kw["contract_from"] == date(2025, 1, 1) and kw["contract_before"] == date(2026, 1, 1)
        return {"listings": [{"title": "Villa", "annual_rent_aed": 120000, "contract_start": "2025-10-03"}]}
    monkeypatch.setattr(catalog, "list_rents", fetch)
    monkeypatch.setattr("app.answers.area_comparison.areas_in", lambda _: [])
    state = dict(action="sales_list", place="Motor City", beds=3, year=2025, sale_property_type="villa")
    selection = registered_rent_scope("Leases there for the same period?",
                                      dict(requested_action="registered_rents", task_relation="switch"), state)
    answer = rental_evidence_answer("Leases?", ConversationMemory(None), registered_rents=True, selection=selection)
    assert "partial coverage" in answer and "120,000" in answer


def test_same_period_uses_saved_calendar_even_if_planner_defaulted_to_rolling(monkeypatch):
    monkeypatch.setattr("app.answers.area_comparison.areas_in", lambda _: [])
    state = dict(action="sales_list", place="Motor City", beds=3, year=2025, month=6)
    plan = dict(requested_action="registered_rents", task_relation="switch", months=12,
                constraints=[dict(field="months", operation="set", value="12")])
    kept = registered_rent_scope("Registered leases there for the same period?", plan, state)
    assert (kept["month"], kept["year"]) == (6, 2025) and "sales_scope" not in kept
    changed = registered_rent_scope("Registered leases there for the last 12 months?", plan, state)
    assert "sales_scope" in changed and "month" not in changed
