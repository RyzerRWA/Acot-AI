"""ACOT must tell "over the entire data" from "no period stated" (which means the last 12 months)."""
from datetime import date, datetime, timedelta, timezone

import pytest

import run
from app.answers.plan_scope import ALL_TIME_START, date_scope, exact_period_note
from app.answers.sales_window import asks_all_time, sales_window
from app.retrieval import dld_query, propai_catalog as catalog


@pytest.mark.parametrize("question", [
    "median price in Skyflame 1 all time", "average price over the entire data", "show sales across all years",
    "use the entire sales history", "median rent for the full rental history", "prices since the beginning",
    "over the entire data instead of only last 12 months", "not just the last 12 months, all sales data",
])
def test_all_time_wording(question):
    assert asks_all_time(question)
    assert sales_window(question) == {}
    scope = date_scope(question, {"months": 12}, {}, carry=False)
    assert scope["date_from"] == ALL_TIME_START.isoformat()
    assert "all recorded years" in exact_period_note(scope)


@pytest.mark.parametrize("question", [
    "median price in Skyflame 1", "sales in the last 12 months", "all sales data for the last 6 months",
    "full details of Skyflame 1", "complete data for 2025", "recent sales", "all sales in Arjan",
])
def test_other_questions_keep_their_period(question):
    assert not asks_all_time(question)
    assert date_scope(question, {}, {}, carry=False) is None


def test_all_time_replaces_the_period_of_the_previous_question():
    before = {"sales_scope": {"date_from": "2025-12-01", "date_to": "2026-12-01"}}
    assert date_scope("and over the entire data?", {}, before, carry=True)["date_from"] == ALL_TIME_START.isoformat()
    after = {"sales_scope": date_scope("all time", {}, {}, carry=False)}
    assert date_scope("last 12 months", {"months": 12}, after, carry=True) is None


def test_scope_line_names_all_time():
    spec = {"table": "sales", "places": ["JVC"], "date_from": "1998-01-01", "filters": []}
    assert "all recorded years, up to 4 Dec 2026" in dld_query.describe(spec, date(2026, 12, 4))
    assert "(last 12 months)" in dld_query.describe({**spec, "date_from": None}, date(2026, 12, 4))


def _link(name, minutes_ago):
    signed = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    return f"https://prop-ai-x.s3.amazonaws.com/a/{name}?X-Amz-Date={signed:%Y%m%dT%H%M%SZ}&X-Amz-Expires=3600"


@pytest.mark.parametrize("minutes, asked", [(10, 0), (58, 1), (5000, 1)])
def test_document_link_asks_only_when_the_saved_one_has_run_out(monkeypatch, minutes, asked):
    calls = []
    fresh = _link("plan.pdf", 0)
    monkeypatch.setattr(catalog, "fetch", lambda *_: [{"payload": {"docs_floorplans": [_link("plan.pdf", minutes)]}}])
    monkeypatch.setattr(catalog, "_live_project_details", lambda key: calls.append(key) or {"docs_floorplans": [fresh]})
    url = catalog.project_document_link("K", "plan.pdf")
    assert len(calls) == asked and (url == fresh) == bool(asked)


def test_unknown_document_never_costs_a_request(monkeypatch):
    monkeypatch.setattr(catalog, "fetch", lambda *_: [{"payload": {"docs_brochure": [_link("a.pdf", 90)]}}])
    monkeypatch.setattr(catalog, "_live_project_details", lambda key: pytest.fail("asked Prop-AI"))
    assert catalog.project_document_link("K", "../secret") is None


def test_an_empty_answer_never_wipes_saved_details(monkeypatch):
    import httpx
    from app.database import postgres

    sql = []
    monkeypatch.setattr(httpx, "get", lambda *_a, **_k: httpx.Response(404))
    monkeypatch.setattr(postgres, "execute", lambda text, *_: sql.append(text))
    assert catalog._live_project_details("K") == {}
    assert "where excluded.payload <> '{}'::jsonb" in sql[0]


def test_whole_buildings_and_penthouses_are_named_in_sale_answers():
    building = {"date": "2004-12-13", "price": 90_000_000, "bedrooms": None, "size_sqft": 34024, "property_type": "Building"}
    penthouse = {"date": "2026-10-02", "price": 9_910_523, "bedrooms": 99, "size_sqft": 5489, "property_type": "Unit"}
    assert "whole building" in run._sale_line(building)
    assert "penthouse" in run._sale_line(penthouse) and "99" not in run._sale_line(penthouse)
    table = run._sale_entries([building, penthouse])
    assert "Whole building" in table and "Penthouse" in table and "99 bedrooms" not in table
