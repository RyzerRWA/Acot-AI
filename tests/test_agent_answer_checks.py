"""Ordinary questions and correct answers must pass the calculator and the answer checks untouched."""
import asyncio

import pytest

from app.agent import calculate, loop, tools


@pytest.mark.parametrize("question, service, maintenance", [
    ("Price AED 1,000,000, rent AED 80,000, service charge AED 12,000", 12000, None),
    ("price 1000000 rent 80000 service charge 12000", 12000, None),
    ("rent 80,000, 12,000 service charges and 3,000 maintenance", 12000, 3000),
    ("rent 80,000, service charges of 12k, maintenance: 3,000", 12000, 3000),
    ("rent 80,000, service charge 18 per sq ft, 900 sq ft", None, None),
    ("rent 80,000, service charge 1,000 per month", None, None),
    ("rent 80,000, service charge 12,000 per year", 12000, None),
])
def test_the_rent_is_never_read_as_a_cost(question, service, maintenance):
    found = calculate._stated_costs(question)
    assert (found.get("service_charge_aed"), found.get("maintenance_aed")) == (service, maintenance)


def test_net_yield_from_an_ordinary_question():
    out = calculate._yield({"price": 1000000, "annual_rent": 80000},
                           {"question": "Price AED 1,000,000, rent AED 80,000, service charge AED 12,000. Net yield?"})
    assert out["net_yield_pct"] == 6.8
    rate = calculate._yield({"price": 1000000, "annual_rent": 80000},
                            {"question": "Rent 80,000, service charge 18 per sq ft. Net yield?"})
    assert "net_yield_pct" not in rate and "not included" in rate["note"]


ROWS = [{"community": "JVC", "rent_per_sqft": 88.4, "price_per_sqft": 1210.2, "gross_yield_pct": 7.3},
        {"community": "Arjan", "rent_per_sqft": 79.3, "price_per_sqft": 1120.6, "gross_yield_pct": 7.08}]


def test_a_correct_yield_answer_with_thousands_separators_is_left_alone():
    answer = "JVC yields 7.3%: AED 88.4 rent per sq ft / AED 1,210.2 price per sq ft."
    ctx = {"question": "Best yield?", "yield_rows": ROWS}
    assert loop.evidence_problems(answer, ctx) == []
    assert loop.pin_yield_basis(answer, ctx) == answer  # Arjan is not mentioned, so it is not added


def test_rounded_rates_are_restored_without_touching_other_figures():
    answer = "JVC yields 7.3%: AED 88 per sq ft / AED 1,210 per sq ft, from 88 sales and AED 88,000 rent."
    assert loop.pin_yield_basis(answer, {"yield_rows": ROWS}) == (
        "JVC yields 7.3%: AED 88.4 per sq ft / AED 1,210.2 per sq ft, from 88 sales and AED 88,000 rent.")


def test_percentages_are_a_payment_plan_only_when_the_question_is_about_one():
    answer = "These areas fit."
    assert loop.evidence_problems(answer, {"question": "Which areas give 6%, 7% or 8% yield?"}) == []
    for question in ("Payment plan of 20%, 50% and 40%?", "20% on booking, 50% during construction, 40% on handover"):
        assert any("110%" in p for p in loop.evidence_problems(answer, {"question": question}))


def test_the_users_figure_may_be_written_another_way():
    for written in ("AED 850K", "AED 850,000", "AED 0.85M"):
        assert loop.evidence_problems(f"12 projects under {written}.", {"question": "Projects under AED 850k"}) == []


def test_a_shop_or_office_nearby_is_not_a_commercial_search():
    for question in ("1-bed rent near shops in JVC", "1-bed close to my office", "studio 10 minutes from the office",
                     "2-bed with shops nearby"):
        assert not tools._asks_commercial(question), question
    for question in ("Compare studios, 1-beds and shops", "Offices near the metro", "office for rent in JLT"):
        assert tools._asks_commercial(question), question


def test_a_sales_lookup_after_a_contract_split_is_not_called_contracts(monkeypatch):
    from tests.test_agent_complete_data import _records_mocks

    _records_mocks(monkeypatch, [], [{"metric_1_count_none": 12}])
    out = asyncio.run(tools._records_query(
        {"mode": "aggregate", "table": "sales", "places": [], "metrics": [{"fn": "count", "field": "none"}]},
        {"question": "And the sales?", "contract_types_split": True}))
    assert "all_contracts" not in out
