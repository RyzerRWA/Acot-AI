import asyncio

import pytest

import run
from app.retrieval import propai_catalog
from app.retrieval.evidence_capture import capture_evidence


@pytest.mark.parametrize("metric, kind, constraints, expected_beds", [
    ("gross_yield", None, [], None),
    (None, "best_yield", [], None),
    ("gross_yield", "best_yield", [{"field": "bedrooms", "operation": "set", "value": "2"}], 2),
])
def test_planned_yield_ranking_uses_sales_and_rent_evidence(monkeypatch, metric, kind, constraints, expected_beds):
    rows = [{"place": "Area A", "price": 800000, "rent": 64000, "yield_pct": 8.0, "sales": 120, "rents": 250}]
    calls = []

    def rank(kind, *, beds, limit):
        calls.append((kind, beds, limit))
        return rows

    monkeypatch.setattr(propai_catalog, "area_ranking", rank)
    decision = {"requested_action": "area_rank", "requested_metric": metric, "kind": kind,
                "place": "Dubai", "constraints": constraints, "record_limit": 5}
    with capture_evidence() as evidence:
        turn = asyncio.run(run._execute_plan_action("Rank the areas", {"conversation_memory": None}, decision))

    assert calls == [("best_yield", expected_beds, 5)]
    assert "**8.0%**" in turn["fast_answer"]
    assert "different homes" in turn["fast_answer"]
    assert evidence[0]["data"]["rows"] == rows
    assert evidence[0]["data"]["scope"]["bedrooms"] == expected_beds


@pytest.mark.parametrize("decision_patch, limited", [
    ({"months": 6}, True),
    ({"place": "Area A"}, True),
    ({"home_type": "villa"}, True),
    ({"constraints": [{"field": "budget_aed", "operation": "lte", "value": "1000000"}]}, True),
    ({"requested_metric": "rental_contract_count"}, False),
    ({"requested_metric": "net_yield"}, False),
])
def test_default_gross_yield_ranking_does_not_substitute_scope_or_metric(monkeypatch, decision_patch, limited):
    def unexpected(*args, **kwargs):
        pytest.fail("The default gross yield ranker cannot answer this request")

    monkeypatch.setattr(propai_catalog, "area_ranking", unexpected)
    decision = {"requested_action": "area_rank", "requested_metric": "gross_yield", **decision_patch}
    turn = asyncio.run(run._execute_plan_action("Rank the areas", {"conversation_memory": None}, decision))
    if limited:
        assert "requested filters" in turn["fast_answer"]
    else:
        assert turn is None
