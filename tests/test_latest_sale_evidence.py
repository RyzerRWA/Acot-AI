"""Regression tests for the newest-record contract (mocked evidence, not a live DB)."""
from datetime import date
import asyncio
import pytest
from app.answers.latest_sale_evidence import record_scope, render_record

TODAY = date(2026, 12, 3)
ROW = {"transaction_id": "fixture-001", "date": "2026-12-01", "price": 2200000,
       "project": "Example Tower", "bedrooms": 2, "size_sqft": 1200,
       "development_status": "Existing"}


def test_latest_record_identity_and_date_gap():
    filters = record_scope({"ready": True, "beds": 2, "home_type": "apartment"}, TODAY)
    assert filters["sales_scope"] == {"date_to": "2026-12-04", "status": "Existing"}
    assert filters["include_record_identity"] and filters["bedrooms"] == 2
    answer, evidence = render_record("Dubai Hills", ROW, TODAY, filters)
    assert all(t in answer for t in ("fixture-001", "2,200,000", "2026-12-01", "2 calendar days", "not proof of the ingestion delay"))
    assert evidence["sale"] == ROW and evidence["record_date_gap_days"] == 2


@pytest.mark.parametrize("row", [None, {**ROW, "date": "2026-12-05"}, {**ROW, "transaction_id": None}, {**ROW, "development_status": "Off-Plan"}])
def test_invalid_record_does_not_claim_freshness(row):
    text, evidence = render_record("Dubai Hills", row, TODAY, record_scope({"ready": True}, TODAY))
    assert evidence is None and "couldn’t verify" in text


def test_no_unrequested_ready_filter():
    assert "status" not in record_scope({}, TODAY)["sales_scope"]


def test_conflicting_or_unsupported_filter_not_silently_dropped():
    with pytest.raises(ValueError):
        record_scope({"constraints": [{"field": "developer", "operation": "set", "value": "Example"}]}, TODAY)
    with pytest.raises(ValueError):
        record_scope({"year": 2026, "months": 3}, TODAY)


def test_record_executor_uses_exact_area_and_one_row(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory
    from app.answers import turn_resolve
    from app.retrieval import propai_catalog as catalog
    calls = []
    monkeypatch.setattr(turn_resolve, "market_today", lambda: TODAY)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "master"))
    def read(**kw):
        calls.append(kw)
        return {"sales": [ROW]}
    monkeypatch.setattr(catalog, "latest_sales", read)
    monkeypatch.setattr(run, "record_evidence", lambda *a: None)
    turn = asyncio.run(run._execute_plan_action("Give the latest completed-property sale in Dubai Hills", {"conversation_memory": ConversationMemory()}, {"requested_action": "data_freshness", "requested_metric": "latest_sale_record", "place": "Dubai Hills", "subject": "area", "ready": True}))
    assert calls[0]["limit"] == 1 and calls[0]["place"] == "Dubai Hills"
    assert calls[0]["sales_scope"]["status"] == "Existing"
    assert turn["action_status"] == "verified" and "2,200,000" in turn["fast_answer"]
