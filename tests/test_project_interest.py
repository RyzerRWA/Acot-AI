import os

os.environ.setdefault("SUMMARY_AICREDITS_API_KEY", "test")
os.environ.setdefault("SUMMARY_AICREDITS_BASE_URL", "http://localhost")

from app.intelligence.project_interest_llm import clean  # noqa: E402


def test_clean_keeps_good_fields_and_tiers():
    out = clean({"score": "8.44", "budget": " AED 1.2M ", "intents": ["Booking", 3, ""], "purpose": ""})
    assert out["score"] == 8.4 and out["tier"] == "hot"
    assert out["budget"] == "AED 1.2M" and out["purpose"] is None
    assert out["intents"] == ["Booking"]


def test_clean_clamps_and_rejects():
    assert clean({"score": 42})["score"] == 10.0
    assert clean({"score": "high"}) is None
    assert clean(None) is None
