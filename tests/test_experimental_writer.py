import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import test_response_generation as writer
from app.answers import response_validation as validation


def fixture():
    prior = {"recent_turns": [{"user_question": "Compare areas", "answer": "old answer"}]}
    prepared = {"use_fast": True, "response_judge_router": {"task_relation": "continue"},
                "response_judge_evidence": {"retrieval_receipts": [
                    {"source": "contextual_sales_comparison", "data": {"count": 42}}]}}
    payload = validation.evaluation_payload("Explain", prior, prepared, "Original 42", "en")
    return payload, prior, prepared


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ACOT_EXPERIMENTAL_WRITER", raising=False)
    assert "skipped" in asyncio.run(writer.compare(fixture()[0], None))


def test_only_complete_ranked_cohorts_allow_clipped_auxiliary_evidence():
    payload, _, prepared = fixture()
    receipt = {"source": "recommendation_project_cohorts", "data": {"projects": [
        {"project": "A", "sales": {"median_aed": 800000}}, {"project": "B"}]}}
    prepared["response_judge_evidence"]["retrieval_receipts"] = [receipt]
    summary = {"projects": [{"name": "A"}, {"name": "B"}]}
    prepared["structured_summary"] = summary
    evidence = payload["evidence"]
    evidence["displayed_and_structured"] = summary
    evidence["bounded_sections"] = ["verified_handler_evidence"]
    evidence["verified_handler_evidence"]["retrieval_receipts"] = [json.loads(json.dumps(receipt))]
    assert writer.writer_input(payload, prepared)["display_order"] == ["A", "B"]
    receipt["data"]["projects"][0]["sales"]["count"] = 5
    assert writer.writer_input(payload, prepared) is None


@pytest.mark.parametrize("case", ["generated", "short", "missing", "conflicts", "bounded", "error"])
def test_skip_without_call(monkeypatch, case):
    monkeypatch.setenv("ACOT_EXPERIMENTAL_WRITER", "1")
    payload, prior, prepared = fixture()
    prepared["use_fast"] = case != "generated"
    payload["one_sentence_requested"] = case == "short"
    if case == "missing":
        payload["evidence"]["verified_handler_evidence"] = {}
    if case == "conflicts":
        payload["deterministic"]["conflicts"] = ["invalid"]
    if case == "bounded":
        payload["evidence"]["bounded_sections"] = ["verified_handler_evidence"]
    payload["evidence"]["lookup_error"] = case == "error"
    assert "skipped" in asyncio.run(writer.compare(payload, None, prepared=prepared, prior=prior))


def test_same_evidence_without_prior_answer(monkeypatch):
    monkeypatch.setenv("ACOT_EXPERIMENTAL_WRITER", "1")
    payload, prior, prepared = fixture()
    client = SimpleNamespace(generate=AsyncMock(return_value="Changed 43"))
    review = AsyncMock(return_value={"verdict": "PASS"})
    monkeypatch.setattr(validation, "review", review)
    output = asyncio.run(writer.compare(payload, client, prepared=prepared, prior=prior))
    prompt = client.generate.call_args.args[0]
    assert "old answer" not in prompt and "Original 42" not in prompt
    assert "Compare areas" in prompt
    assert output["flags"] == ["changed numeric coverage"]
    original, revised = [call.args[0] for call in review.call_args_list]
    assert original["candidate"] == "Original 42" and revised["candidate"] == "Changed 43"
    assert original["evidence"] == revised["evidence"]
    payload["router"]["task_relation"] = "new"
    assert "Compare areas" not in json.dumps(writer.writer_input(payload))


def sales_pair():
    return {"areas": [{"name": "East"}, {"name": "West"}], "status": "verified",
            "scope": {"months": 6, "beds": 0},
            "sales_rows": [{"area": "East", "sales_count": 10, "median_sale_price": 600000},
                           {"area": "West", "sales_count": 7, "median_sale_price": 824999.5}]}


def test_gap_preserves_decimal_direction_and_tie():
    data = sales_pair()
    assert writer._price_gap(data) == {"median_sale_price_gap_aed": "224,999.5",
                                      "higher_median": "West", "lower_median": "East"}
    data["sales_rows"][0]["median_sale_price"] = 824999.5
    assert writer._price_gap(data) == {"median_sale_price_gap_aed": "0",
                                      "higher_median": None, "lower_median": None}


@pytest.mark.parametrize("bad", [None, True, "NaN", "Infinity", -250, 0, "unknown"])
def test_invalid_price_cannot_produce_gap(bad):
    data = sales_pair()
    data["sales_rows"][0]["median_sale_price"] = bad
    assert writer._price_gap(data) is None


def test_comparison_must_match_verified_scope():
    for key, value in [("scope", {}), ("areas", [{"name": "Other"}]), ("status", "unverified")]:
        assert writer._price_gap({**sales_pair(), key: value}) is None


def test_paired_judges_get_same_gap_and_missing_gap_is_flagged_even_on_pass(monkeypatch):
    monkeypatch.setenv("ACOT_EXPERIMENTAL_WRITER", "1")
    _, prior, prepared = fixture()
    prepared["response_judge_evidence"]["retrieval_receipts"][0]["data"] = sales_pair()
    payload = validation.evaluation_payload("Compare", prior, prepared, "Gap AED 224,999.5", "en")
    review = AsyncMock(return_value={"verdict": "PASS"})
    monkeypatch.setattr(validation, "review", review)
    client = SimpleNamespace(generate=AsyncMock(return_value="West is more expensive."))
    result = asyncio.run(writer.compare(payload, client, prepared=prepared, prior=prior))
    assert "missing exact median price gap" in result["flags"]
    assert "224,999.5" in client.generate.call_args.args[0]
    a, b = [call.args[0]["evidence"] for call in review.call_args_list]
    assert a == b and a["verified_analysis"]["price_comparison"]["higher_median"] == "West"
    assert "verified_analysis" not in payload["evidence"]


def test_real_ranking_capture_matches_only_exact_displayed_cohort():
    from app.answers import intent_turns

    rows = [{"name": name, "location_key": key, "price": price, "sales_count": count,
             "price_kind": "recent_sale", "bedroom_min": 1, "bedroom_max": 1}
            for name, key, price, count in [("Elm", "A", 850000, 9), ("Oak", "B", 650000, 4)]]
    ranked = intent_turns.rank_projects(rows, budget_aed=900000, goal="invest", attach_sales=False)
    original = intent_turns.format_ranked_picks
    before = original(ranked, intro="Compare", budget_aed=900000)
    with writer.capture_rankings() as captures:
        assert intent_turns.format_ranked_picks(ranked, intro="Compare", budget_aed=900000) == before
    assert intent_turns.format_ranked_picks is original and captures == [ranked]
    projects = [{"project": i["name"], "project_key": i["row"]["location_key"],
                 "sales": {"median_aed": i["row"]["price"]}} for i in ranked["ranked"]]
    names = [p["project"] for p in projects]
    basis = writer._ranking_basis(captures[0], projects, names)
    assert basis["overall_pick"] == ranked["winner"]["name"]
    assert basis["weighted_factors"] == ranked["used_factors"]
    assert writer._ranking_basis(ranked, projects[::-1], names) is None
    tied = {**ranked, "winner": None, "recommendation": {"tied": names}}
    assert writer._ranking_basis(tied, projects, names)["overall_pick"] is None
    assert writer._ranking_basis({**ranked, "can_rank": False}, projects, names)["overall_pick"] is None
    for change in [{"project_key": "other"}, {"sales": {"median_aed": 1}}]:
        assert writer._ranking_basis(ranked, [{**projects[0], **change}, projects[1]], names) is None


def test_missing_ranking_skips_instead_of_guessing(monkeypatch):
    monkeypatch.setenv("ACOT_EXPERIMENTAL_WRITER", "1")
    payload, prior, prepared = fixture()
    payload["evidence"]["verified_handler_evidence"]["retrieval_receipts"][0]["source"] = "recommendation_project_cohorts"
    result = asyncio.run(writer.compare(payload, None, prepared=prepared, prior=prior))
    assert result["skipped"] == "no matching ranking evidence"


def test_counts_must_stay_with_the_corresponding_projects():
    receipts = [{"source": "recommendation_project_cohorts", "data": {"projects": [
        {"project": "Ash", "registered_leases": {"count": 25}},
        {"project": "Elm", "registered_leases": {"count": 1010}},
        {"project": "Palm"}]}}]
    assert not writer._lease_count_flags("| **Ash** | 25 lease records |\nElm 1,010 lease records", receipts)
    assert len(writer._lease_count_flags("Ash 1,010 lease records\nElm 25 lease records", receipts)) == 2
    assert len(writer._lease_count_flags("Ash 125 lease records\nElm 1,010 sales", receipts)) == 2
