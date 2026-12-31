"""A correct records answer that the judge only finds incomplete or repetitive is kept with a caveat, not replaced
by a dead-end reply. Every factual, entity, number and language check still blocks, whatever the verdict label."""
import asyncio
from types import SimpleNamespace

import pytest

from app.answers.response_validation import CHECKS, keep_with_caveat

EVIDENCE = {"response_judge_evidence": {"retrieval_receipts": [
    {"source": "dld_query", "data": {"rows": [{"community": "Harbour District", "sales": 553, "median": 3675000}]}}]}}
ANSWER = "Harbour District recorded 553 registered sales with a median price of AED 3,675,000."


def review(verdict, **failed):
    return {"verdict": verdict, "stage": "response_generation",
            "checks": {**dict.fromkeys(CHECKS, "pass"), **failed}}


@pytest.mark.parametrize("verdict", ["PARTIAL", "FAIL"])
@pytest.mark.parametrize("soft", ["completeness", "repetition"])
def test_supported_answer_survives_a_missing_part_or_repeated_line_under_either_label(verdict, soft):
    assert keep_with_caveat(review(verdict, **{soft: "fail"}), EVIDENCE, ANSWER, "compare two areas")


@pytest.mark.parametrize("field", ["facts", "faithfulness", "hallucinations", "numbers", "entities_and_constraints",
                                   "metric", "context", "relevance", "semantic_correctness", "logical_consistency",
                                   "language"])
def test_an_incomplete_answer_with_any_material_failure_is_still_blocked(field):
    assert not keep_with_caveat(review("FAIL", completeness="fail", **{field: "fail"}), EVIDENCE, ANSWER, "q")


def test_an_incomplete_answer_with_invented_numbers_is_still_blocked():
    invented = ANSWER + " Rents average AED 245,000."
    assert not keep_with_caveat(review("FAIL", completeness="fail"), EVIDENCE, invented, "compare two areas")


def _rescue(monkeypatch, judged, previous_answer=None, previous_status=None):
    import run
    from app.answers import response_validation
    from app.retrieval import dld_query
    from app.retrieval.evidence_capture import record_evidence

    async def answer(*args):
        record_evidence("dld_query", {"spec": {"table": "sales", "mode": "aggregate"},
                                      "rows": [{"community": "Harbour District", "sales": 553, "median": 3675000}]})
        return ANSWER

    async def judge(*args):
        return judged

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(dld_query, "answer", answer)
    monkeypatch.setattr(response_validation, "review", judge)
    memory = SimpleNamespace(
        last_understanding={"requested_action": "area_compare"},
        llm_client=SimpleNamespace(generate_structured=lambda *a: None, generate=lambda *a: None),
    )
    return asyncio.run(run._dld_query_rescue(
        "compare two areas", memory, {"conversation_memory": memory}, "en",
        previous_status or {"verdict": "FAIL"}, previous_answer,
    ))


def test_rescue_keeps_its_existing_rule_that_an_incomplete_records_answer_is_not_delivered(monkeypatch):
    # The records rescue must be fully accepted (see test_incomplete_recovery_cannot_replace_failed_candidate...).
    assert _rescue(monkeypatch, review("FAIL", completeness="fail", usefulness="fail", depth="fail")) is None


def test_rescue_still_rejects_a_factual_failure(monkeypatch):
    assert _rescue(monkeypatch, review("FAIL", completeness="fail", facts="fail")) is None


def test_rescue_does_not_replace_an_existing_limitation_with_a_caveated_answer(monkeypatch):
    previous = "No comparable records are available for the second area."
    assert _rescue(monkeypatch, review("FAIL", completeness="fail"), previous, {"verdict": "VALID_LIMITATION"}) is None


def test_rescue_still_delivers_an_accepted_answer_unchanged(monkeypatch):
    _, delivered, status = _rescue(monkeypatch, review("PASS"))
    assert delivered == ANSWER and status["verdict"] == "PASS"
