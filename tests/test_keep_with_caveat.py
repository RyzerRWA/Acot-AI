import pytest

from app.answers.response_validation import CHECKS, keep_with_caveat

EVIDENCE = {"response_judge_evidence": {"retrieval_receipts": [
    {"source": "propai_sales", "data": {"rows_returned": 8, "query_filters": ["JUMEIRAH VILLAGE CIRCLE"],
                                        "sample": [{"instance_date": "2026-12-02", "amount": 1000000, "rooms": "1 B/R"}]}}]}}
ANSWER = "Latest 8 recorded sales for Jumeirah Village Circle:\n- 2026-12-02: AED 1,000,000, 1 bedroom"
WORDING = {"verdict": "FAIL", "stage": "data_retrieval",
           "checks": {**dict.fromkeys(CHECKS, "pass"), "clarity": "fail"}}


def test_keeps_evidence_backed_answer_when_judge_only_disputes_wording():
    assert keep_with_caveat(WORDING, EVIDENCE, ANSWER, "recent sales in JVC")


def test_factual_rejection_is_not_a_wording_dispute():
    rejected = {"verdict": "FAIL", "stage": "data_retrieval",
                "checks": {"numbers": "pass", "entities_and_constraints": "pass", "facts": "fail"}}
    assert not keep_with_caveat(rejected, EVIDENCE, ANSWER, "recent sales in JVC")


@pytest.mark.parametrize("field", ["facts", "faithfulness", "hallucinations", "logical_consistency",
                                   "semantic_correctness", "metric", "context", "numbers", "entities_and_constraints"])
@pytest.mark.parametrize("result", ["fail", "unverified"])
def test_caveat_cannot_override_a_material_check(field, result):
    review = {**WORDING, "checks": {**WORDING["checks"], field: result}}
    assert not keep_with_caveat(review, EVIDENCE, ANSWER, "recent sales in JVC")


def test_caveat_does_not_override_deterministic_conflicts():
    prepared = {**EVIDENCE, "response_judge_router": {"requested_action": "sales_list", "beds": 2},
                "structured_summary": {"transactions": [{"bedrooms": 1}]}}
    assert not keep_with_caveat(WORDING, prepared, ANSWER, "recent two-bedroom sales in JVC")


def test_supported_partial_can_keep_a_caveat_for_missing_detail():
    review = {"verdict": "PARTIAL", "stage": "response_generation",
              "checks": {**WORDING["checks"], "completeness": "fail"}}
    assert keep_with_caveat(review, EVIDENCE, ANSWER, "recent sales in JVC and payment terms")


def test_blocks_invented_numbers_wrong_filters_or_misread_question():
    assert not keep_with_caveat(WORDING, EVIDENCE, ANSWER + "\n- 2026-11-30: AED 2,345,678", "recent sales in JVC")
    assert not keep_with_caveat({**WORDING, "checks": {"numbers": "fail"}}, EVIDENCE, ANSWER, "q")
    assert not keep_with_caveat({**WORDING, "checks": {"entities_and_constraints": "fail"}}, EVIDENCE, ANSWER, "q")
    assert not keep_with_caveat({**WORDING, "stage": "intent_routing"}, EVIDENCE, ANSWER, "q")


def test_blocks_when_nothing_was_retrieved():
    assert not keep_with_caveat(WORDING, {"response_judge_evidence": {"retrieval_receipts": []}}, ANSWER, "q")
    assert not keep_with_caveat(None, EVIDENCE, ANSWER, "q")
    assert not keep_with_caveat(WORDING, EVIDENCE, "I couldn’t load the evidence for the requested records.", "q")
