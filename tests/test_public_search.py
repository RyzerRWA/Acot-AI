import asyncio
import json
from types import SimpleNamespace

import pytest

import run
from app.answers import response_validation
from app.retrieval import web_context


def test_public_search_only_when_our_records_could_not_answer(monkeypatch):
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    calls = []
    monkeypatch.setattr(web_context, "public_answer", lambda q: calls.append(q))
    answered = asyncio.run(run._public_search_turn("q", None, {}, "en", {"verdict": "PASS"}, "JVC had 782 sales."))
    assert answered is None and calls == []  # an accepted answer from our data is never replaced


def test_public_search_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "0")
    assert asyncio.run(run._public_search_turn("q", None, {}, "en", {"verdict": "FAIL"}, None)) is None


def test_only_registered_or_buyer_gaps_do_not_trigger_advertised_results(monkeypatch):
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    calls = []
    monkeypatch.setattr(web_context, "public_answer", lambda *args: calls.append(args))
    memory = SimpleNamespace(llm_client=object(), last_understanding={})
    status = {"verdict": "VALID_LIMITATION", "internal_gaps_only": True}
    result = asyncio.run(run._public_search_turn("q", memory, {}, "en", status, "No matching leases."))
    assert result is None and not calls


@pytest.mark.parametrize(("verdict", "original", "sources", "expected_calls"), [
    ("PASS", "I could not find a pool, but the gym is open.", True, []),
    ("VALID_LIMITATION", "Opening hours unconfirmed.", False, ["Amenities"]),
])
def test_public_recovery_protects_approved_answers_and_citations(monkeypatch, verdict, original, sources, expected_calls):
    calls = []

    def lookup(question, known=None):
        calls.append(question)
        return {"text": "The gym opens on weekdays.", "sources": [["Gym", "https://example.org/gym"]] if sources else []}

    async def unexpected_review(*_args):
        pytest.fail("This replacement should not reach the judge")

    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(web_context, "public_answer", lookup)
    monkeypatch.setattr(response_validation, "review", unexpected_review)
    memory = SimpleNamespace(llm_client=object())
    assert asyncio.run(run._public_search_turn("Amenities", memory, {}, "en", {"verdict": verdict}, original)) is None
    assert calls == expected_calls


@pytest.mark.parametrize(("language", "body"), [
    ("en", "The developer lists **2 pools**. Current operating hours are unconfirmed."),
    ("hi", "डेवलपर ने **2 पूल** बताए हैं। खुलने के समय की पुष्टि नहीं हुई है।"),
])
def test_public_reply_leads_with_answer_and_preserves_cited_evidence(monkeypatch, language, body):
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    pdf_url = "https://example.com/developer-guide.pdf"
    sources = [["Developer guide", pdf_url], ["Project page", "https://example.com/project"]]
    lookup_calls, judge_calls = [], []

    def lookup(question, known=None):
        lookup_calls.append(question)
        return {"text": body, "sources": sources}

    async def review(payload, generate):
        judge_calls.append(payload)
        return {"verdict": "PASS"}

    monkeypatch.setattr(web_context, "public_answer", lookup)
    monkeypatch.setattr(response_validation, "review", review)
    memory = SimpleNamespace(llm_client=object(), last_understanding={"standalone_question": "Project amenities"})
    prepared, answer, status = asyncio.run(
        run._public_search_turn("What amenities are listed?", memory, {}, language, {"verdict": "FAIL"}, None)
    )
    assert answer == prepared["fast_answer"] == body
    assert prepared["documents"] == [
        {"document_title": "developer guide", "document_type": "public_document", "document_url": pdf_url}
    ]
    assert lookup_calls == ["Project amenities"]
    assert len(judge_calls) == 1
    assert judge_calls[0]["candidate"] == body
    assert judge_calls[0]["language"] == language
    receipt = prepared["response_judge_evidence"]["retrieval_receipts"][0]["data"]
    assert receipt["answer_from_web_search"] == body
    assert receipt["cited_sources"] == sources
    assert status == {"verdict": "PASS", "resolution": "public_web_search"}


_CATALOG = {"source": "project_catalog", "data": {"project": "Example Heights", "completion": "Q4 2027"}}


def _internal(answer, receipts=(_CATALOG,), **extra):
    return {**run._fast_answer("q", answer), "response_judge_evidence": {"retrieval_receipts": list(receipts)}, **extra}


@pytest.mark.parametrize("kind", ["project", "document", "one_sentence", "other", "hi"])
@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_reviewed_structured_supplement_keeps_judge_and_avoids_rewrite(monkeypatch, kind, verdict):
    writes, checks = [], []

    async def write(prompt):
        writes.append(prompt)
        return "Original. Additional details."

    async def judge(payload, _generate):
        checks.append(payload)
        return {"verdict": verdict}

    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(response_validation, "review", judge)
    monkeypatch.setattr(web_context, "public_answer", lambda *args: {
        "text": "Additional details.", "sources": [["Developer", "https://example.org/details"]]})
    memory = SimpleNamespace(llm_client=SimpleNamespace(generate=write), last_understanding={})
    internal = _internal("Original.")
    if kind == "document":
        internal["documents"] = [{"document_type": "official_document", "document_url": "https://example.org/plan.pdf"}]
    elif kind != "other":
        internal["structured_summary"].update(search_page={"more": False}, projects=[{"name": "Example Heights"}])
    status = {"verdict": "VALID_LIMITATION", "public_gaps": ["Published details"]}
    question = "Answer in one sentence" if kind == "one_sentence" else "What else is published?"
    result = asyncio.run(run._public_search_turn(
        question, memory, {}, "hi" if kind == "hi" else "en", status, "Original.", internal))
    retain = kind in {"project", "document"}
    assert len(writes) == int(not retain)
    assert len(checks) == 1
    if retain:
        assert checks[0]["candidate"] == "Original.\n\n**From public sources**\nAdditional details."
    assert (result is None) == (verdict == "FAIL")
    if result:
        assert result[1] == checks[0]["candidate"]
        assert result[0]["structured_summary"] == internal["structured_summary"]
        assert result[0]["documents"] == internal["documents"]


def _public_turn(monkeypatch, verdict, text, answer, internal, language="en", sources=None):
    lookups, judged = [], []

    def lookup(question, known=None):
        lookups.append(known)
        return {"text": text, "sources": sources or [["Developer", "https://example.org/project"]]}

    async def review(payload, _generate):
        judged.append(payload)
        return {"verdict": verdict}

    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(web_context, "public_answer", lookup)
    monkeypatch.setattr(response_validation, "review", review)
    memory = SimpleNamespace(llm_client=object(), last_understanding={"standalone_question": "Example Heights details"})
    status = {"verdict": "VALID_LIMITATION" if answer else "FAIL"}
    result = asyncio.run(run._public_search_turn("q", memory, {}, language, status, answer, internal))
    return result, lookups, judged


@pytest.mark.parametrize("verdict", ["FAIL", "PASS"])
def test_public_answer_is_judged_against_our_records(monkeypatch, verdict):
    internal = _internal("Rejected wording.", receipts=(_CATALOG, {"source": "public_web_search", "data": {}}))
    result, lookups, judged = _public_turn(monkeypatch, verdict, "Handover is in 2029.", None, internal)
    assert lookups == [None]  # a rejected candidate is not passed on as known fact
    assert "Q4 2027" in json.dumps(judged[0]["evidence"], ensure_ascii=False, default=str)
    assert (result is None) == (verdict == "FAIL")
    if result:
        receipts = result[0]["response_judge_evidence"]["retrieval_receipts"]
        assert [row["source"] for row in receipts] == ["public_web_search", "project_catalog"]


@pytest.mark.parametrize(("language", "label"), [("en", "From public sources"), ("hi", "सार्वजनिक स्रोतों से")])
def test_reviewed_limitation_stays_first_with_labelled_public_gap(monkeypatch, language, label):
    kept = "Example Heights completes in Q4 2027. Its amenities are not recorded."
    card = {"name": "Example Heights", "project_key": "example-heights"}
    own_doc = {"document_title": "Floor plan", "document_type": "catalog_document", "document_url": "https://acot/fp"}
    internal = _internal(kept, documents=[own_doc])
    internal["structured_summary"]["projects"].append(card)
    pdf = "https://example.org/amenities-guide.pdf"
    (prepared, answer, status), lookups, judged = _public_turn(
        monkeypatch, "PASS", "The developer lists a pool and gym.", kept, internal, language,
        sources=[["Guide", pdf]])
    assert answer == prepared["fast_answer"] == f"{kept}\n\n**{label}**\nThe developer lists a pool and gym."
    assert lookups == [kept]
    assert judged[0]["candidate"] == answer
    assert judged[0]["evidence"]["displayed_and_structured"]["projects"][0]["name"] == card["name"]
    receipts = prepared["response_judge_evidence"]["retrieval_receipts"]
    assert [row["source"] for row in receipts] == ["public_web_search", "project_catalog"]
    assert prepared["structured_summary"]["projects"] == [card]
    assert [doc["document_url"] for doc in prepared["documents"]] == ["https://acot/fp", pdf]
    assert status["resolution"] == "public_web_search"


def test_combined_document_review_keeps_bedroom_evidence_and_signed_download_private(monkeypatch):
    size = {"bedrooms": 3, "min_sqft": 1200, "max_sqft": 1420}
    sheets = {"source": "project_fact_sheets", "data": {
        "Terrace": {"sales": {"by_bedrooms_all_time": [size]}}}}
    doc = {"document_title": "Layouts", "document_type": "official_document",
           "document_url": "https://example.org/layouts.pdf?token=private_signature"}
    internal = _internal("Attached plans.", receipts=[_CATALOG] * 13 + [sheets], documents=[doc])
    result, _, judged = _public_turn(monkeypatch, "PASS", "Published plan.", "Attached plans.", internal)
    evidence = judged[0]["evidence"]["verified_handler_evidence"]
    public, project = evidence["retrieval_receipts"][:2]
    assert public["source"] == "public_web_search"
    assert project == sheets and "signed downloads" in evidence["file_delivery"]
    assert "private_signature" not in json.dumps(judged)
    assert result[0]["documents"][0] == doc
    assert internal["response_judge_evidence"]["retrieval_receipts"][0] == _CATALOG


def test_many_internal_receipts_cannot_crowd_out_the_public_answer(monkeypatch):
    kept = "Its amenities are not recorded."
    rows = [{"source": "dld_sales", "data": [{"project": "Example Heights", "price": 1_000_000 + i, "note": "x" * 400}
                                             for i in range(20)]} for _ in range(10)]
    _, _, judged = _public_turn(monkeypatch, "PASS", "The developer lists a rooftop pool.", kept,
                                _internal(kept, receipts=(_CATALOG, *rows)))
    assert "The developer lists a rooftop pool." in json.dumps(judged[0]["evidence"], ensure_ascii=False)


def test_empty_internal_search_keeps_its_finding_before_advertised_listings(monkeypatch):
    kept = "No completed 3-bedroom villa projects in Dubailand matched below AED 1.2 million in our records."
    public = "Advertised listings show 3-bedroom villas in Dubailand from AED 1.1 million (asking prices)."
    (_, answer, _), _, _ = _public_turn(monkeypatch, "PASS", public, kept, _internal(kept, receipts=()))
    assert answer.startswith(kept) and answer.endswith(public)


@pytest.mark.parametrize("verdict", ["FAIL", "PARTIAL", "VALID_LIMITATION"])
def test_rejected_supplement_keeps_the_reviewed_limitation(monkeypatch, verdict):
    kept = "Example Heights completes in Q4 2027. Its amenities are not recorded."
    result, _, _ = _public_turn(monkeypatch, verdict, "Handover is in 2029.", kept, _internal(kept))
    assert result is None


@pytest.mark.parametrize(("facts", "remaining", "kept"), [
    ("pass", None, True), ("unverified", None, False),
    ("pass", "direct_confirmation", True), ("pass", "public", False),
    ("unverified", "direct_confirmation", False),
])
def test_supported_supplement_may_keep_an_honest_limitation(monkeypatch, facts, remaining, kept):
    ours = "No ready villas matched in our records. Live availability was not checked."
    public = "Advertised listings start at AED 1.1M (asking prices)."
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(web_context, "public_answer", lambda q, known=None: {
        "text": public, "sources": [["Portal", "https://example.org/listings"]]})

    async def review(_payload, _generate):
        return {"verdict": "VALID_LIMITATION", "checks": {"facts": facts},
                "unanswered": [{"part": "Availability", "source": remaining}] if remaining else []}

    monkeypatch.setattr(response_validation, "review", review)
    memory = SimpleNamespace(llm_client=object(), last_understanding={})
    status = {"verdict": "VALID_LIMITATION", "public_gaps": ["Advertised ready villas"]}
    result = asyncio.run(run._public_search_turn("q", memory, {}, "en", status, ours, _internal(ours)))
    assert (result is not None) == kept
    if kept:
        assert result[1].startswith(ours) and result[1].endswith(public)
        assert result[2]["verdict"] == "VALID_LIMITATION"


def test_known_facts_narrow_the_public_search_and_its_cache(monkeypatch):
    seen = []
    monkeypatch.setattr(web_context, "_search", lambda key, prompt, ttl: seen.append((key, prompt)))
    web_context.public_answer("Example Heights amenities?")
    web_context.public_answer("Example Heights amenities?", "It completes in Q4 2027.")
    (plain_key, plain_prompt), (known_key, known_prompt) = seen
    assert plain_key != known_key and known_key.startswith(plain_key + "|")
    assert "Q4 2027" not in plain_prompt
    assert "Our records already answered part of it: It completes in Q4 2027." in known_prompt
