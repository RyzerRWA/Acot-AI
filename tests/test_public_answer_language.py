import asyncio
from types import SimpleNamespace

import pytest

import run
from app.answers.public_language import PublicAnswerStream, public_answer_text, review_text
from app.answers.response_validation import CHECKS, keep_with_caveat, limitation


@pytest.mark.parametrize("opening", [
    "I couldn’t verify", "I couldn't verify", "I could not verify", "I can't determine",
    "I can’t determine", "I cannot determine", "I am unable to confirm", "I’m unable to verify",
    "We couldn't confirm", "I can't reliably estimate", "i cant determine", "I couldnt verify",
])
def test_customer_limitations_keep_evidence_and_review_input(opening):
    raw = (f"Recorded rent was **AED 71,500** in May 2026. {opening} the current asking rent. "
           "Please share a dated listing. [Source](https://example.org/database/verify)")
    assert review_text(raw) == raw
    shown = public_answer_text(raw)
    assert opening not in shown and "current asking rent" in shown
    assert shown.startswith("Recorded rent was **AED 71,500** in May 2026.")
    assert shown.endswith("Please share a dated listing. [Source](https://example.org/database/verify)")
    assert public_answer_text(shown) == shown
    for size in (1, 9, 79, 80, 81):
        stream = PublicAnswerStream()
        assert "".join(stream.push(raw[i:i + size]) for i in range(0, len(raw), size)) + stream.finish() == shown


def test_customer_terms_keep_necessary_conditions_and_negative_facts():
    original = "I can't determine net yield without annual service charges."
    expected = "To determine net yield, I need annual service charges."
    facts = ("**No.** This exceeds AED 1,500,000. Cash flow is negative by AED 1,200. "
             "The project is cancelled. Rent is not guaranteed. I cannot guarantee availability.")
    assert public_answer_text(facts) == facts
    assert "a home without a tenant" in public_answer_text("I can't confirm a home without a tenant.")
    assert public_answer_text(original) == expected
    assert public_answer_text("I can’t say whether the yield changes without expenses.") == (
        "To determine whether the yield changes, I need expenses.")
    assert public_answer_text("Gross rent is AED 90,000, but " + original) == (
        "Gross rent is AED 90,000, but to determine net yield, I need annual service charges.")
    raw = original + " " + facts
    for cut in range(len(raw) + 1):
        stream = PublicAnswerStream()
        assert stream.push(raw[:cut]) + stream.push(raw[cut:]) + stream.finish() == expected + " " + facts


@pytest.mark.parametrize("raw,shown", [
    ("I couldn't find a matching villa under AED 1.2M.", "Our records do not show a matching villa under AED 1.2M."),
    ("The date is Q2 2026, but I could not confirm the pool.", "The date is Q2 2026, but our records do not confirm the pool."),
    ("I couldn’t retrieve the sales records.", "A fresh lookup is needed to retrieve the sales records."),
])
def test_unestablished_facts_read_as_findings_not_requests_for_input(raw, shown):
    assert public_answer_text(raw) == shown


@pytest.mark.parametrize("action,metric,expected", [
    ("search", None, "project results"), ("recommend", "unit_availability", "dated listing"),
    ("sales_list", None, "transaction reference"), ("registered_rents", None, "contract reference"),
    ("calculate", None, "figures"), ("area_comparison", None, "same measure"),
    ("document_lookup", None, "official document"), ("market_evidence", "time_on_market", "same unit"),
    ("market_evidence", "stock_share", "occupied homes"),
])
def test_review_limitation_gives_a_relevant_next_step(action, metric, expected):
    turn = {"question": "Check Dubai Hills", "response_judge_router": {
        "requested_action": action, "requested_metric": metric, "place": "Dubai Hills"}}
    answer = limitation(turn, "data_retrieval", "en")
    assert expected in answer
    if action != "calculate":
        assert "**Dubai Hills**" in answer
    assert "couldn" not in answer and "can't" not in answer and "can’t" not in answer
    assert "नहीं कर सका" not in limitation(turn, "data_retrieval", "hi")


@pytest.mark.parametrize("subject,phrase,expected", [
    ("Annual expenses", "weren’t provided, so net yield can’t be calculated yet", "are still needed to calculate net yield"),
    ("A dated rent", "was not given, so cash flow cannot be estimated", "is still needed to estimate cash flow"),
])
def test_missing_inputs_preserve_measure_and_stream(subject, phrase, expected):
    text = f"{subject} {phrase}. " + "More details. " * 10
    shown = f"{subject} {expected}. " + "More details. " * 10
    assert public_answer_text(text) == shown
    stream = PublicAnswerStream()
    assert "".join(stream.push(c) for c in text) + stream.finish() == shown


def test_reworded_market_limitations_keep_caveat_exclusion():
    from app.answers.market_evidence import evidence_limitation

    text = evidence_limitation("stock_share", scope="Dubai Marina", timing="last year")
    assert "**Dubai Marina**" in text and "**last year**" in text and "total eligible stock" in text
    prepared = {"fast_answer": text, "evidence_limitation_metric": "stock_share",
                "response_judge_evidence": {"retrieval_receipts": [{"source": "leases", "data": {"count": 4}}]}}
    review = {"verdict": "PARTIAL", "stage": "response_generation",
              "checks": {**dict.fromkeys(CHECKS, "pass"), "completeness": "fail"}}
    assert not keep_with_caveat(review, prepared, text, "What is the vacancy rate?")


def test_presentation_does_not_replace_review_or_turn_failed_lookups_into_no_matches(monkeypatch):
    question = "Which homes are available?"
    original = "I couldn’t verify the asking price. Check the dated listing for this unit."
    assert run._DEAD_END.match(review_text(original))
    assert not run._DEAD_END.match(public_answer_text(original))
    assert "fresh lookup" in public_answer_text("I couldn’t retrieve the sales records right now.")
    async def prepare(q, *args, **kwargs):
        return run._fast_answer(q, original)

    async def collect():
        events = [item async for item in run.stream_acot(question, {}, mode="voice")]
        return events, await run.ask_acot(question, {})

    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    monkeypatch.setattr(run, "_followup_questions", lambda _: [])
    events, written = asyncio.run(collect())
    text = "".join(data["text"] for name, data in events if name == "delta")
    spoken = "".join(data["text"] for name, data in events if name == "speech")
    assert text == written["answer"] == dict(events)["done"]["answer"] == public_answer_text(original)
    assert "asking price" in spoken and "couldn" not in spoken


def test_public_language_keeps_links_and_survives_token_boundaries():
    original = (
        "I am taking this from this dataset. The median rent is AED 55,000. "
        "Prop-AI, Prop AI, and database are internal terms. "
        "See the [public reference](https://example.org/database/rent). "
    ) * 3
    expected = public_answer_text(original)
    assert expected.startswith("Here’s what the records show. The median rent is AED 55,000.")
    assert "Prop-AI" not in expected and "Prop AI" not in expected and "dataset" not in expected
    assert "https://example.org/database/rent" in expected
    for size in (1, 4, 12, 81):
        stream = PublicAnswerStream()
        streamed = "".join(stream.push(original[i:i + size]) for i in range(0, len(original), size))
        assert streamed + stream.finish() == expected


def test_written_and_spoken_replies_filter_internal_words(monkeypatch):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    async def pieces(*args, **kwargs):
        for part in ("I take from this data", "set. Annual rent is AED 55,000. ", "See the Prop ", "AI records."):
            yield part

    async def generate(**kwargs):
        return "I take from this dataset. Annual rent is AED 55,000. See the Prop AI records."

    async def prepare(question, components, *, semantic_decision=None, input_question=None):
        return run._ensure_prepared_turn({
            "question": question, "use_fast": False, "context": "", "question_type": "general",
            "companion_suffix": "The database has no additional figures.",
            "rag_chain": SimpleNamespace(stream_answer=pieces, generate_answer=generate,
                                         llm=SimpleNamespace(stream=pieces)),
        })

    monkeypatch.setattr(run, "_prepare_acot_turn", prepare)
    monkeypatch.setattr(run, "_followup_questions", lambda _: ["Does the database have any other matches?"])
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    async def collect():
        written = await run.ask_acot("Compare rents", {})
        events = [event async for event in run.stream_acot("Compare rents", {}, mode="voice")]
        return written, events

    written, events = asyncio.run(collect())
    final = dict(events)["done"]
    delta = "".join(value["text"] for name, value in events if name == "delta")
    speech = "".join(value["text"] for name, value in events if name == "speech")
    assert delta == final["answer"] == written["answer"]
    assert speech and "AED 55,000" in speech
    assert dict(events)["followups"]["questions"] == written["followups"]
    for output in (delta, speech, *written["followups"]):
        assert all(term not in output.lower() for term in ("prop ai", "dataset", "database"))
