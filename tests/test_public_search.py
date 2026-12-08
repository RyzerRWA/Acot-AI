import asyncio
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


@pytest.mark.parametrize(("language", "body", "heading"), [
    ("en", "The developer lists **2 pools**. Current operating hours are unconfirmed.", "Public sources"),
    ("hi", "डेवलपर ने **2 पूल** बताए हैं। खुलने के समय की पुष्टि नहीं हुई है।", "सार्वजनिक स्रोत"),
])
def test_public_reply_leads_with_answer_and_preserves_cited_evidence(monkeypatch, language, body, heading):
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    sources = [["Developer guide", "https://example.com/guide"], ["Project page", "https://example.com/project"]]
    lookup_calls, judge_calls = [], []

    def lookup(question):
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
    expected = (
        f"{body}\n\n**{heading}**\n\n"
        "- [Developer guide](https://example.com/guide)\n"
        "- [Project page](https://example.com/project)"
    )
    assert answer == prepared["fast_answer"] == expected
    assert lookup_calls == ["Project amenities"]
    assert len(judge_calls) == 1
    assert judge_calls[0]["candidate"] == expected
    assert judge_calls[0]["language"] == language
    receipt = prepared["response_judge_evidence"]["retrieval_receipts"][0]["data"]
    assert receipt["answer_from_web_search"] == body
    assert receipt["cited_sources"] == sources
    assert status == {"verdict": "PASS", "resolution": "public_web_search"}
