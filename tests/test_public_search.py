import asyncio

import run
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
