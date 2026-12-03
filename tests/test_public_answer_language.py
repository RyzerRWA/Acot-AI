import asyncio
from types import SimpleNamespace

import run
from app.answers.public_language import PublicAnswerStream, public_answer_text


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
