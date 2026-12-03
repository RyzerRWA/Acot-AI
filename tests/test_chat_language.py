import asyncio

import pytest

import run
from app.answers.chat_language import HINDI_RETRY, english_search_question, hindi_answer, reply_language
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.mark.parametrize("question", [
    "मुझे दुबई मैरीटाइम सिटी में हाल की बिक्री दिखाओ",
    "Dubai Maritime City mein recent sales dikhao",
])
def test_hindi_sales_uses_same_area_and_speaks_the_same_facts(monkeypatch, question):
    place = "Dubai Maritime City"
    memory = ConversationMemory(None)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    calls = []

    def latest(**filters):
        calls.append(filters)
        return {"sales": [{"project": "Maritime Tower", "date": "2026-11-25",
                           "price": 2_150_000, "bedrooms": 2, "size_sqft": 1_200}]}

    monkeypatch.setattr(catalog, "exact_catalog_area", lambda value: (place, "master") if value == place else None)
    monkeypatch.setattr(catalog, "latest_sales", latest)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    def no_extra_speech_llm(*a, **k):
        pytest.fail("Hindi fast voice reply should not make a second LLM call")

    class GuardRagChain:
        class _LLM:
            async def stream(self, *a, **k):
                no_extra_speech_llm()
                if False:
                    yield ""

        llm = _LLM()

    components["rag_chain"] = GuardRagChain()

    async def collect():
        events = [event async for event in run.stream_acot(question, components, mode="voice")]
        english = await run.ask_acot("Show me recent sales in Dubai Maritime City", components)
        return events, english

    events, english = asyncio.run(collect())
    written = dict(events)["done"]
    spoken = "".join(value["text"] for key, value in events if key == "speech")
    assert written["question"] == question
    assert dict(events)["speech_done"]["ok"] is True
    assert written["data"]["transactions"] == english["data"]["transactions"]
    assert not written["data"]["projects"]
    assert "Dubai Maritime City में दर्ज बिक्री" in spoken
    assert "AED 2,150,000" in spoken and "2026-11-25" in spoken
    assert "transaction details" in english["answer"]
    assert all(filters["place"] == place and filters["catalog_place_level"] == "master" for filters in calls)


def test_hindi_project_request_uses_the_existing_area_filter(monkeypatch):
    place = "Jumeirah Village Circle"
    calls = []
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda value: (place, "master") if value == "JVC" else None)
    monkeypatch.setattr(catalog, "developers_in_question", lambda _: [])
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    def browse(filters, **kwargs):
        calls.append(filters)
        return [{"name": name, "community": place, "price": 900_000, "price_kind": "recent_sale"}
                for name in ("Tower A", "Tower B")], 12, None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(None)
    out = asyncio.run(run.ask_acot("जेवीसी में प्रोजेक्ट दिखाओ", components))
    assert calls == [{"communities": [place], "catalog_place_level": "master"}]
    assert "12 प्रोजेक्ट" in out["answer"] and "AED 900,000" in out["answer"]
    assert [row["name"] for row in out["data"]["projects"]] == ["Tower A", "Tower B"]


def test_language_respects_explicit_choice_and_rejects_changed_figures():
    assert reply_language("दुबई मरीना में हाल की बिक्री दिखाओ", "en") == "en"
    assert reply_language("Show me sales in Dubai Marina", "hi") == "hi"
    assert reply_language("Dubai Marina mein recent sales dikhao", None) == "hi"
    assert reply_language("Show me sales in Dubai Marina", None) == "en"

    async def wrong_numbers(_):
        return "कीमत AED 1,100,000 है।"

    assert asyncio.run(hindi_answer("Price AED 1,200,000.", {}, wrong_numbers)) == HINDI_RETRY
    assert asyncio.run(english_search_question("मेरा बजट 1200000 है", wrong_numbers)) is None
