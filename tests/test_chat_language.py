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
@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
def test_hindi_sales_uses_same_area_and_speaks_the_same_facts(monkeypatch, question, chat_judge):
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
    assert "Latest **1 recorded sale** for Dubai Maritime City" in english["answer"]
    assert "AED 2,150,000" in english["answer"] and "2026-11-25" in english["answer"]
    if chat_judge is not None:
        assert chat_judge == [written["answer"], english["answer"]]
    assert all(filters["place"] == place and filters["catalog_place_level"] == "master" for filters in calls)


@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
def test_hindi_project_request_uses_the_existing_area_filter(monkeypatch, chat_judge):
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
    if chat_judge is not None:
        assert chat_judge == [out["answer"]]


def test_hindi_sales_page_preserves_period_order_and_caveats(monkeypatch):
    rows = [
        {"project": "Older", "date": "2026-10-01", "price": 720_000, "bedrooms": 0},
        {"project": "Newer", "date": "2026-11-01", "price": 980_000, "bedrooms": 1,
         "size_sqft": 700, "price_per_sqft": 1400},
    ]
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Meydan", "sales_window": {"months": 3}})
    monkeypatch.setattr(catalog, "latest_sales", lambda **kw: {"sales": rows})
    turn = run._execute_sales_from_state("Show recent sales", memory)
    answer = asyncio.run(hindi_answer(turn["fast_answer"], turn, None))
    assert answer.index("Newer") < answer.index("Older")
    assert "AED 1,400 प्रति वर्ग फ़ुट" in answer and "700 वर्ग फ़ुट" in answer
    assert "पिछले 3 महीने" in answer and "कुछ उदाहरण" in answer and "स्टूडियो" in answer
    assert turn["structured_summary"]["transactions"] == rows
    # Extra information must not disappear into the plain list renderer.
    enriched = turn["fast_answer"] + "\n\nAdditional scope restriction."
    assert asyncio.run(hindi_answer(enriched, turn, None)) == HINDI_RETRY


@pytest.mark.parametrize("question,preference,expected", [
    ("Rent kitni hogi? Explain in simple English.", None, "en"),
    ("कीमत कितनी है? Please respond in plain English.", None, "en"),
    ("Show the updated figures and explain it in Hindi.", None, "hi"),
    ("How much rent? Reply in Hindi only.", "en", "en"),
    ("Rent kitna hai? Answer in English.", "hi", "hi"),
    ("English school ke paas projects dikhao", None, "hi"),
    ("Please do not reply in Hindi.", None, "en"),
    ("Do you know a broker who can write in Hindi?", None, "en"),
])
def test_explicit_answer_language_respects_api_preference(question, preference, expected):
    assert reply_language(question, preference) == expected


def test_language_respects_explicit_choice_and_rejects_changed_figures():
    assert reply_language("दुबई मरीना में हाल की बिक्री दिखाओ", "en") == "en"
    assert reply_language("Show me sales in Dubai Marina", "hi") == "hi"
    assert reply_language("Dubai Marina mein recent sales dikhao", None) == "hi"
    assert reply_language("Show me sales in Dubai Marina", None) == "en"

    async def wrong_numbers(_):
        return "कीमत AED 1,100,000 है।"

    assert asyncio.run(hindi_answer("Price AED 1,200,000.", {}, wrong_numbers)) == HINDI_RETRY
    assert asyncio.run(english_search_question("मेरा बजट 1200000 है", wrong_numbers)) is None
