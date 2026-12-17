import asyncio
import json
from types import SimpleNamespace

import pytest

import run
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog
from app.retrieval.project_hyde import is_project_content_question, project_text_evidence


PROJECT = {"name": "Example Tower", "key": "verified-project-key", "catalog_key": "catalog-entry"}


class Embedder:
    def __init__(self, direct=False):
        self.direct = direct
        self.drafts = []

    def embed_documents(self, texts):
        assert len(texts) == 3
        return [[1, 0], [1, 0] if self.direct else [0.4, 0.9165], [-1, 0]]

    def embed_query(self, text):
        self.drafts.append(text)
        return [0, 1]


@pytest.mark.parametrize("question", [
    "Send me the brochure for Example Tower",
    "How much is the service charge for the gym at Example Tower?",
    "How many apartments sold in Example Tower?",
    "Will rents rise in Example Tower?",
    "Compare the amenities at Example Tower and Other Tower",
    "Would you recommend Example Tower for investment based on its amenities?",
])
def test_excluded_questions_keep_their_existing_routes(question):
    assert not is_project_content_question(question)


def test_strong_original_search_skips_text_generation():
    async def no_generation(*args, **kwargs):
        pytest.fail("A strong original search should not generate a draft")

    evidence = asyncio.run(project_text_evidence(
        "What does Example Tower offer for workouts?", PROJECT,
        {"amenities": ["A fully equipped gym", "A reading room"]}, Embedder(direct=True), no_generation,
    ))
    assert evidence == [("Listed amenity", "A fully equipped gym")]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
def test_named_project_chat_uses_hypothesis_only_to_find_real_evidence(monkeypatch, direct, chat_judge):
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [PROJECT])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    calls = []
    planning_calls = []

    def sheet(key):
        assert key == "verified-project-key"
        return {"amenities": ["A fully equipped gym", "A reading room"]}

    monkeypatch.setattr(catalog, "project_fact_sheet", sheet)
    embedder = Embedder(direct=direct)

    class Model:
        async def generate_structured(self, prompt, schema):
            assert "Resolve the latest ACOT message" in prompt
            planning_calls.append(prompt)
            return json.dumps({
                "route": "delegate", "requested_action": "project_detail",
                "subject": "named_project", "project": "Example Tower",
                "information_source": "market", "task_relation": "new",
                "evidence_sources": ["catalog", "documents"],
                "secondary_actions": [], "actions": [], "constraints": [],
            })

        async def generate(self, prompt, **kwargs):
            calls.append(prompt)
            assert "hypothetical" in prompt and "Example Tower" not in prompt
            assert kwargs == {"max_output_tokens": 160}
            return "Hypothetical gym and private infinity pool."

    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(Model())
    components["pgvector_retriever"] = SimpleNamespace(embedding_model=embedder)
    out = asyncio.run(run.ask_acot("Is there somewhere to work out at Example Tower?", components))
    assert "A fully equipped gym" in out["answer"]
    assert "infinity pool" not in out["answer"] and "reading room" not in out["answer"]
    assert len(planning_calls) == 1
    assert embedder.drafts == ([] if direct else ["Hypothetical gym and private infinity pool."])
    assert len(calls) == (0 if direct else 1)
    if chat_judge is not None:
        assert chat_judge == [out["answer"]]


def test_empty_real_passages_do_not_generate_a_hypothetical_document():
    async def no_generation(*args, **kwargs):
        pytest.fail("HyDE cannot retrieve evidence without real passages")

    evidence = asyncio.run(project_text_evidence(
        "Does Example Tower have a gym?", PROJECT, {}, Embedder(), no_generation,
    ))
    assert evidence == []


def test_unrelated_real_passages_skip_the_model():
    class UnrelatedEmbedder:
        def embed_documents(self, texts):
            return [[1, 0], [0, 1]]

    async def no_generation(*args, **kwargs):
        pytest.fail("Unrelated project text should not generate a draft")

    evidence = asyncio.run(project_text_evidence(
        "Does Example Tower have a gym?", PROJECT,
        {"amenities": ["Parking"]}, UnrelatedEmbedder(), no_generation,
    ))
    assert evidence == []


def test_unavailable_draft_provider_preserves_amenity_uncertainty(monkeypatch):
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [PROJECT])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda _: {"amenities": ["Swimming pool", "A reading room"]})

    class Model:
        async def generate(self, *args, **kwargs):
            raise RuntimeError("Provider unavailable")

    result = asyncio.run(run._named_project_turn(
        "Does Example Tower have a heated pool?", ConversationMemory(Model()),
        {"pgvector_retriever": SimpleNamespace(embedding_model=Embedder())},
    ))
    assert "can’t confirm **heated pool**" in result["fast_answer"]
