import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from app.retrieval.knowledge_search import _or_terms, is_knowledge_question
from build_rag_chunks import chunks_for

PAYLOAD = {
    "project_name_label": "Elwood Estates", "master_project_label": "Dubailand", "area_name_label": "Al Yufrah 1",
    "developer_group": "SOBHA", "amenities_1": "Clubhouse", "amenities_2": "Dog Park",
    "payment_plan_details": [{"payment_plan": "80/20", "down_payment": 0.2, "pre_handover": 0.8, "on_handover": 0.2, "post_handover": 0.0}],
}


def test_passages_carry_context_header_and_correct_payment_plan():
    chunks = {c["kind"]: c["text"] for c in chunks_for("K", PAYLOAD, ["Padel court"])}
    assert chunks["amenities"].startswith("Elwood Estates (Dubailand, Al Yufrah 1) by SOBHA. Amenities: Clubhouse, Dog Park")
    assert "80% (including 20% down payment) before handover, 20% on handover" in chunks["payment_plan"]
    assert "Padel court" in chunks["amenities_web"]
    assert "developer" not in chunks  # no empty "About the developer" passage


def test_knowledge_gate_keeps_numbers_on_sql():
    assert is_knowledge_question("Which JVC projects have a padel court?")
    assert is_knowledge_question("which project is good for a family in Arjan")
    assert not is_knowledge_question("recent sales in JVC with a pool")
    assert not is_knowledge_question("average rent for 2 bed in Marina")


def test_keyword_query_is_any_word():
    assert _or_terms("Which projects in Dubai have a padel court, JVC!") == "in | padel | court | jvc"
    assert _or_terms("?") == "none"
