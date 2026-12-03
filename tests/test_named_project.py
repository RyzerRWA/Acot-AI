import asyncio

import pytest

import run
from app.retrieval.propai_catalog import _numbered
from app.retrieval import propai_catalog as catalog


def test_numbered_fields_skip_gaps_and_placeholders():
    payload = {"amenities_1": "Pool", "amenities_2": "Not Found", "amenities_4": "Gym", "amenities_5": None}
    assert _numbered(payload, "amenities") == ["Pool", "Gym"]


def test_compare_and_agent_asks_never_take_the_named_project_path():
    for question in ("Compare Serenz by Danube and Sartoria", "Top agents for Serenz by Danube"):
        assert asyncio.run(run._named_project_turn(question, None, None)) is None


SPRING = [
    {"name": "Spring", "key": "spring-dso", "catalog_key": "project-dso", "master_project": "Dubai Silicon Oasis",
     "developer": "DSO Developer"},
    {"name": "Spring", "key": "spring-ar3", "catalog_key": "project-ar3", "master_project": "Arabian Ranches III",
     "developer": "Ranches Developer"},
]


def test_duplicate_property_name_requires_community_even_with_old_cards(monkeypatch):
    from app.memory.conversation_memory import ConversationMemory

    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: SPRING)
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "Spring", "community": "Dubai Silicon Oasis", "entity_type": "project"}]
    result = asyncio.run(run._named_project_turn("Who developed Spring?", memory, {}))
    assert "Which project do you mean?" in result["fast_answer"]
    assert "Dubai Silicon Oasis" in result["fast_answer"] and "Arabian Ranches III" in result["fast_answer"]
    assert not result["structured_summary"]["projects"]
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "master") if name == "Arabian Ranches III" else None)
    assert run._apply_pending_project_choice("Arabian Ranches III", memory) == "Who developed Spring in Arabian Ranches III"
    assert memory.pending_project_choice is None


def test_explicit_area_uses_correct_project_developer(monkeypatch):
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: SPRING)
    monkeypatch.setattr(catalog, "place_named", lambda text: "Arabian Ranches III" if "Arabian Ranches III" in text else None)
    result = asyncio.run(run._named_project_turn("Who developed Spring in Arabian Ranches III?", None, {}))
    assert "Ranches Developer" in result["fast_answer"] and "DSO Developer" not in result["fast_answer"]
    assert result["structured_summary"]["projects"][0]["community"] == "Arabian Ranches III"


def test_named_sales_uses_verified_project_identity_and_requested_window(monkeypatch):
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: SPRING)
    monkeypatch.setattr(catalog, "place_named", lambda text: "Dubai Silicon Oasis" if "Dubai Silicon Oasis" in text else None)
    calls = []

    def sales(**kwargs):
        calls.append(kwargs)
        return {"sales": [{"project": "Spring", "date": "2026-11-12", "price": 850_000}]}

    monkeypatch.setattr(catalog, "latest_sales", sales)
    result = asyncio.run(run._named_project_turn("Show me recent sales for Spring in Dubai Silicon Oasis", None, {}))
    assert calls[0]["project_key"] == "spring-dso" and calls[0]["months"] == 12
    assert result["structured_summary"]["transactions"][0]["price"] == 850_000


def test_wrong_community_or_missing_numbered_phase_never_substitutes(monkeypatch):
    monkeypatch.setattr(catalog, "fetch", lambda *args: SPRING)
    monkeypatch.setattr(catalog, "known_dubai_label", lambda _: None)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    monkeypatch.setattr(catalog, "place_named", lambda text: "Business Bay" if "Business Bay" in text else None)
    result = asyncio.run(run._named_project_turn("What is the handover date of Spring in Business Bay?", None, {}))
    assert "couldn’t verify" in result["fast_answer"] and "Business Bay" in result["fast_answer"]
    assert not result["structured_summary"]["projects"]
    assert not catalog.project_mention_candidates("What is the handover date of Spring Phase 2?")
    missing = asyncio.run(run._named_project_turn("What is the handover date of Spring Phase 2?", None, {}))
    assert "Spring Phase 2" in missing["fast_answer"] and not missing["structured_summary"]["projects"]


def test_property_detail_rejects_single_partial_lookup_match(monkeypatch):
    monkeypatch.setattr(catalog, "agent_projects", lambda *a, **kw: ([{"name": "Sunset View II"}], 1))
    result = run._project_detail_turn("Tell me about Sunset View I", None, "Sunset View I")
    assert not result["structured_summary"]["projects"] and "Sunset View II" not in result["fast_answer"]


def test_starting_price_does_not_fall_back_to_recent_sale(monkeypatch):
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [SPRING[0]])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda _: {"sales": {"median_12m": 850_000}})
    result = asyncio.run(run._named_project_turn("What is the starting price of Spring?", None, {}))
    assert "don’t have a verified starting price" in result["fast_answer"]
    assert "850,000" not in result["fast_answer"]


def test_pool_listing_does_not_imply_a_heated_pool():
    from app.answers.project_facts import verified_fact_answer

    sheet = {"amenities": ["Swimming pool", "Gym"]}
    assert "Yes." in verified_fact_answer("Does Spring have a pool?", SPRING[0], sheet)
    assert "can’t confirm **heated pool**" in verified_fact_answer("Does Spring have a heated pool?", SPRING[0], sheet)


def test_unverified_model_amount_is_rejected(monkeypatch):
    from app.memory.conversation_memory import ConversationMemory

    class Model:
        async def generate(self, prompt):
            return "Spring starts at AED 3,777,777."

    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [SPRING[0]])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda _: {"layouts": [{"starting_price_from": 850_000}]})
    result = asyncio.run(run._named_project_turn("What payment plans does Spring offer?", ConversationMemory(Model()), {}))
    assert "couldn’t verify" in result["fast_answer"] and "3,777,777" not in result["fast_answer"]


@pytest.mark.parametrize("question", [
    "Tell me about the project Spring",
    "Tell me about this project Spring",
    "Tell me about this project: Spring",
    "Tell me about that building Spring",
    "Tell me about Spring",
])
def test_exact_project_overview_uses_verified_facts_and_keeps_project_card(monkeypatch, question):
    from app.memory.conversation_memory import ConversationMemory

    class Model:
        async def generate(self, _prompt):
            raise AssertionError("The exact project overview should not call the model")

    project = {**SPRING[0], "end_date": "2027-03-31", "status_group": "Under construction"}
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [project])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda _: {
        "amenities": ["Pool", "Gym"],
        "sales": {"median_12m": 850_000, "latest": "2026-11-30", "by_bedrooms_12m": [{"bedrooms": 2}]},
    })
    card = {"id": "spring-card", "name": "Spring", "community": "Dubai Silicon Oasis"}
    monkeypatch.setattr(catalog, "agent_projects", lambda *_args, **_kwargs: ([card.copy()], 1))
    memory = ConversationMemory(Model())
    memory.active_candidates = [{"name": "Another Project", "entity_type": "project"}]
    result = asyncio.run(run._named_project_turn(question, memory, {}))
    answer = result["fast_answer"]
    for value in ("Dubai Silicon Oasis", "DSO Developer", "2027-03-31", "2-bedroom units", "Pool, Gym",
                  "Median recorded sale", "AED 850,000", "2026-11-30"):
        assert value in answer
    assert "starting price" not in answer
    assert result["structured_summary"]["projects"][0]["id"] == "spring-card"
def test_user_budget_and_rounded_verified_figures_pass(monkeypatch):
    from app.memory.conversation_memory import ConversationMemory

    class Model:
        async def generate(self, prompt):
            return (
                "With a budget of AED 5,000,000 to AED 9,000,000, all recorded 1, 2 and 3-bedroom units "
                "in Binghatti Royale fit comfortably, including the 12-month median sale of AED 1.93M."
            )

    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [SPRING[0]])
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda _: {
        "sales": {
            "median_12m": 1_932_499,
            "by_bedrooms_12m": [
                {"bedrooms": 1, "min": 1_000_000, "median": 1_861_324},
                {"bedrooms": 2, "min": 2_350_000, "median": 2_575_000},
                {"bedrooms": 3, "min": 2_900_000, "median": 3_220_000},
            ],
        },
    })
    monkeypatch.setattr(run, "_project_detail_turn", lambda *a, **kw: None)
    result = asyncio.run(run._named_project_turn("About Spring: this is my budget 5-9 mollion", ConversationMemory(Model()), {}))
    assert "5,000,000" in result["fast_answer"] and "1.93M" in result["fast_answer"]
    assert "couldn’t verify" not in result["fast_answer"]
