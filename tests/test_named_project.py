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


def test_qualified_project_key_survives_correction_and_contextual_sales(monkeypatch):
    from app.answers import response_validation as validation
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    reviews = iter([{"verdict": "PARTIAL", "stage": "response_generation", "checks": {"completeness": "fail"}},
                    {"verdict": "PASS"}])
    monkeypatch.setattr(catalog, "exact_project_candidates", lambda _: SPRING)
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "latest_sales", lambda **query: {"sales": [{
        "project": "Spring", "date": "2026-11-12", "price": 850_000, "transaction_id": query["project_key"],
    }]})

    async def prepare(question, working, _language):
        turn = await run._named_project_turn(question, working["conversation_memory"], decision={
            "subject": "named_project", "project": "Spring", "place": "Arabian Ranches III",
        })
        return turn

    async def review(*_args):
        return next(reviews)

    async def correct(*_args):
        return "Spring in Arabian Ranches III was developed by Ranches Developer."

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(validation, "review", review)
    monkeypatch.setattr(validation, "regenerate", correct)
    staged, result = asyncio.run(run._validated_chat_turn(
        "Who developed Spring, Arabian Ranches III?", {"conversation_memory": memory}, "en", streaming=True,
    ))
    assert staged["response_judge_status"]["repair_attempted"]
    assert result["data"]["projects"][0]["key"] == "project-ar3"
    assert memory.turns[-1]["project_identity"]["verified_sale_key"] == "spring-ar3"

    plan = {"requested_action": "sales_list", "subject": "named_project", "task_relation": "switch", "project": "Spring"}
    sales = run._planned_project_sales("Show me the recent sales for this project", memory, plan)
    assert sales["structured_summary"]["transactions"][0]["transaction_id"] == "spring-ar3"

    switched = asyncio.run(run._named_project_turn("Who developed Spring, Dubai Silicon Oasis?", memory, decision={
        "subject": "named_project", "project": "Spring", "place": "Dubai Silicon Oasis",
    }))
    memory.update(user_question=switched["question"], answer=switched["fast_answer"],
                  retrieval_result=switched["retrieval_result"])
    assert memory.turns[-1]["project_identity"]["verified_sale_key"] == "spring-dso"
    assert memory.get_dialogue_state()["sale_project_key"] is None
    sales = run._planned_project_sales("Show me the recent sales for this project", memory, plan)
    assert sales["structured_summary"]["transactions"][0]["transaction_id"] == "spring-dso"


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


def test_project_information_clarification_resumes_both_exact_keys(monkeypatch):
    from app.answers import response_validation as validation
    from app.memory.conversation_memory import ConversationMemory

    projects = [{**row, "name": name} for row, name in zip(SPRING, ("Cove Tower", "Park Tower"))]
    lookup = {row["name"]: [row] for row in projects}
    reads = []
    memory = ConversationMemory(None)
    components = {"conversation_memory": memory}
    pending_question = "Show me Cove Tower and Park Tower with"
    plan = {"requested_action": "clarify", "route": "clarify", "entities": [
        {"kind": "project", "role": "target", "name": row["name"]} for row in projects
    ]}

    def sales(**filters):
        reads.append(("sales", filters["project_key"]))
        return {"sales": []}

    monkeypatch.setattr(catalog, "exact_project_candidates", lookup.get)
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "latest_sales", sales)
    monkeypatch.setattr(catalog, "project_fact_sheet", lambda key: reads.append(("details", key)) or {})

    def leases(keys, **filters):
        reads.append(("leases", keys, filters))
        return {}

    monkeypatch.setattr(catalog, "project_lease_comparison", leases)

    async def prepare(question, working, _language):
        turn, _ = await run._multi_project_information(question, working, plan if question == pending_question else {}, [])
        return turn

    async def review(*_args):
        return {"verdict": "VALID_LIMITATION"}

    async def must_not_search(*_args):
        pytest.fail("An intentional clarification must not run a missing-data fallback")

    async def scenario():
        with monkeypatch.context() as mp:
            mp.setattr(run, "_prepare_chat_turn", prepare)
            mp.setattr(validation, "review", review)
            mp.setattr(run, "_dld_query_rescue", must_not_search)
            mp.setattr(run, "_public_search_turn", must_not_search)
            _, result = await run._validated_chat_turn(pending_question, components, "en", streaming=True)
        assert "Cove Tower" in result["answer"] and "Park Tower" in result["answer"]
        assert [row["key"] for row in memory.pending_project_information["projects"]] == ["spring-dso", "spring-ar3"]
        memory.set_dialogue_state({"action": "sales_list", "place": "Earlier Tower", "beds": 3,
                                   "sale_project_key": "earlier-project"})
        memory.active_entities["project"] = "Earlier Tower"
        memory.transaction_names = "earlier-sales"
        memory.transaction_offset = 8
        combined, _ = await run._multi_project_information("details plus sales", components, {}, [])
        assert reads == [("details", "spring-dso"), ("details", "spring-ar3"),
                         ("sales", "spring-dso"), ("sales", "spring-ar3")]
        assert {"Cove Tower · Project details", "Park Tower · Recorded sales"} <= {
            line.strip("*") for line in combined["fast_answer"].splitlines()
        }
        assert memory.pending_project_information is None
        assert memory.get_dialogue_state()["sale_project_key"] == "earlier-project"
        memory.update(user_question="details plus sales", answer=combined["fast_answer"],
                      retrieval_result=combined["retrieval_result"])
        assert memory.active_entities["project"] is None
        assert memory.transaction_offset == 0
        assert [(row["name"], row["verified_sale_key"]) for row in memory.turns[-1]["compared_projects"]] == [
            ("Cove Tower", "spring-dso"), ("Park Tower", "spring-ar3"),
        ]
        rental = await run._scoped_project_market_comparison("Include registered rents too.", memory, {
            "requested_action": "registered_rents", "subject": "shown_projects", "task_relation": "continue",
            "evidence_sources": ["leases"],
        })
        assert "Earlier Tower" not in rental["fast_answer"]
        assert reads[-1][0:2] == ("leases", ["spring-dso", "spring-ar3"])
        assert reads[-1][2]["bedrooms"] is None
        await run._multi_project_information(pending_question, components, plan, [])
        assert await run._multi_project_information("Show sales in Arjan", components, {
            "requested_action": "sales_list", "subject": "area", "place": "Arjan", "task_relation": "switch",
        }, []) is None
        assert memory.pending_project_information is None

    asyncio.run(scenario())


def test_project_clarification_guard_still_allows_missing_data_fallback(monkeypatch):
    from types import SimpleNamespace
    from app.answers import response_validation as validation
    from app.memory.conversation_memory import ConversationMemory
    from app.retrieval import web_context

    seen = []
    monkeypatch.setenv("ACOT_DLD_QUERY", "0")
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(web_context, "public_answer", lambda question, known=None: seen.append(question) or {
        "text": "The public source describes the feature.", "sources": [("Source", "https://example.com")],
    })

    async def prepare(question, *_args):
        return run._fast_answer(question, "I couldn’t verify that detail.")

    async def review(payload, _generator):
        return {"verdict": "PASS" if payload["handler"] == "public_web_search" else "VALID_LIMITATION"}

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(validation, "review", review)
    memory = ConversationMemory(SimpleNamespace(generate=lambda *_args: None))
    question = "Where is the nearest public library?"
    _, result = asyncio.run(run._validated_chat_turn(question, {"conversation_memory": memory}, "en", streaming=True))
    assert seen == [question]
    assert "The public source describes the feature." in result["answer"]


def test_shared_information_quotes_keep_separately_typed_projects():
    from app.answers.semantic_contract import plan_contract_issues
    from app.answers.turn_resolve import _CONTEXT_ROUTES, _SEMANTIC_ACTIONS

    question = "Give me project details and recorded sales for Cove Tower and Park Tower."
    actions = [{"requested_action": action, "route": "delegate", "subject": "named_project",
                "project": name, "quote": f"{label} for {name}"}
               for name in ("Cove Tower", "Park Tower")
               for action, label in (("project_detail", "project details"), ("sales_list", "recorded sales"))]
    plan = {"requested_action": "project_detail", "subject": "named_project", "secondary_actions": ["sales_list"],
            "actions": actions}
    issues = plan_contract_issues(question, plan, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
    bound = run._ground_project_information_actions(question, plan, issues)
    assert [(item["project"], item["quote"]) for item in bound] == [
        ("Cove Tower", "project details"), ("Cove Tower", "recorded sales for Cove Tower"),
        ("Park Tower", "project details"), ("Park Tower", "recorded sales"),
    ]
    assert not run._ground_project_information_actions(question.replace("Park Tower", "Pine Tower"), plan, issues)
    assert run._information_project_names({"project": "Cove Tower and Park Tower", "entities": [
        {"kind": "project", "role": "target", "name": name} for name in ("Cove Tower", "Park Tower")
    ]}) == ["Cove Tower", "Park Tower"]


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
    assert answer.startswith("**Spring** is a project in **Dubai Silicon Oasis**")
    assert "**Project Overview**" in answer and "**Sales Performance**" in answer
    assert "Actual completion is unconfirmed." in answer
    assert "current asking prices" in answer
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
