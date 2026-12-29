import asyncio

import pytest

import run
from app.answers.clarify import enrich_resolution_from_state
from app.answers import turn_resolve
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.mark.parametrize("question", ["i want recent sales", "please give me recent sales", "i asked recent sales"])
def test_pending_area_choice_never_rewrites_sales_as_projects(question):
    memory = ConversationMemory(None)
    memory.pending_place_choice = "Dubai Marina"
    memory.set_dialogue_state({"action": "clarify", "place": "Dubai Marina"})
    prepared = run._apply_pending_place_choice(question, memory)
    assert "sales" in prepared.lower()
    assert "projects" not in prepared.lower()


def test_clarify_with_saved_area_does_not_default_to_project_search():
    resolved = enrich_resolution_from_state(
        {"action": "clarify", "source_question": "i want recent sales", "confidence": 0.4},
        {"action": "clarify", "place": "Dubai Marina"},
    )
    assert resolved["action"] != "search"


def test_area_reply_completes_pending_sales_task(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "pending_action": "sales_list",
                               "source_question": "show me recent sales", "beds": 1})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda text: ("Dubai Marina", "master"))
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **kwargs: calls.append(kwargs) or {"sales": []})
    result = run._catalog_area_turn("dubai marina", memory)
    assert calls and calls[0]["place"] == "Dubai Marina"
    assert calls[0]["bedrooms"] == 1
    assert memory.get_dialogue_state()["action"] == "sales_list"
    assert "Would you like" not in result["fast_answer"]


@pytest.mark.parametrize(("place", "short_name", "followup"), [
    ("Jumeirah Village Circle", "jvc", "Show me the recent transaction details"),
    ("Dubai Marina", "dubai marina", "What were the latest sales in this area?"),
])
def test_area_browse_to_sales_then_area_reply_stays_on_sales(monkeypatch, place, short_name, followup):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": place, "catalog_place_level": "master",
                               "source_question": f"Show me projects in {place}"})
    monkeypatch.setattr(catalog, "exact_catalog_area",
                        lambda name: (place, "master") if name.casefold() in {place.casefold(), short_name} else None)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    calls = []
    sale = {"project": "Example Tower", "date": "2026-11-25", "price": 575_000, "bedrooms": 1}
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": [sale]})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory

    async def replay():
        return [await run.ask_acot(turn, components) for turn in (followup, short_name)]

    for answer in asyncio.run(replay()):
        assert answer["data"]["transactions"] == [sale]
        assert not answer["data"]["projects"]
    assert [(args["place"], args["catalog_place_level"], args["months"]) for args in calls] == [
        (place, "master", 12), (place, "master", 12),
    ]
    assert memory.get_dialogue_state()["action"] == "sales_list"


def test_sales_clarification_keeps_the_requested_action_when_no_area_can_be_verified(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Motor City", "catalog_place_level": "master"})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: ("Business Bay", "master")
                        if name.casefold() == "business bay" else None)
    monkeypatch.setattr(catalog, "known_dubai_label", lambda _: None)
    result = run._execute_contextual_market("Show recent sales for one-bed homes in the last 3 months", memory, {
        "route": "area_sales", "place": "Unsupported Area", "beds": 1, "record_limit": 4,
    })
    assert "area or project" in result["fast_answer"]
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": []})
    run._catalog_area_turn("Business Bay", memory)
    assert calls[0]["place"] == "Business Bay" and calls[0]["bedrooms"] == 1
    assert calls[0]["months"] == 3 and calls[0]["limit"] == 4


@pytest.mark.parametrize(("subject", "language"), [
    ("International City Phase Three.", "en"),
    ("International City, phase 3.", "en"),
    ("इंटरनेशनल सिटी फेज थ्री।", "hi"),
])
@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
def test_spoken_place_reply_completes_transaction_clarification(monkeypatch, subject, language, chat_judge):
    place = "International City Phase 3"
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "area_market", "place": place})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    sale = {"project": "Phase 3 Tower", "date": "2026-11-25", "price": 575_000, "bedrooms": 1}
    calls = []

    def places(sql, params):
        if "from public.propai_places" in sql and "INTERNATIONALCITYPHASE3" in params[0]:
            return [{"label": place.upper(), "level": "master"}]
        return []

    monkeypatch.setattr(catalog, "fetch", places)
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": [sale]})
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    async def replay():
        first = await run.ask_acot("Uh what are the recent transaction details?", components)
        assert "area or project" in first["answer"].lower()
        if chat_judge is not None:
            assert chat_judge == [first["answer"]]
        assert memory.get_dialogue_state()["pending_action"] == "sales_list"
        assert not calls
        return await run.ask_acot(subject, components, language=language)

    answer = asyncio.run(replay())
    if chat_judge is not None:
        assert len(chat_judge) == 2 and chat_judge[-1] == answer["answer"]
    assert answer["data"]["transactions"] == [sale]
    assert not answer["data"]["projects"]
    assert place in answer["answer"] and "AED 575,000" in answer["answer"]
    if language == "hi":
        assert "में दर्ज बिक्री" in answer["answer"]
    assert len(calls) == 1
    assert calls[0]["place"] == place
    assert calls[0]["catalog_place_level"] == "master"
    assert calls[0]["months"] == 12


def test_verified_project_reply_uses_project_key_and_pending_sales_window(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "pending_action": "sales_list",
                               "source_question": "Recent sales for 1-bedroom units in the last 3 months"})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: None)
    monkeypatch.setattr(catalog, "place_named", lambda _: None)
    monkeypatch.setattr(catalog, "project_mention_candidates", lambda _: [{"name": "Marina Cove", "key": "verified-key"}])
    calls = []
    monkeypatch.setattr(catalog, "latest_sales", lambda **filters: calls.append(filters) or {"sales": []})

    result = run._catalog_area_turn("Marina Cove", memory)

    assert "Marina Cove" in result["fast_answer"]
    assert len(calls) == 1
    assert calls[0]["project_key"] == "verified-key"
    assert calls[0]["bedrooms"] == 1
    assert calls[0]["months"] == 3
    assert memory.get_dialogue_state()["pending_action"] is None


def test_citywide_recent_sales_is_executable_even_if_model_requests_area(monkeypatch):
    async def wrong(*args, **kwargs):
        return {"action": "clarify", "confidence": 0.4, "clarify_ask": "Which Dubai area?"}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", wrong)
    result = asyncio.run(turn_resolve.resolve_turn("show me the recent sales details in dubai", ConversationMemory(None)))
    assert result["action"] == "sales_list"
    assert result["place"] == "Dubai"
    assert result["confidence"] >= 0.7


@pytest.mark.parametrize("question", ["i want recent sales", "i asked recent sales", "I was asking for recent sales"])
def test_sales_correction_keeps_area_and_does_not_choose_stale_cards(monkeypatch, question):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "clarify", "place": "Dubai Marina"})
    memory.active_candidates = [{"name": "Wrong Previous Card", "community": "Dubai Marina"}]

    async def wrong(*args, **kwargs):
        return {"action": "clarify", "subject": "shown_projects", "confidence": 0.4}

    monkeypatch.setattr(turn_resolve, "_resolve_turn", wrong)
    result = asyncio.run(turn_resolve.resolve_turn(question, memory))
    assert result["action"] == "sales_list"
    assert result["subject"] == "area"
    assert result["place"] == "Dubai Marina"
    assert not result.get("project_refs")


@pytest.mark.parametrize("reader", ["recent_sales", "latest_sales", "count_sales"])
def test_recent_sales_sql_has_date_bound_before_paging(monkeypatch, reader):
    calls = []
    monkeypatch.setattr(catalog, "_exact_project_row", lambda *a: None)
    monkeypatch.setattr(catalog, "fetch", lambda sql, params: calls.append((sql, params)) or [])
    args = {"name": ["Marina Cove"]} if reader == "recent_sales" else {"place": "Dubai"}
    getattr(catalog, reader)(**args, months=12)
    sql, params = calls[-1]
    bound = "instance_date >= (now() at time zone 'Asia/Dubai')::date"
    assert bound in sql
    assert 12 in params
    assert "instance_date <= (now() at time zone 'Asia/Dubai')::date" in sql
    if reader == "recent_sales":
        assert sql.index(bound) < sql.index("where rn >")
    else:
        assert "Dubai" not in params


def test_recent_window_defaults_and_explicit_history():
    from app.answers.sales_window import sales_window

    assert sales_window("i want recent sales") == {"months": 12}
    assert sales_window("sales from the last day") == {}
    assert sales_window("recent sales over the last 4 months") == {"months": 4}
    assert sales_window("sales in November 2026") == {"year": 2026, "month": 11}
    assert sales_window("sales in 2009") == {"year": 2009}
    assert sales_window("show me the full history") == {}


def test_typed_count_and_list_share_scope_without_using_page_length(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Al Furjan", "catalog_place_level": "master", "beds": 3})
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda _: ("Al Furjan", "master"))
    calls = []
    rows = [{"project": "Example", "date": "2026-11-30", "price": 750000}]

    def sales(**kwargs):
        calls.append(kwargs)
        return {"count": 187} if kwargs.get("count_only") else {"sales": rows}

    monkeypatch.setattr(catalog, "latest_sales", sales)
    question = "Count recorded apartment sales there from the past three months and show one example."
    actions = [
        {"requested_action": "sales_count", "route": "delegate", "task_relation": "continue",
         "information_source": "market", "quote": "Count recorded apartment sales there from the past three months",
         "months": 3, "home_type": "apartment"},
        {"requested_action": "sales_list", "route": "area_sales", "task_relation": "continue",
         "information_source": "market", "quote": "show one example", "record_limit": 1},
    ]
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    result = asyncio.run(run._execute_compound_plan(question, components, actions, original_question=question))
    assert result["question"] == question and "187" in result["fast_answer"]
    assert result["structured_summary"]["transactions"] == rows
    assert calls[0].get("limit") is None and calls[0]["count_only"]
    assert calls[1]["limit"] == 1 and not calls[1].get("count_only")
    for call in calls:
        assert call["place"] == "Al Furjan" and call["catalog_place_level"] == "master"
        assert call["months"] == 3 and call["property_type"] == "apartment"
        assert call["bedrooms"] is None  # The old project browse did not request a three-bed sale count.


def test_transaction_chart_uses_the_displayed_records_without_refreshing(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "displayed_sales": {
        "place": "Mirdif", "window": {"months": 3}, "records": [
            {"project": "One", "price": 680000, "date": "2026-10-03"},
            {"project": "Two", "price": 710000, "date": "2026-11-03"},
        ],
    }})
    monkeypatch.setattr(catalog, "latest_sales", lambda **_: pytest.fail("Chart must use exactly the displayed records"))
    result = run._chart_turn("Can you graph those prices?", memory, understood=True)
    assert [bar["value"] for bar in result["structured_summary"]["chart"]["bars"]] == [710000, 680000]
    assert "displayed sample" in result["fast_answer"]


def test_non_project_villas_stay_in_page_and_complete_aggregate(monkeypatch):
    calls = []

    def fetch(sql, params):
        calls.append((sql, params))
        if " as n," in sql:
            return [{"n": 41, "value": 1_500_000}]
        return [{"project": None, "sold_on": "2026-11-01", "price": 1_500_000}]

    monkeypatch.setattr(catalog, "fetch", fetch)
    scope = {"place": "The Villa", "catalog_place_level": "master", "property_type": "villa", "months": 9}
    page = catalog.latest_sales(**scope, limit=1)
    aggregate = catalog.latest_sales(**scope, statistic="median")
    assert page["sales"][0]["project"] is None
    assert aggregate["count"] == 41 and aggregate["value"] == 1_500_000
    list_sql, list_params = calls[0]
    aggregate_sql, aggregate_params = calls[1]
    assert list_sql.split("where ", 1)[1].split("order by instance_date", 1)[0].strip() == aggregate_sql.split("from propai_sales where ", 1)[1]
    assert list_params[:-2] == aggregate_params
    assert "property_type_en = 'Villa'" in list_sql
    assert "coalesce(project_name_prop_ai" not in list_sql
    assert "limit" not in aggregate_sql.lower()


def test_chart_does_not_repeat_the_displayed_sales_list():
    from app.answers.turn_resolve import requested_actions

    clause = "Graph the amounts paid in those deals"
    chart = {"quote": clause, "task_relation": "continue", "requested_action": "chart"}
    implicit_list = {**chart, "requested_action": "sales_list"}
    assert requested_actions(clause, {"actions": [implicit_list, chart]}) == [chart]
    list_action = {**implicit_list, "quote": "please list each sale as well"}
    assert requested_actions(f"{clause} and please list each sale as well",
                             {"actions": [chart, list_action]}) == [chart, list_action]


@pytest.mark.parametrize("sale_area", ["Remraam", "Arjan"])
def test_sales_followup_only_retains_the_shortlist_for_its_area(monkeypatch, sale_area):
    from app.answers import recommend

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "place": "Remraam", "catalog_place_level": "master"})
    cards = [
        {"name": "First Residence", "community": "Remraam", "price": 750000, "price_kind": "recent_sale",
         "sales_count": 25, "size_sqft": 800},
        {"name": "Second Residence", "community": "Remraam", "price": 990000, "price_kind": "recent_sale",
         "sales_count": 5, "size_sqft": 800},
    ]
    memory.active_candidates = cards
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(catalog, "latest_sales", lambda **_: {
        "sales": [{"project": "Another Building", "date": "2026-11-30", "price": 755000}]
    })
    monkeypatch.setattr(recommend, "attach_market_activity", lambda _: None)
    components = {"conversation_memory": memory}

    async def followup():
        await run._execute_plan_action(f"Show recent transactions in {sale_area}", components, {
            "route": "area_sales", "requested_action": "sales_list", "information_source": "market",
            "subject": "area", "task_relation": "switch", "place": sale_area,
        })
        return await run._execute_plan_action("Set those options side by side and pick the strongest", components, {
            "route": "delegate", "requested_action": "project_comparison", "information_source": "market",
            "subject": "shown_projects", "task_relation": "switch",
        })

    result = asyncio.run(followup())
    assert memory.get_dialogue_state()["action"] == "sales_list"
    if sale_area != "Remraam":
        assert "Which projects should I compare?" in result["fast_answer"]
        assert not memory.active_candidates
        return
    assert result["question_type"] == "comparison"
    assert result["structured_summary"]["projects"] == cards
    assert "Another Building" not in result["fast_answer"]
    result["requirements"] = [
        ("comparison", "compare all properties"), ("clarification", "which one is best"),
        ("comparison", "compare the net yields"),
    ]
    note = run._with_requirement_coverage(result, result["fast_answer"])
    assert "compare all properties" not in note and "which one is best" not in note
    assert "compare the net yields" in note
