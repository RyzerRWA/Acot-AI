"""Wrong answers found in the 2026-12-23 live check."""
import asyncio
from datetime import date

import pytest

from app.answers import semantic_contract as sc
from app.retrieval import dld_query, propai_catalog

DEVELOPERS = ("AZIZI DEVELOPMENTS", "BEYOND (OMNIYAT)", "DUBAI PROPERTIES", "DUBAI SOUTH", "EMAAR", "IMTIAZ DEVELOPMENT",
              "IMTIAZ REAL ESTATE", "REEF LUXURY DEVELOPMENT", "REEF REAL ESTATE INVESTMENT", "SOBHA")
AGENTS = [{"name": "Ana Lee", "brn": "11111", "agency_name": "Alpha Realty"},
          {"name": "Omar Q", "brn": "22222", "agency_name": "Beta Homes"}]


@pytest.fixture(autouse=True)
def developers(monkeypatch):
    monkeypatch.setattr(dld_query, "_developer_labels", lambda: DEVELOPERS)


@pytest.mark.parametrize("asked, stored", [
    ("Azizi", ["AZIZI DEVELOPMENTS"]), ("AZIZI DEVELOPMENTS", ["AZIZI DEVELOPMENTS"]), ("Emaar Properties", ["EMAAR"]),
    ("Sobha Realty", ["SOBHA"]), ("Omniyat", ["BEYOND (OMNIYAT)"]), ("Dubai South", ["DUBAI SOUTH"]),
    ("Imtiaz", ["IMTIAZ DEVELOPMENT", "IMTIAZ REAL ESTATE"]), ("Imtiaz Development", ["IMTIAZ DEVELOPMENT"]),
    ("Reef Luxury", ["REEF LUXURY DEVELOPMENT"]), ("Nobody Homes", []), ("Aziz", [])])
def test_a_developer_matches_its_stored_spelling(asked, stored):
    assert dld_query._developer_values(asked) == stored


def _count(op, value):
    return dld_query.compile_spec({"table": "sales", "mode": "aggregate", "places": [], "date_from": "2025-01-01",
                                   "date_to": "2026-01-01", "group_by": [], "metrics": [{"fn": "count", "field": "none"}],
                                   "filters": [{"field": "developer", "op": op, "value": value}]}, date(2026, 12, 23))


def test_developer_filter_binds_stored_names_and_never_reports_zero_for_an_unknown_one():
    sql, params = _count("eq", "Azizi")
    assert "developer_group = any(%s)" in sql and ["AZIZI DEVELOPMENTS"] in params
    assert ["AZIZI DEVELOPMENTS", "EMAAR"] in _count("in", "Azizi, Emaar")[1]
    assert "developer_group <> all(%s)" in _count("ne", "Azizi")[0]
    with pytest.raises(ValueError):
        _count("eq", "Nobody Homes")


def test_a_developer_listed_again_as_a_place_does_not_widen_the_count(monkeypatch):
    names = {"master_project_prop_ai": ["AL FURJAN", "DUBAI SOUTH"], "project_name_prop_ai": ["AZIZI RIVIERA 1"],
             "building_name_prop_ai": [], "area_name_prop_ai": []}
    monkeypatch.setattr(dld_query, "_names_in_window", lambda *a: names)
    monkeypatch.setattr(dld_query, "_resolved", lambda raw: None)
    table = dld_query.TABLES["sales"]
    kept = lambda places, developer: dld_query._without_developers(
        {"places": places, "filters": [{"field": "developer", "op": "eq", "value": developer}]}, table, "2025-01-01", "2026-01-01")
    assert kept(["Al Furjan", "Azizi"], "AZIZI") == ["Al Furjan"]
    assert kept(["Al Furjan", "Azizi"], "Emaar") == ["Al Furjan", "Azizi"]
    assert kept(["Dubai South"], "Dubai South") == ["Dubai South"]


def test_the_conversations_developer_is_applied_when_the_drafted_query_omits_it():
    plain = {"filters": [], "group_by": []}
    assert dld_query._with_developer(plain, "Azizi")["filters"] == [{"field": "developer", "op": "eq", "value": "Azizi"}]
    ranked, stated = {"filters": [], "group_by": ["developer"]}, {"filters": [{"field": "developer", "op": "in", "value": "Azizi, Emaar"}]}
    assert dld_query._with_developer(ranked, "Azizi") is ranked and dld_query._with_developer(stated, "Azizi") is stated
    assert dld_query._with_developer(plain, None) is plain and dld_query._with_developer(plain, "Nobody Homes") is plain


BROWSE = {"scope": {"place": "Al Furjan", "search_developers": ["AZIZI DEVELOPMENTS"]}}


def test_they_keeps_the_developer_of_the_projects_just_shown():
    from app.answers.turn_resolve import _ground_search_scope as ground
    plan = {"requested_action": "sales_count", "place": "Al Furjan", "standalone_question": "How many sales did Al Furjan have?"}
    kept = ground("How many sales did they have last year?", plan, {"action": "search"}, BROWSE)
    assert kept["developer"] == "AZIZI DEVELOPMENTS" and "AZIZI" in kept["standalone_question"]
    assert ground("How many sales did Al Furjan have?", plan, {"action": "search"}, BROWSE) is plan
    assert ground("How many sales did they have?", {**plan, "place": "JVC"}, {"action": "search"}, BROWSE).get("developer") is None
    assert ground("How many sales did they have?", plan, {"action": "sales_count"}, BROWSE) is plan
    assert ground("How many sales did they have?", plan, {"action": "search"}, None) is plan


@pytest.mark.parametrize("question, off_plan", [
    ("Show me villas above 10 million in Dubai Hills Estate", False), ("Show me off-plan villas in Dubai Hills Estate", True),
    ("Show me new launches in JVC", True), ("Villas handing over in 2027", True), ("दुबई हिल्स में विला दिखाओ", True)])
@pytest.mark.parametrize("action", ["search", "recommend"])
def test_an_off_plan_filter_must_come_from_the_buyer(question, off_plan, action):
    from app.answers.turn_resolve import _ground_search_scope as ground
    edits = [{"field": "area", "value": "X", "operation": "set"}, {"field": "ready", "value": "false", "operation": "set"}]
    plan = ground(question, {"requested_action": action, "task_relation": "new", "ready": False, "constraints": edits}, {}, None)
    assert (plan["ready"] is False) == off_plan and len(plan["constraints"]) == (2 if off_plan else 1)


def test_a_developers_sales_count_never_uses_the_whole_area(monkeypatch):
    import run
    from types import SimpleNamespace
    seen = {}

    async def answer(question, *args, developer=None):
        seen["developer"] = developer
        return "Azizi had 791 registered sales."

    monkeypatch.setattr(dld_query, "answer", answer)
    memory = SimpleNamespace(llm_client=SimpleNamespace(generate_structured=None, generate=None))
    plan = {"requested_action": "sales_count", "place": "Al Furjan", "developer": "Azizi"}
    assert "791" in asyncio.run(run._developer_sales_turn("q", memory, plan))["fast_answer"] and seen == {"developer": "Azizi"}
    assert asyncio.run(run._developer_sales_turn("q", memory, {**plan, "developer": None})) is None
    assert asyncio.run(run._developer_sales_turn("q", memory, {**plan, "project": "Azizi Raffi"})) is None


def test_a_community_filed_under_two_labels_is_searched_under_both():
    names = {name.upper() for name in propai_catalog._expanded(["Dubai Hills Estate"])}
    assert names == {"DUBAI HILLS ESTATE", "DUBAI HILLS"}


@pytest.mark.parametrize("question, total", [
    ("What would I pay at AED 1,500 per sq ft on 850 sq ft?", "AED 1,275,000"),
    ("How much is an 850 sq ft flat at 1,500 per sqft?", "AED 1,275,000"),
    ("100 sqm at AED 16,000 per sqm", "AED 1,600,000")])
def test_rate_times_area_is_calculated(question, total):
    assert total in sc.rate_times_area(question)


@pytest.mark.parametrize("question", [
    "AED 1,500 per sq ft on 850 sq ft plus 4% fees", "AED 1,500 per sq ft on 850 or 900 sq ft",
    "AED 100 per sq ft a year on 850 sq ft, what is the monthly rent?", "AED 1,500 per sq ft on 80 sqm",
    "$400 per sq ft on 850 sq ft", "What is the price per sq ft in JVC?"])
def test_rate_times_area_never_guesses(question):
    assert sc.rate_times_area(question) is None


class _Memory:
    turns = [{"answer": "Here are 2 agents.", "displayed_agents": AGENTS}]
    llm_client = object()
    last_understanding = {}

    def context(self):
        return {"recent_turns": self.turns}


def test_shown_agents_reach_the_answer_check_as_evidence():
    import run
    from app.retrieval.evidence_capture import capture_evidence

    with capture_evidence() as receipts:
        reply = run._shown_agents_followup("Which agency is the second one with?", _Memory())
    assert "Beta Homes" in reply["fast_answer"] and "Alpha" not in reply["fast_answer"]
    assert [row["data"]["agents"] for row in receipts if row["source"] == "displayed_agents"] == [AGENTS]


def test_web_search_never_adds_an_agent_to_the_licensed_list(monkeypatch):
    import run
    from app.retrieval import web_context

    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(web_context, "public_answer", lambda *a: pytest.fail("searched the web for an agent"))
    internal = run._broker_reply("Recommend an agent", "Here are 2 agents.", AGENTS)
    status = {"verdict": "VALID_LIMITATION", "public_gaps": ["a Dubai Marina specialist"]}
    assert asyncio.run(run._public_search_turn("Recommend an agent", _Memory(), {}, "en", status, "2 agents", internal)) is None


def test_villas_registered_as_land_count_as_villas_everywhere():
    import inspect
    from app.answers import recommend
    from app.database.postgres import LAND_VILLA, VILLA_SALE
    from app.retrieval import propai_catalog as catalog
    assert "bedrooms is not null" in LAND_VILLA  # a possible bare plot stays out
    assert LAND_VILLA in catalog._browse_sale_filters({"property_types": ["villa"]})[0]
    assert LAND_VILLA not in catalog._browse_sale_filters({"property_types": ["townhouse"]})[0]
    assert catalog._browse_sale_filters({"property_types": ["villa"]}) == [f"({VILLA_SALE})"]
    for source in (recommend.fetch_villa_projects_under_budget, recommend.fetch_family_areas):
        assert "VILLA_SALE" in inspect.getsource(source)  # the same rule as prices and searches
    assert "LAND_VILLA" in inspect.getsource(recommend.fetch_ready_offplan_stats)
    sql, _ = dld_query.compile_spec({"table": "sales", "mode": "aggregate", "places": [], "filters": [
        {"field": "property_type", "op": "eq", "value": "Villa"}]}, date(2026, 12, 23))
    assert "bedrooms is null then 'Land'" in sql


def test_a_villa_registered_as_land_is_shown_as_a_villa(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    seen = []
    monkeypatch.setattr(catalog, "fetch", lambda sql, params=(): seen.append(sql) or [])
    catalog.latest_sales("Dubai", property_type="villa")
    assert any("then 'Villa' else property_type_en end) as property_type" in sql for sql in seen)


def test_a_townhouse_project_is_not_an_example_villa():
    from app.answers.intent_turns import _described_as_townhouses as townhouses
    assert townhouses({"description": "A gated community of residential townhouses."})
    assert not townhouses({"description": "Villas and townhouses around a park."})
    assert not townhouses({"description": "406 residential villas."}) and not townhouses({})


def test_one_project_under_two_names_is_shown_once():
    from app.retrieval.propai_catalog import _one_per_location as once
    draft = {"key": "a", "location_key": "X_HILLS", "name": "Hills at Place", "developer": None}
    full = {"key": "b", "location_key": "x_hills", "name": "Hills", "developer": "D"}
    other = {"key": "c", "location_key": "X_OTHER", "name": "Hills", "developer": "D"}
    listing, second = {"key": "d", "location_key": None}, {"key": "e", "location_key": None}
    assert once([draft, other, full, listing, second]) == [full, other, listing, second]
    assert once([draft, full], keep_first=True) == [draft]


@pytest.mark.parametrize("words, exclusive", [
    ("villas above 10 million", True), ("homes over AED 5m", True), ("more than 3 million", True),
    ("10 million and above", False), ("5m or over", False), ("starting from 2 million", False)])
def test_above_a_price_leaves_out_exactly_that_price(words, exclusive):
    import run
    assert bool(run._EXCLUSIVE_FLOOR.search(words)) is exclusive


def test_the_minimum_price_is_strict_only_when_asked(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    seen = []
    monkeypatch.setattr(catalog, "fetch", lambda sql, params=(): seen.append(sql) or [])
    for strict in (True, False):
        catalog.agent_projects({"min_price": 10_000_000, "exclusive_min_price": strict})
    assert "order by sale_price) > %s" in seen[0] and "order by sale_price) >= %s" in seen[1]


def _long_chat(count):
    from app.memory.conversation_memory import ConversationMemory
    memory = ConversationMemory(None)
    for i in range(1, count + 1):
        text = "My budget is 3 million AED and we have a dog" if i == 1 else f"Question number {i}"
        memory.update(user_question=text, answer="ok", question_type="general")
    return memory


def test_a_long_chat_remembers_what_the_buyer_said_first():
    from app.answers.conversation_recall import _quoted_evidence, buyer_messages
    from app.answers.response_validation import conversation_context
    memory = _long_chat(20)
    said = buyer_messages(memory)
    assert len(memory.turns) == 8 and len(said) == 20  # recent turns stay short; only the buyer's words are kept longer
    assert said[1].startswith("My budget is 3 million") and said[20] == "Question number 20"
    quote = {"recall_evidence": [{"field": "budget", "turn": 1, "quote": "budget is 3 million AED"}]}
    assert _quoted_evidence(said, quote)["budget"] == [(1, "budget is 3 million AED")]
    context = conversation_context(memory)
    assert len(context["earlier_buyer_messages"]) == 14 and "dog" in context["earlier_buyer_messages"]["1"]
    assert "earlier_buyer_messages" not in conversation_context(_long_chat(3))
    memory.clear()
    assert buyer_messages(memory) == {}


def test_a_very_long_chat_stays_bounded_and_keeps_its_opening():
    from app.answers.conversation_recall import buyer_messages
    memory = _long_chat(200)
    said = list(buyer_messages(memory).values())
    assert len(said) == memory.MAX_EARLIER + memory.MAX_TURNS
    assert "dog" in said[0] and said[-1] == "Question number 200"


def test_a_budget_stated_alongside_a_search_is_still_recalled():
    from app.answers.conversation_recall import render_recall
    from app.memory.conversation_memory import ConversationMemory

    def recall(text, quote):
        memory = ConversationMemory(None)
        memory.update(user_question=text, answer="ok", question_type="general",
                      retrieval_result={"_information_source": "market"})
        return render_recall(memory, {"recall_fields": ["budget"],
                                      "recall_evidence": [{"field": "budget", "turn": 1, "quote": quote}]})
    assert "my budget is 3 million AED" in recall("Hi, my budget is 3 million AED, show me flats", "my budget is 3 million AED")
    assert "haven't stated" in recall("If my budget is 3 million AED, show me flats", "my budget is 3 million AED")
    assert "haven't stated" in recall("Show me flats under 3 million AED", "under 3 million AED")


@pytest.mark.parametrize("question,expected", [
    ("Based on what I told you about my family, recommend something in Dubai Hills Estate", (2, "apartment", 3_000_000)),
    ("Based on what I told you, recommend a villa in Dubai Hills Estate", (2, "villa", 3_000_000)),
])
def test_what_i_told_you_uses_the_buyers_needs_not_the_last_search(monkeypatch, question, expected):
    import run
    from app.answers.buyer_context import remember_stated_purchase_brief
    from app.memory.conversation_memory import ConversationMemory
    memory = ConversationMemory(None)
    remember_stated_purchase_brief(memory, "Hi, my budget is 3 million AED and I need a 2 bedroom apartment for my family of four.")
    seen = {}
    monkeypatch.setattr("app.retrieval.propai_catalog.exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr("app.answers.intent_turns.recommend_data_turn", lambda q, m, route: seen.update(route))
    run._recommend_from_buyer_requirements(question, memory, {
        "requested_action": "recommend", "place": "Dubai Hills Estate", "home_type": "villa", "budget_aed": 10_000_000})
    assert (seen["bedrooms"], seen["property_type"], seen["budget_aed"]) == expected


def test_a_rejected_reply_does_not_lose_what_the_buyer_said(monkeypatch):
    import asyncio
    import run
    from app.memory.conversation_memory import ConversationMemory

    async def nothing(*args, **kwargs):
        return None

    async def rejected(*args, **kwargs):
        raise RuntimeError("no accepted reply")
    monkeypatch.setattr(run, "_metro_turn", nothing)
    monkeypatch.setattr(run, "_review_and_repair", rejected)
    memory = ConversationMemory(None)
    asyncio.run(run._validated_chat_turn("My budget is 3 million AED and I need a 2 bedroom apartment for my family",
                                         {"conversation_memory": memory}, "en"))
    assert memory.buyer_context["budget_aed"]["value"] == 3_000_000 and memory.buyer_context["bedrooms"]["value"] == 2


@pytest.mark.parametrize("question,expected", [
    ("Recommend villas above 10 million in Dubai Hills Estate", "gt"),
    ("Recommend villas over AED 10,000,000", "gt"),
    ("Recommend villas at 10 million and above", "gte"),
    ("Recommend villas from at least AED 10 million", "gte"),
    ("Recommend villas under 10 million", None),
    ("Recommend villas for 10 million", None),
    ("Recommend villas, I can't go over 10 million", None),
    ("Recommend villas no more than 10 million", None),
    ("Budget 10 million, villas over 5,000 sqft with sales over the last 2 years", None),
])
def test_a_recommendation_reads_a_minimum_price_as_a_minimum(question, expected):
    from app.answers.intent_turns import recommendation_requirements
    filters = recommendation_requirements(question, {})
    if expected:
        assert filters["min_price"] == 10_000_000 and "max_price" not in filters
        assert filters["exclusive_min_price"] is (expected == "gt")
    else:
        assert filters["max_price"] == 10_000_000 and "min_price" not in filters


def test_a_minimum_price_recommendation_lists_only_homes_above_it(monkeypatch):
    from app.answers import intent_turns
    from app.memory.conversation_memory import ConversationMemory

    def rows(filters, **_):
        return [{"name": name, "price": price, "price_kind": "recent_sale", "sale_evidence_scoped": True, "sales_count": 9,
                 "last_sold_on": "2026-12-01", "last_sale": "2026-12-01"}
                for name, price in (("Cheap", 5_000_000), ("Exact", 10_000_000), ("Dear", 12_000_000), ("Dearer", 20_000_000))], []
    monkeypatch.setattr(intent_turns, "_recommend_pool", rows)
    memory = ConversationMemory(None)
    turn = intent_turns.recommend_data_turn("Recommend villas above 10 million", memory, {"intent": "recommend", "kind": "filtered"})
    assert {row["name"] for row in turn["structured_summary"]["projects"]} == {"Dear", "Dearer"}
    assert "above AED 10,000,000" in turn["fast_answer"] and "at or below" not in turn["fast_answer"]
    assert "budget" not in turn["fast_answer"].lower()
    state = memory.get_dialogue_state()  # "show me more" keeps the minimum
    assert (state["budget_aed"], state["search_budget_operator"]) == (10_000_000, "gt")
