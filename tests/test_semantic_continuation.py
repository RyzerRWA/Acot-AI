import asyncio

import pytest

import run
from app.answers.plan_scope import (date_scope, normalize_scope_slots, requested_scope_is_unchanged,
                                    select_displayed_candidates, shown_comparison_keeps_scope)
from app.answers.turn_resolve import resolve_contextual_turn
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog


def execute(memory, question, action, **fields):
    decision = {"requested_action": action, "route": "delegate", **fields}
    return asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, decision))


def test_developers_follow_the_latest_sales_page_instead_of_older_project_cards(monkeypatch):
    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "Old shortlist", "entity_type": "project"}]
    memory.set_dialogue_state({"action": "sales_list", "place": "Dubai Marina", "displayed_sales": {
        "place": "Dubai Marina", "records": [{"project": "Harbour Point"}, {"project": "Harbour Point"}, {"project": "West Court"}],
    }})
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [
        {"name": name, "master_project": "Dubai Marina", "developer": name + " Developer"},
        {"name": name, "master_project": "Business Bay", "developer": "Wrong Developer"},
    ])
    reply = execute(memory, "Who built each of those?", "attribute", subject="shown_projects", attribute="developer",
                    result_page=1, entities=[{"kind": "project", "role": "reference", "name": "Old shortlist"}])
    assert reply["fast_answer"].count("Harbour Point Developer") == 1
    assert "West Court Developer" in reply["fast_answer"]
    assert "Old shortlist" not in reply["fast_answer"] and "Wrong Developer" not in reply["fast_answer"]


def test_search_by_saved_buyer_requirements_ignores_unrelated_cards(monkeypatch):
    from app.answers import intent_turns

    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "Old shortlist", "entity_type": "project"}]
    memory.buyer_context = {key: {"value": value} for key, value in {
        "location": "Al Furjan", "bedrooms": 2, "property_type": "apartment",
        "readiness": "completed", "budget_aed": 1_800_000, "purpose": "family home",
    }.items()}
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    calls = []

    def recommend(question, memory, route):
        calls.append(route)
        return run._fast_answer(question, "One match", projects=[{
            "name": "Eligible", "price_kind": "recent_sale", "price": 1_600_000,
            "bedroom_min": 2, "bedroom_max": 2, "sales_count": 8,
        }])

    monkeypatch.setattr(intent_turns, "recommend_data_turn", recommend)
    reply = execute(memory, "Find projects that fit my current requirements.", "recommend", subject="shown_projects", kind="shortlist")
    assert {key: calls[0][key] for key in ("subject", "budget_aed", "bedrooms", "property_type", "ready_only", "goal")} == {
        "subject": "Al Furjan", "budget_aed": 1_800_000, "bedrooms": 2, "property_type": "apartment", "ready_only": True, "goal": "family",
    }
    assert "AED 200,000 below your price cap" in reply["fast_answer"]
    assert "8 matching sales" in reply["fast_answer"] and not memory.active_candidates
    from app.answers.requirement_coverage import coverage_note

    assert not coverage_note([("comparison", "explain why each is suitable")], reply["fast_answer"], reply)


def test_space_value_uses_matched_project_price_per_sqft(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "beds": 2, "search_property_type": "apartment", "ready_only": True})
    memory.active_candidates = [{"name": name, "location_key": key, "entity_type": "project"}
                                for name, key in (("West Court", "one"), ("Harbour Point", "two"))]
    calls = []

    def median(**kwargs):
        calls.append(kwargs)
        return {"value": 1_200 if kwargs["project_key"] == "one" else 1_500, "count": 7}

    monkeypatch.setattr(propai_catalog, "latest_sales", median)
    reply = execute(memory, "Which gives me more floor area for the same money?", "project_comparison",
                    subject="shown_projects", requested_metric="median_sale_price_per_sqft")
    assert reply["fast_answer"].startswith("**West Court**")
    assert "**What that means:**" in reply["fast_answer"] and "compare the actual floor area" in reply["fast_answer"]
    assert {row["project_key"] for row in calls} == {"one", "two"}
    assert all(row["bedrooms"] == 2 and row["property_type"] == "apartment"
               and row["statistic"] == "median_price_per_sqft" and row["sales_scope"] == {"status": "Existing"} for row in calls)


def test_stated_preferences_and_location_choice_preserve_the_buyer_budget():
    from app.answers.buyer_context import confirmed_preference_update, remember_stated_purchase_brief

    memory = ConversationMemory(None)
    remember_stated_purchase_brief(memory, "My family is moving to Dubai and our budget is AED 900,000. Can you help us find an apartment?")
    proposed = confirmed_preference_update(memory, "We prefer ready one-bedroom flats in Dubai Marina or Business Bay.")
    assert proposed["bedrooms"]["value"] == 1 and proposed["readiness"]["value"] == "ready"
    assert confirmed_preference_update(memory, "Al Furjan.") is None
    selected = confirmed_preference_update(memory, "Business Bay.")
    assert selected["location"]["value"] == "Business Bay" and selected["budget_aed"]["value"] == 900_000
    remember_stated_purchase_brief(memory, "My family wants to rent an apartment. Our budget is AED 60,000 per year.")
    assert memory.buyer_context["budget_aed"]["value"] == 900_000


def test_recommendation_goal_switch_uses_exact_selected_ids_and_purchase_filters(monkeypatch):
    from app.answers import intent_turns, recommend

    memory = ConversationMemory(None)
    memory.active_candidates = [
        {"name": name, "key": key, "id": key, "entity_type": "project", "sales_count": 12, "rent_count": 8}
        for name, key in (("North Terrace", "one"), ("Court Residences", "two"), ("Palm Row", "three"))
    ]
    memory.set_dialogue_state({"action": "recommend", "place": "Test Area", "beds": 0, "budget_aed": 800_000,
                               "ready_only": True, "search_property_type": "apartment", "search_budget_operator": "lt"})
    calls = []

    def eligible(question, rows, scope):
        calls.append(([row["id"] for row in rows], scope))
        return rows

    rank = recommend.rank_projects

    def rank_without_database(rows, **options):
        calls.append(options)
        return rank(rows, **{**options, "attach_sales": False})

    monkeypatch.setattr(intent_turns, "eligible_shown_projects", eligible)
    monkeypatch.setattr(recommend, "rank_projects", rank_without_database)
    common = dict(subject="shown_projects", task_relation="switch", result_mode="reuse")
    first = execute(memory, "I would live in number two or three. Which do you favour?", "recommend",
                    result_positions=[2, 3], purpose="owner_occupation", **common)
    assert {row["id"] for row in first["structured_summary"]["projects"]} == {"two", "three"}
    memory.turns.append({"compared_projects": first["structured_summary"]["projects"]})
    second = execute(memory, "Which of that pair would you pick as an investment?", "recommend",
                     purpose="investment", **common)
    assert {row["id"] for row in second["structured_summary"]["projects"]} == {"two", "three"}
    assert [calls[1]["goal"], calls[3]["goal"]] == ["family", "invest"]
    assert all(scope["beds"] == 0 and scope["budget_aed"] == 800_000 and scope["ready_only"]
               and scope["search_budget_operator"] == "lt" for _, scope in (calls[0], calls[2]))
    invalid = execute(memory, "How about the eighth one?", "recommend", result_positions=[8], **common)
    assert invalid["action_status"] == "clarification"
    assert len(calls) == 4


def test_new_recommendation_alternatives_use_saved_recommendation_scope(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "kind": "filtered", "place": "Test Area",
                               "beds": 2, "budget_aed": 1_500_000, "exclude_names": ["First Building"]})
    seen = []

    def next_recommendation(question, memory, *, more):
        seen.append((more, memory.get_dialogue_state()["budget_aed"]))
        return run._fast_answer(question, "Next qualifying option")

    monkeypatch.setattr(run, "_execute_recommend_from_state", next_recommendation)
    turn = execute(memory, "What other options fit that brief?", "page_next", subject="shown_projects",
                   task_relation="continue", result_mode="advance")
    assert turn["fast_answer"] == "Next qualifying option"
    assert seen == [(True, 1_500_000)]


def test_single_ordinal_sales_reads_original_page_and_keeps_cohort(monkeypatch):
    memory = ConversationMemory(None)
    rows = [{"name": f"Terrace {i}", "key": f"catalog-{i}", "entity_type": "project"} for i in (1, 2, 3)]
    memory.project_browse = {"scope": {"beds": 1, "search_property_type": "apartment"}, "pages": [rows]}
    memory.active_candidates = rows[:2]
    memory.turns.append({"project_market_comparison": {
        "projects": rows[1:], "bedrooms": 1, "home_type": "apartment",
        "date_from": "2026-03-01", "date_to": "2026-04-01",
    }})
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [
        {"name": name, "catalog_key": "catalog-3", "key": "records-3"},
        {"name": name, "catalog_key": "unrelated", "key": "wrong-records"},
    ])
    calls = []

    def records(question, memory, decision, *, selection):
        calls.append((decision, selection))
        return run._fast_answer(question, "Two recorded sales")

    monkeypatch.setattr(run, "_planned_project_sales", records)
    turn = execute(memory, "Show the two newest deals for number three on the original page, same period.",
                   "sales_list", subject="named_project", result_positions=[3], result_page=1,
                   task_relation="switch", result_mode="reuse", record_limit=2)
    assert turn["fast_answer"] == "Two recorded sales"
    decision, selection = calls[0]
    assert selection == [{"name": "Terrace 3", "key": "records-3"}]
    assert decision["beds"] == 1 and decision["home_type"] == "apartment" and decision["record_limit"] == 2
    assert {row["field"]: row["value"] for row in decision["constraints"]} == {
        "from_date": "2026-03-01", "to_date": "2026-03-31",
    }


def test_catalog_only_project_overview_uses_exact_record_without_sales(monkeypatch):
    row = {"name": "Example Tower", "catalog_key": "registered-project-1", "developer": "EXAMPLE DEVELOPER",
           "status_group": "Cancelled", "development_status": "CANCELLED", "master_project": None, "area": None}
    monkeypatch.setattr(propai_catalog, "catalog_only_project_candidates", lambda name: [row] if name == row["name"] else [])
    monkeypatch.setattr(propai_catalog, "community_qualified_project_candidates", lambda name: [])
    monkeypatch.setattr(propai_catalog, "place_named", lambda text: "Dubai Marina" if "Dubai Marina" in text else None)

    result = run._catalog_only_project_turn("Give details of Example Tower", "Example Tower")
    assert "EXAMPLE DEVELOPER" in result["fast_answer"] and "Cancelled" in result["fast_answer"]
    assert "couldn’t verify its location, sales, or rental figures" in result["fast_answer"]
    assert [card["name"] for card in result["structured_summary"]["projects"]] == ["Example Tower"]
    assert not result["structured_summary"].get("transactions")

    scoped = run._catalog_only_project_turn("Is Example Tower in Dubai Marina?", "Example Tower")
    assert "confirm the full name or community" in scoped["fast_answer"]
    assert not scoped["structured_summary"]["projects"]


def test_cancelled_project_overview_labels_separate_completed_match(monkeypatch):
    exact = {"name": "Example Tower", "catalog_key": "cancelled", "developer": "EXAMPLE OWNER", "status_group": "Cancelled"}
    linked = {"name": "Example Marina Tower", "catalog_key": "completed", "location_key": "verified-linked-key",
              "master_project": "Dubai Marina", "developer": "MARINA OWNER", "status_group": "Completed",
              "completion_date": "2021-02-01"}
    unrelated = {**linked, "location_key": "other", "master_project": "Business Bay"}
    monkeypatch.setattr(propai_catalog, "catalog_only_project_candidates", lambda name: [exact])
    monkeypatch.setattr(propai_catalog, "place_named", lambda text: None)
    monkeypatch.setattr(propai_catalog, "fetch", lambda query, args: [linked, unrelated])
    queries = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **filters: queries.append(filters) or {"value": 1_150_000})

    result = run._catalog_only_project_turn("Tell me about Example Tower", "Example Tower")
    answer = result["fast_answer"]
    assert "Example Marina Tower" in answer and "Completed in February 2021" in answer and "AED 1,150,000" in answer
    assert "The exact **Example Tower** entry is marked **Cancelled**" in answer
    assert queries == [{"project_key": "verified-linked-key", "months": 12, "statistic": "median"}]
    assert [row["key"] for row in result["structured_summary"]["projects"]] == ["completed", "cancelled"]


def test_project_sales_clarification_keeps_the_original_request(monkeypatch):
    memory = ConversationMemory(None)
    linked = {"name": "Harbour View Tower", "key": "harbour-linked", "master_project": "Harbour"}
    cancelled = {"name": "View Tower", "catalog_key": "cancelled", "status_group": "Cancelled"}
    memory.active_candidates = [{**row, "entity_type": "project"} for row in (linked, cancelled)]
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [linked] if name == linked["name"] else [])
    monkeypatch.setattr(propai_catalog, "catalog_only_project_candidates", lambda name: [cancelled] if name == cancelled["name"] else [])
    monkeypatch.setattr(propai_catalog, "place_named", lambda text: None)
    queries = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **kwargs: queries.append(kwargs) or {"sales": []})
    first = execute(memory, "Show two recorded sales of one-bed apartments under AED 900,000 from April 2025",
                    "sales_list", subject="named_project", task_relation="switch", beds=1, home_type="apartment",
                    year=2025, month=4, budget_aed=900_000, record_limit=2)
    assert first["action_status"] == "clarification"
    assert "**Harbour View Tower**" in first["fast_answer"] and "**View Tower**" in first["fast_answer"]

    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    context = {}
    cancelled_result = asyncio.run(run._prepare_acot_turn_inner("View Tower", components, coverage_context=context))
    assert "recorded sales for **View Tower**" in cancelled_result["fast_answer"]
    assert "Cancelled" in cancelled_result["fast_answer"]
    assert not queries
    assert context["decision"]["requested_action"] == "sales_list"

    resumed = asyncio.run(run._prepare_acot_turn_inner("Harbour View Tower", components, coverage_context={}))
    assert "Harbour View Tower" in resumed["fast_answer"]
    assert len(queries) == 1
    query = queries[0]
    assert (query["project_key"], query["year"], query["month"]) == ("harbour-linked", 2025, 4)
    assert query["bedrooms"] == 1 and query["property_type"] == "apartment"
    assert query["max_price"] == 900_000 and query["exclusive_max_price"]
    assert memory.get_dialogue_state()["limit"] == 2
    assert memory.pending_project_sales is None


def test_new_greeting_does_not_reuse_pending_project_sales():
    memory = ConversationMemory(None)
    execute(memory, "Show recent sales", "sales_list", subject="named_project")
    assert memory.pending_project_sales
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    result = asyncio.run(run._prepare_acot_turn_inner("hello", components, coverage_context={}))
    assert result["small_talk"]
    assert memory.pending_project_sales is None


def test_scoped_ordinal_comparison_keeps_ids_and_cohort_when_switching_to_leases(monkeypatch):
    memory = ConversationMemory(None)
    memory.active_candidates = [
        {"name": name, "key": f"catalog-{i}", "entity_type": "project"}
        for i, name in enumerate(("Lake Court", "Harbour View", "Cove Point"), 1)
    ]
    lookups = []
    def exact(name):
        lookups.append(name)
        row = next(item for item in memory.active_candidates if item["name"] == name)
        return [{"name": name, "catalog_key": row["key"], "key": row["key"].replace("catalog", "sale")}]

    sale_queries = []
    def sales(**filters):
        sale_queries.append(filters)
        return {"value": 1_000_000, "count": 6, "last_sale": "2026-04-17"}

    lease_queries = []
    def leases(keys, **filters):
        lease_queries.append((keys, filters))
        return {key: {"median": 80_000, "count": 4} for key in keys}

    monkeypatch.setattr(propai_catalog, "exact_project_candidates", exact)
    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    first = execute(memory, "Of the second and third developments, which logged a two-bedroom sale most recently in April 2026?",
                    "project_comparison", subject="shown_projects", requested_metric="latest_sale_date")
    assert [row["name"] for row in first["structured_summary"]["projects"]] == ["Harbour View", "Cove Point"]
    assert {item["project_key"] for item in sale_queries} == {"sale-2", "sale-3"}
    memory.update(user_question=first["question"], standalone_question=first["standalone_question"],
                  answer=first["fast_answer"], retrieval_result=first["retrieval_result"])
    second = execute(memory, "Compare leases for the same pair and period.", "project_comparison", subject="shown_projects",
                     result_mode="reuse", task_relation="switch", evidence_sources=["leases"],
                     requested_metrics=["median_annual_rent", "rental_contract_count"], constraints=[
                         {"field": "from_date", "operation": "set", "value": "2026-04-01"},
                         {"field": "to_date", "operation": "set", "value": "2026-05-01"},
                     ])
    assert lease_queries == [(["sale-2", "sale-3"], {"bedrooms": 2, "property_type": None,
                              "date_from": "2026-04-01", "date_to": "2026-05-01"})]
    assert sorted(lookups) == ["Cove Point", "Harbour View"]
    assert "Lake Court" not in second["fast_answer"]
    assert "| Project | Median annual rent | Registered contracts |" in second["fast_answer"]


@pytest.mark.parametrize(("metric", "row", "lead"), [
    ("median_annual_rent", {"median": 80_000, "count": 4, "latest": "2026-04-22"},
     "The median registered rent at **Lake Court** was **AED 80,000 per year**."),
    ("latest_lease_date", {"median": 80_000, "count": 4, "latest": "2026-04-22"},
     "The latest registered lease for **Lake Court** started on **2026-04-22**."),
    ("rental_contract_count", {"median": 80_000, "count": 1, "latest": "2026-04-22"},
     "I found **1 registered rental contract** for **Lake Court** in this period."),
    ("median_annual_rent", None,
     "I found no matching registered rental contracts for **Lake Court** in this period"),
])
def test_single_project_rental_presentation_keeps_verified_scope(monkeypatch, metric, row, lead):
    lookups = []

    def leases(keys, **filters):
        lookups.append((keys, filters))
        return {"lease-key": row} if row is not None else {}

    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    turn = asyncio.run(run._scoped_project_market_comparison(
        "Show registered rents for two-bedroom apartments from 2026-04-01 to 2026-04-30",
        ConversationMemory(None),
        {"requested_action": "registered_rents", "subject": "named_project", "project": "Lake Court",
         "requested_metric": metric, "home_type": "apartment", "beds": 2, "evidence_sources": ["leases"]},
        verified_project={"name": "Lake Court", "id": "lake-id", "key": "lake-key", "verified_sale_key": "lease-key"},
    ))
    text = turn["fast_answer"]
    assert text.startswith(lead)
    assert "|" not in text and "compare" not in text
    assert "**Unit type:** 2-bedroom (apartment)" in text
    assert "**Period:** 2026-04-01 to 2026-04-30" in text
    if row:
        assert "AED 80,000 per year" in text
        assert "Current asking rents may differ" in text
    else:
        assert "there is no median rent to report" in text
        assert "**Registered contracts:** 0" in text and "AED 0" not in text
    assert lookups == [(["lease-key"], {"bedrooms": 2, "property_type": "apartment",
                                       "date_from": "2026-04-01", "date_to": "2026-05-01"})]
    assert turn["structured_summary"]["projects"][0]["id"] == "lake-id"


def test_comparison_resumes_after_invalid_project_positions(monkeypatch):
    memory = ConversationMemory(None)
    memory.active_candidates = [
        {"name": f"Building {i}", "key": f"catalog-{i}", "entity_type": "project"}
        for i in (1, 2, 3)
    ]
    calls = []
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [
        {"name": name, "catalog_key": f"catalog-{name[-1]}", "key": f"sales-{name[-1]}"}
    ])
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **kwargs: calls.append(kwargs) or {"count": 0})
    first = execute(memory, "Compare the second and fourth buildings by studio sale prices in April 2026.",
                    "project_comparison", subject="shown_projects", result_positions=[2, 3],
                    requested_metric="median_sale_price", beds=0, year=2026, month=4)
    assert first["action_status"] == "clarification"
    assert not calls
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    context = {"decision": {"requested_action": "project_comparison", "subject": "shown_projects",
                            "task_relation": "continue", "result_mode": "reuse", "result_positions": [2, 3]}}
    resumed = asyncio.run(run._prepare_acot_turn_inner("Use the second and third instead.", components, coverage_context=context))
    assert [row["name"] for row in resumed["structured_summary"]["projects"]] == ["Building 2", "Building 3"]
    assert {query["project_key"] for query in calls} == {"sales-2", "sales-3"}
    assert all(query["bedrooms"] == 0 and query["sales_scope"]["date_to"] == "2026-05-01" for query in calls)
    assert context["execution_path"] == "project_comparison_clarification"
    assert memory.pending_project_comparison is None


def test_semantic_next_page_uses_the_scoped_cursor_after_an_aggregate(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({
        "action": "sales_count", "place": "Marina", "catalog_place_level": "master",
        "beds": 0, "strict_budget": True, "budget_aed": 800_000,
        "sale_property_type": "apartment", "sales_window": {"months": 7},
        "displayed_sales": {"next_offset": 4}, "limit": 2,
    })
    calls = []

    def sales(**query):
        calls.append(query)
        offset = query["offset"]
        return {"sales": [{"transaction_id": str(offset), "date": "2025-01-01",
                           "project": "Example Tower", "price": 750_000, "bedrooms": 0}]}

    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    execute(memory, "What comes after the entries I saw?", "page_next", record_limit=3)
    execute(memory, "Continue from there", "page_next")
    assert [query["offset"] for query in calls] == [4, 5]
    assert all(query["months"] == 7 and query["bedrooms"] == 0 and query["exclusive_max_price"]
               and query["property_type"] == "apartment" and query["include_record_identity"] for query in calls)


def test_normalizes_calendar_month_and_studio_as_typed_slots():
    plan = normalize_scope_slots({"requested_action": "sales_list", "constraints": [
        {"field": "month", "operation": "set", "value": "2025-04"},
        {"field": "property_type", "operation": "set", "value": "studio apartment"},
    ]})
    assert (plan["year"], plan["month"], plan["beds"], plan["home_type"]) == (2025, 4, 0, "apartment")


def test_calendar_month_does_not_expand_to_first_day_of_the_next_month():
    decision = {"month": 4, "year": 2025, "constraints": [
        {"field": "from_date", "operation": "set", "value": "2025-04-01"},
        {"field": "to_date", "operation": "set", "value": "2025-05-01"},
    ]}
    assert date_scope("April instead", decision, {}, carry=False) is None
    assert date_scope("From 2025-04-01 to 2025-05-01 inclusive", decision, {}, carry=False) == {
        "date_from": "2025-04-01", "date_to": "2025-05-02",
    }


def test_extremum_copied_into_a_filter_edit_does_not_erase_the_list_cursor(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_stat", "place": "Area A", "catalog_place_level": "master"})
    calls = []

    def fetch(**query):
        calls.append(query)
        return {"sales": [{"project": "Test Tower", "date": "2025-04-01", "price": 600_000,
                           "transaction_id": str(query["offset"])}]}

    monkeypatch.setattr(propai_catalog, "latest_sales", fetch)
    execute(memory, "April instead, give me two matches", "sales_stat", subject="area", task_relation="continue",
            year=2025, month=4, record_limit=2, stat="cheapest", stat_evidence="give me two matches")
    execute(memory, "And the next two", "page_next", subject="area", task_relation="continue", record_limit=2)
    assert [query["offset"] for query in calls] == [0, 1]
    assert all(query["month"] == 4 and not query.get("price_extreme") for query in calls)


def test_explicit_price_order_survives_same_cohort_aggregate_and_next_page(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Area A", "catalog_place_level": "master"})
    calls = []

    def fetch(**query):
        calls.append(query)
        if query.get("statistic"):
            return {"count": 5, "value": 610_000, "statistics": {"mean": 630_000}}
        return {"sales": [{"project": "Test Tower", "date": "2025-04-01", "price": 600_000,
                           "transaction_id": str(query["offset"])}]}

    monkeypatch.setattr(propai_catalog, "latest_sales", fetch)
    execute(memory, "List the cheapest two", "sales_list", subject="area", task_relation="continue",
            record_limit=2, sale_order="price_asc")
    aggregate = execute(memory, "Mean, median and count for that group", "sales_stat", subject="area", task_relation="continue",
                        requested_metrics=["median_sale_price", "mean_sale_price", "sale_count"])
    execute(memory, "One more record in this order", "page_next", subject="area", task_relation="continue")
    assert calls[1]["statistic"] == "median" and calls[1]["statistics"] == ("mean",)
    assert all(fragment in aggregate["fast_answer"] for fragment in ("610,000", "630,000", "**5**"))
    assert calls[2]["offset"] == 1 and calls[2]["order"] == "price_asc" and calls[2]["limit"] == 1


def test_semantic_navigation_prevents_a_fresh_sales_list_after_an_aggregate():
    async def model(_prompt):
        return ('{"route":"area_sales","requested_action":"sales_list","information_source":"market",'
                '"task_relation":"continue","result_mode":"advance","record_limit":3}')

    decision = asyncio.run(resolve_contextual_turn("वहीं से आगे तीन दिखाओ", ConversationMemory(None), model))
    assert decision["requested_action"] == "page_next" and decision["record_limit"] == 3


def test_sale_extremum_uses_full_scope_and_does_not_consume_pagination(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "catalog_place_level": "master",
                               "beds": 0, "budget_aed": 800_000, "strict_budget": True,
                               "sales_window": {"months": 8}, "sale_property_type": "apartment",
                               "displayed_sales": {"next_offset": 4, "place": "Business Bay", "bedrooms": 0,
                                                   "property_type": "apartment", "window": {"months": 8},
                                                   "max_price": 800_000, "exclusive_max_price": True}})
    queries = []

    def sales(**query):
        queries.append(query)
        return {"sales": [{"project": "Example Tower", "date": "2025-01-01", "price": 400_000, "bedrooms": 0}]}

    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    result = execute(memory, "Find the least expensive deal in that cohort", "sales_list", subject="area",
                     task_relation="continue", stat="cheapest", requested_metric="recorded_sale_price")
    assert queries[0]["price_extreme"] == "cheapest" and queries[0]["limit"] == 1 and queries[0]["months"] == 8
    assert "400,000" in result["fast_answer"]
    assert memory.get_dialogue_state()["displayed_sales"]["next_offset"] == 4


def test_named_project_filter_edit_preserves_prior_price_operator_and_project_key(monkeypatch):
    from app.answers import project_facts

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Example Tower", "sale_project_key": "catalog-key",
                               "beds": 2, "budget_aed": 800_000, "strict_budget": True,
                               "year": 2025, "month": 4, "sale_property_type": "apartment"})
    row = {"name": "Example Tower", "key": "catalog-key"}
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [row])
    monkeypatch.setattr(project_facts, "project_choice", lambda question, matches: (row, None, []))
    queries = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **kwargs: queries.append(kwargs) or {"sales": []})
    execute(memory, "Switch to one bedroom in that building", "sales_list", subject="named_project",
            project="Example Tower", task_relation="continue", budget_aed=800_000,
            constraints=[{"field": "bedrooms", "operation": "set", "value": "1"},
                         {"field": "budget_aed", "operation": "keep", "value": "800000"}])
    assert queries[0]["project_key"] == "catalog-key"
    assert queries[0]["bedrooms"] == 1 and (queries[0]["year"], queries[0]["month"]) == (2025, 4)
    assert queries[0]["max_price"] == 800_000 and queries[0]["exclusive_max_price"]


def test_project_continuation_reuses_the_sort_and_excludes_previous_results(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Business Bay", "ready_only": True,
                               "source_question": "Find ready projects", "limit": 2})
    calls = []

    def browse(filters, *, limit, sort, skip_names):
        calls.append((filters, limit, sort, skip_names))
        rows = [{"id": str(i), "name": f"Tower {i}"} for i in range(5)]
        return [row for row in rows if row["name"] not in (skip_names or [])][:limit], len(rows), None

    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", browse)
    first = run._execute_search_from_state("Find ready projects", memory)
    second = execute(memory, "What else fits?", "page_next")
    last = execute(memory, "Keep going", "page_next")
    assert [{row["id"] for row in turn["structured_summary"]["projects"]} for turn in (first, second, last)] == [
        {"0", "1"}, {"2", "3"}, {"4"},
    ]
    assert len({call[2] for call in calls}) == 1
    assert all(call[0]["ready_only"] and call[1] == 2 for call in calls)
    assert "more" in second["fast_answer"] and "ready projects" in second["fast_answer"]


def test_repeat_is_explicit_and_replays_the_assistant_answer():
    memory = ConversationMemory(None)
    memory.turns.append({"user_question": "Summarize this", "answer": "Prior assistant answer."})
    assert execute(memory, "Say it once more", "repeat_answer")["fast_answer"] == "Prior assistant answer."


@pytest.mark.parametrize("operation, amount, expected", [("keep", "990000", True),
                                                        ("lt", "900000", True), ("lt", "800000", False),
                                                        ("lte", "900000", False)])
def test_comparison_of_displayed_projects_preserves_filter_contract(operation, amount, expected):
    state = {"budget_aed": 900_000, "search_budget_operator": "lt"}
    plan = {"requested_action": "project_comparison", "subject": "shown_projects", "budget_aed": 900_000,
            "constraints": [{"field": "budget_aed", "operation": operation, "value": amount}]}
    assert shown_comparison_keeps_scope(plan, state) == expected


def test_displayed_comparison_uses_only_selected_card_identities():
    rows = [{"name": "Same Label", "id": "a"}, {"name": "Same Label", "id": "b"},
            {"name": "Other Tower", "id": "c"}]
    assert select_displayed_candidates(rows, ["b", "Other Tower"], []) == rows[1:]
    assert select_displayed_candidates(rows, ["Same Label"], []) == []
    assert select_displayed_candidates(rows, [], ["a"]) == rows[1:]


def test_next_page_accepts_copied_filters_but_preserves_strict_price():
    state = {"action": "sales_list", "place": "Jumeirah Village Circle", "strict_budget": True,
             "budget_aed": 1_200_000, "sales_window": {"months": 12}, "beds": 1}
    constraints = [{"field": "area", "operation": "set", "value": "JVC"},
                   {"field": "ready", "operation": "set", "value": "false"},
                   {"field": "budget_aed", "operation": "lt", "value": "1200000"}]
    assert requested_scope_is_unchanged({"constraints": constraints}, state)
    constraints[-1]["operation"] = "lte"
    assert not requested_scope_is_unchanged({"constraints": constraints}, state)


def test_saved_developer_filter_reuses_canonical_group_without_switching(monkeypatch):
    monkeypatch.setattr(propai_catalog, "developers_in_question",
                        lambda question: ["Verified Group"] if question.endswith("Verified") else ["Other Group"])
    state = {"action": "search", "search_developers": ["Verified Group"]}
    field = {"field": "developer", "operation": "set", "value": "Verified"}
    assert requested_scope_is_unchanged({"constraints": [field]}, state)
    assert not requested_scope_is_unchanged({"constraints": [{**field, "value": "Different"}]}, state)


def test_combined_price_metric_and_count_keep_the_same_cohort():
    from app.answers.turn_resolve import coalesce_sales_count_and_statistic

    stat = {"requested_action": "sales_stat", "requested_metric": "median_sale_price", "stat": "median",
            "subject": "area", "place": "Area A", "task_relation": "continue", "secondary_actions": ["sales_count"]}
    count = {"requested_action": "sales_count", "subject": "area", "place": "Area A", "task_relation": "continue"}
    combined = coalesce_sales_count_and_statistic(stat, [count])
    assert combined["requested_action"] == "sales_stat" and combined["stat"] == "median"
    assert combined["secondary_actions"] == []
    assert coalesce_sales_count_and_statistic(stat, [{**count, "place": "Area B"}]) is None


def test_project_attributes_read_the_saved_page_after_switching_areas():
    memory = ConversationMemory(None)
    memory.project_browse = {"scope": {"action": "search", "place": "Area A"}, "pages": [
        [{"id": "p1", "name": "First Tower", "developer": "First Owner"}],
        [{"id": "p2", "name": "Second Tower", "developer": "Second Owner"}],
    ]}
    memory.set_dialogue_state({"action": "sales_list", "place": "Area B"})
    response = execute(memory, "Identify the builder from the second page", "attribute",
                       subject="shown_projects", attribute="developer", result_page=2)
    assert "Second Owner" in response["fast_answer"] and "First Owner" not in response["fast_answer"]


@pytest.mark.parametrize("studio", ["0", "studio"])
def test_bedroom_edit_preserves_default_sale_segment_and_price_ceiling(monkeypatch, studio):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "catalog_place_level": "master",
                              "strict_budget": True, "budget_aed": 1_200_000, "beds": 1,
                              "sales_window": {"months": 8}})
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **query: calls.append(query) or {"sales": []})
    execute(memory, "Change only the bedrooms", "sales_list", subject="area", task_relation="continue",
            constraints=[{"field": "sale_segment", "operation": "keep", "value": "all_sales"},
                         {"field": "bedrooms", "operation": "set", "value": studio}])
    assert calls[0]["bedrooms"] == 0 and calls[0]["exclusive_max_price"] and calls[0]["months"] == 8
    assert not calls[0].get("sales_scope")


def test_sales_list_uses_stated_studio_filter_over_a_plan_clear(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_count", "place": "Business Bay", "catalog_place_level": "master",
                              "strict_budget": True, "budget_aed": 2_000_000, "beds": 2,
                              "sales_window": {"months": 9}})
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **query: calls.append(query) or {"sales": []})
    execute(memory, "Switch to studios with the same filters. Show me four sales.", "sales_list",
            subject="area", task_relation="continue",
            constraints=[{"field": "bedrooms", "operation": "clear", "value": "any"}])
    assert calls[0]["bedrooms"] == 0
    assert calls[0]["limit"] == 4 and calls[0]["months"] == 9 and calls[0]["exclusive_max_price"]


def test_sales_month_and_page_size_are_independent(monkeypatch):
    from datetime import date
    from app.answers import turn_resolve

    monkeypatch.setattr(turn_resolve, "market_today", lambda: date(2026, 12, 4))
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Business Bay", "catalog_place_level": "master",
                              "budget_aed": 4_000_000, "ready_only": True})
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **query: calls.append(query) or {"sales": []})
    execute(memory, "Give me four October transactions", "sales_list", subject="area",
            task_relation="switch", record_limit=8, months=12, budget_aed=4_000_000)
    assert calls[0]["year"] == 2026 and calls[0]["month"] == 10
    assert calls[0]["limit"] == 4 and not calls[0].get("months") and not calls[0].get("max_price")


@pytest.mark.parametrize("metric", ["recorded_sale_price and sales_activity", "median_sale_price_and_sale_count"])
def test_project_browse_resumes_after_sales_and_compares_the_requested_page(monkeypatch, metric):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Business Bay", "ready_only": True,
                               "budget_aed": 2_000_000, "search_budget_operator": "lt", "limit": 2})
    cards = [{"id": str(index), "name": f"Tower {index}", "price": 1_000_000 + index * 100_000,
              "price_kind": "recent_sale", "sales_count": index + 4} for index in range(4)]
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget",
                        lambda filters, limit, sort, skip_names: (
                            [card for card in cards if card["name"] not in (skip_names or [])][:limit], 4, None,
                        ))
    run._execute_search_from_state("Find ready projects", memory)
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "limit": 8})
    next_page = execute(memory, "Get more of those projects", "page_next", subject="shown_projects")
    compared = execute(memory, "Compare the second Business Bay list by sale price and transaction activity", "project_comparison",
                       subject="shown_projects", requested_metric=metric,
                       constraints=[{"field": "project", "operation": "set", "value": "Tower 2"},
                                    {"field": "project", "operation": "add", "value": "Tower 3"}])
    expected_ids = {"2", "3"}
    assert {row["id"] for row in next_page["structured_summary"]["projects"]} == expected_ids
    assert {row["id"] for row in compared["structured_summary"]["projects"]} == expected_ids
    assert "Median recorded sale" in compared["fast_answer"] and "Trade-off" in compared["fast_answer"]


@pytest.mark.parametrize("planned_action", ["sales_list", "data_freshness"])
def test_named_project_sales_reference_keeps_the_exact_project_key(monkeypatch, planned_action):
    memory = ConversationMemory(None)
    memory.active_entities["project"] = "Example Tower"
    monkeypatch.setattr(propai_catalog, "exact_project_candidates",
                        lambda name: [{"name": name, "key": "exact-project-key"}])
    calls = []

    def latest_sales(**query):
        calls.append(query)
        return {"sales": [{"transaction_id": str(query["offset"]), "date": "2025-01-01",
                           "project": "Example Tower", "price": 900_000, "bedrooms": 1}]}

    monkeypatch.setattr(propai_catalog, "latest_sales", latest_sales)
    execute(memory, "Show its latest recorded sales", planned_action, subject="named_project",
            task_relation="switch", project="Example Tower", record_limit=2,
            requested_metric="latest_sale_record" if planned_action == "data_freshness" else "recorded_sale_price")
    execute(memory, "Show the following two", "page_next", record_limit=2)
    assert [row["project_key"] for row in calls] == ["exact-project-key", "exact-project-key"]
    assert [row["offset"] for row in calls] == [0, 1]


def test_month_edit_cannot_widen_an_unchanged_exclusive_cap(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Business Bay", "catalog_place_level": "master",
                              "budget_aed": 1_200_000, "strict_budget": True, "beds": 0})
    calls = []
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **query: calls.append(query) or {"sales": []})
    execute(memory, "Show two transactions from October instead.", "sales_list", subject="area",
            task_relation="continue", budget_aed=1_200_000,
            constraints=[{"field": "budget_aed", "operation": "lte", "value": "1200000"}])
    assert calls[0]["max_price"] == 1_200_000 and calls[0]["exclusive_max_price"]
    assert calls[0]["month"] == 10


@pytest.mark.parametrize("route,source,expected", [
    ("project_browse", "catalog", "search"),
    ("delegate", "catalog", "search"),
    ("area_sales", "sales", "sales_list"),
])
def test_sales_edit_respects_requested_result_type(route, source, expected):
    import json

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Harbour", "beds": 3})

    async def planner(_prompt):
        return json.dumps({"requested_action": "search", "route": route, "subject": "area",
                           "information_source": "market", "task_relation": "continue",
                           "evidence_sources": [source],
                           "constraints": [{"field": "bedrooms", "operation": "set", "value": "1"}]})

    question = "Find one-bedroom homes." if source == "catalog" else "Only one-bedroom sales."
    assert asyncio.run(resolve_contextual_turn(question, memory, planner))["requested_action"] == expected


def test_numbered_hindi_request_keeps_all_actual_numbers():
    from app.answers.chat_language import validated_english_question

    original = "12. मुझे 3 बेडरूम वाला घर 1700000 में चाहिए।"
    translated = "I need a 3 bedroom home for 1700000."
    assert validated_english_question(original, translated) == translated
    assert validated_english_question(original, translated.replace("1700000", "1800000")) is None
    assert validated_english_question(original, translated.replace("3 ", "")) is None
    assert validated_english_question("3 बेडरूम चाहिए", "I need a home.") is None


def test_family_community_choice_preserves_budget_and_display_order(monkeypatch):
    memory = ConversationMemory(None)
    memory.buyer_context = {"budget_aed": {"value": 2100000}}
    calls = []

    def rank(metric, beds, limit, purchase_scope):
        calls.append((metric, beds, limit, purchase_scope))
        return [{"place": name, "sales": 110, "price": 1800000} for name in ("West Park", "East Lane")]

    monkeypatch.setattr(propai_catalog, "area_ranking", rank)
    turn = execute(memory, "For our family instead, which two communities work with the same budget?",
                   "recommend", kind="community_shortlist", subject="area", purpose="family_home",
                   task_relation="switch", record_limit=2, beds=3, home_type="villa",
                   constraints=[{"field": "budget_aed", "operation": "keep", "value": None}])
    assert calls[0][:3] == ("ready_sales", 3, 2)
    assert calls[0][3]["budget_aed"] == 2100000 and calls[0][3]["home_type"] == "villa"
    assert memory.get_dialogue_state()["last_result"]["communities"] == ["West Park", "East Lane"]
    assert "school access" in turn["fast_answer"]
    assert not turn["structured_summary"].get("projects")
    missing = execute(memory, "Use the fourth area", "search", subject="area", task_relation="switch",
                      result_positions=[4])
    assert missing["action_status"] == "clarification"
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda place: (place, "master"))
    monkeypatch.setattr(run, "_execute_search_from_state", lambda q, m, **kw: m.get_dialogue_state())
    found = execute(memory, "Show apartments in the second community within my budget", "search",
                    subject="area", task_relation="switch", route="project_browse", result_positions=[2],
                    home_type="apartment")
    assert (found["place"], found["budget_aed"], found["beds"]) == ("East Lane", 2100000, 3)
    assert found["strict_budget"] and found["search_budget_operator"] == "lte"


@pytest.mark.parametrize("buyer_context", [
    {},
    {"budget_basis": {"value": "all-in"}, "budget_aed": {"value": 1250000}},
])
def test_community_shortlist_does_not_invent_or_spend_an_all_in_cap(monkeypatch, buyer_context):
    memory = ConversationMemory(None)
    memory.buyer_context = buyer_context
    monkeypatch.setattr(propai_catalog, "area_ranking", lambda *a, **kw: pytest.fail("unverified cap"))
    reply = execute(memory, "What about communities for my family on that budget?", "recommend",
                    subject="area", kind="community_shortlist", purpose="family_home", budget_aed=1600000,
                    task_relation="switch", constraints=[{"field": "budget_aed", "operation": "keep"}])
    assert reply["action_status"] == "clarification"


def test_failed_apartment_search_does_not_suggest_the_same_filter():
    suggestion = run._relax_offer({"property_types": ["apartment"], "ready_only": True}, 3, "North")
    assert "include apartments" not in suggestion and "include off-plan" in suggestion


@pytest.mark.parametrize("strict,op", [(True, "<"), (False, "<=")])
def test_investment_community_cap_applies_after_aggregation(monkeypatch, strict, op):
    calls = []
    monkeypatch.setattr(propai_catalog, "fetch", lambda sql, params: calls.append((sql, params)) or [])
    propai_catalog.area_ranking("best_yield", 0, limit=4, purchase_scope={
        "home_type": "apartment", "budget_aed": 880000, "exclusive": strict})
    sql, params = calls[0]
    assert params == ("apartment", 0, 0, 880000, 4)
    assert "development_status = 'Existing'" in sql and sql.count("bedrooms = %s") == 2
    assert sql.index(f"where price {op} %s") > sql.index("having count(*) >= 100")


@pytest.mark.parametrize("tie", [False, True])
def test_completed_comparison_keeps_cohort_through_recommendation_and_sales(monkeypatch, tie):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "ready_only": True, "beds": 0,
                               "search_property_type": "apartment", "budget_aed": 900000})
    memory.active_candidates = [{"name": name, "verified_sale_key": key, "entity_type": "project"}
                                for name, key in (("Delta Court", "first"), ("Delta Gardens", "second"))]
    calls = []

    def sales(**kwargs):
        calls.append(kwargs)
        return {"count": 5, "value": 800000, "last_sale": "2026-04-08", "sales": []}

    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "project_lease_comparison",
                        lambda keys, **kw: {key: {"count": 8, "median": 64000} for key in keys})
    monkeypatch.setattr(run, "_matched_yield_evidence",
                        lambda where, params, *a, **kw: {"yield": 8.0 if tie or params == ["second"] else 7.0})
    q = "Compare both projects from January through June 2026 using rent, sale price and yield."
    first = execute(memory, q, "project_comparison", subject="shown_projects", result_mode="reuse",
                    task_relation="switch", requested_metric="gross_yield", evidence_sources=["sales", "leases"])
    memory.update(user_question=q, answer=first["fast_answer"], retrieval_result=first["retrieval_result"])
    q = "Which of the two would you pick for rental investment?"
    pick = execute(memory, q, "recommend", subject="shown_projects", purpose="investment",
                   result_mode="reuse", task_relation="switch", evidence_sources=["sales"])
    receipt = pick["retrieval_result"]["_project_market_comparison"]
    assert receipt["sale_status"] == "Existing" and receipt["bedrooms"] == 0
    assert receipt["leases"] and receipt["sales"] and len(calls) == 4
    assert all(c["sales_scope"]["status"] == "Existing" and c["bedrooms"] == 0 for c in calls)
    if tie:
        assert "tied" in pick["fast_answer"] and "yield_leader" not in receipt
        return
    assert receipt["yield_leader"] == "Delta Gardens"
    memory.update(user_question=q, answer=pick["fast_answer"], retrieval_result=pick["retrieval_result"])
    execute(memory, "Show recent transactions for your pick", "sales_list", subject="named_project",
            project="Delta Gardens", task_relation="switch", record_limit=3)
    assert calls[-1]["project_key"] == "second" and calls[-1]["bedrooms"] == 0
    assert calls[-1]["sales_scope"]["status"] == "Existing"
    assert calls[-1]["sales_scope"]["date_to"] == "2026-07-01"
    assert not calls[-1].get("max_price")
