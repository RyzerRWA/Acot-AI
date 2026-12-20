"""Direct executor integration with mocked model/catalog/SQL boundaries."""
import asyncio
from app.memory.dialogue_state import normalize_dialogue_state, patch_dialogue_state


class Memory:
    def __init__(self, state=None, last_user_question=None):
        self.state=normalize_dialogue_state(state)
        self.last_user_question=last_user_question
    def get_dialogue_state(self): return self.state
    def set_dialogue_state(self, state):
        self.state=normalize_dialogue_state(state); return self.state
    def patch_dialogue_state(self, updates):
        self.state=patch_dialogue_state(self.state, updates); return self.state


def decision(action, **extra):
    return {'requested_action':action,'information_source':'market','route':'delegate','subject':'area',**extra}


def setup(monkeypatch, run):
    from app.retrieval import propai_catalog
    from app.answers import area_comparison
    async def no_comparison(*args, **kwargs): return None
    monkeypatch.setattr(run,'_contextual_analysis_turn',no_comparison)
    monkeypatch.setattr(run,'_outside_dubai_market_reply',lambda *args:None)
    monkeypatch.setattr(area_comparison,'areas_in',lambda q:[])
    monkeypatch.setattr(propai_catalog,'exact_catalog_area',lambda p:(p,'area'))
    monkeypatch.setattr(run,'record_evidence',lambda *args,**kw:None)
    return propai_catalog


def _portfolio_search(memory, question, cap, **changes):
    import json
    from app.answers.turn_resolve import resolve_contextual_turn

    edits = [{"field": "bedrooms", "value": "2", "operation": "set"}]
    if cap:
        edits.append({"field": "budget_aed", "value": str(cap), "operation": "lte"})
    plan = decision("search", route="project_browse", task_relation="new", scope="fresh",
                    budget_aed=cap, ready=True, beds=2, home_type="apartment", record_limit=3,
                    entities=[{"kind": "area", "role": "target", "name": n} for n in ("The Greens", "Al Safa")],
                    constraints=edits)
    async def generate(prompt):
        return json.dumps({**plan, **changes})
    return asyncio.run(resolve_contextual_turn(question, memory, generate))


def test_new_multi_area_search_binds_revised_total_before_retrieval(monkeypatch):
    import run
    setup(monkeypatch, run)
    memory = Memory(last_user_question="Suppose each flat is empty for a month?")
    memory.finance_scenario = {"kind": "portfolio_split",
        "strategy_inputs": {"total_budget": "3450000", "unit_count": "3", "alternative_count": "1"},
        "scenario_results": {"equal_split_cap_aed": "1150000"}}
    captured = []
    monkeypatch.setattr(run, "_execute_search_from_state", lambda q, m: captured.append(m.get_dialogue_state()) or {})
    q = "Find three ready 2-bedroom flats in The Greens and Al Safa within our updated budget."
    plan = _portfolio_search(memory, q, 1150000)
    assert plan["budget_aed"] == 3450000
    assert [e["value"] for e in plan["constraints"] if e["field"] == "budget_aed"] == ["3450000"]
    asyncio.run(run._execute_plan_action(q, {"conversation_memory": memory}, plan))
    assert len(captured) == 1
    state = captured[0]
    assert state["budget_aed"] == 3450000 and state["search_budget_operator"] == "lte"
    assert state["beds"] == 2 and state["ready_only"] and state["search_property_type"] == "apartment"
    assert [a[0] for a in state["catalog_areas"]] == ["The Greens", "Al Safa"]


def test_portfolio_budget_reference_distinguishes_per_home_and_independent_limits():
    from app.answers.plan_scope import referenced_purchase_cap
    memory = Memory(last_user_question="What about vacancy?")
    memory.finance_scenario = {"kind": "portfolio_split",
        "strategy_inputs": {"total_budget": "3800000", "unit_count": "2", "alternative_count": "1"},
        "scenario_results": {"equal_split_cap_aed": "1900000"}}
    for question, supplied, expected in [
        ("Show flats within my revised budget", 1900000, 3800000),
        ("Find homes below that budget", None, 3800000),
        ("Use the same per-unit budget for the flats", 3800000, 1900000),
        ("Stay within my budget per townhouse", 3800000, 1900000),
        ("Use my original budget for the search", 3200000, 3200000),
        ("Ignore my budget and list the newest homes", None, None),
        ("Stay within my revised budget of AED 2.4m", 2400000, 2400000),
        ("Find flats under AED 1.65 million", 1650000, 1650000),
        ("List flats for a separate search", 1900000, None),
        ("Find flats without a budget limit", None, None),
    ]:
        plan = _portfolio_search(memory, question, supplied)
        assert plan.get("budget_aed") == expected, question
        edits = [e for e in plan.get("constraints", []) if e["field"] == "budget_aed"]
        assert [e["value"] for e in edits] == ([str(expected)] if expected else [])
        if question.startswith("Find homes below"):
            assert edits[0]["operation"] == "lt"
            assert referenced_purchase_cap(question, memory) == (True, expected)
    assert _portfolio_search(memory, "Show flats within my budget", None, purpose="rental_home").get("budget_aed") is None
    assert _portfolio_search(memory, "Show flats within my all-in budget", None).get("budget_aed") is None
    clear = [{"field": "budget_aed", "operation": "clear", "value": ""}]
    assert _portfolio_search(memory, "Remove my budget", None, constraints=clear)["constraints"] == clear
    memory.finance_scenario = None
    assert _portfolio_search(memory, "Show flats within my budget", None).get("budget_aed") is None


def test_multi_area_purchase_keeps_exact_scopes_and_pages_by_project_identity(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    catalog = setup(monkeypatch, run)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, {"The Greens": "master", "Al Safa": "area"}[name]))
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    memory = ConversationMemory(None)
    memory.buyer_context = {"location": {"value": "The Greens or Al Safa"}}
    rows = [
        {"name": "Garden Court", "id": "green", "key": "GREEN", "location_key": "GREENS_GARDEN COURT",
         "price": 990_000, "price_kind": "recent_sale", "bedroom_min": 1, "bedroom_max": 1},
        {"name": "Garden Court", "id": "safa", "key": "SAFA", "location_key": "SAFA_GARDEN COURT",
         "price": 1_100_000, "price_kind": "recent_sale", "bedroom_min": 1, "bedroom_max": 1},
    ]
    calls = []

    def browse(filters, *, limit, sort, skip_names):
        calls.append((filters, limit, sort, skip_names))
        return [row for row in rows if row["location_key"] not in (skip_names or ())][:limit], len(rows), None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    search = decision("search", subject="unspecified", task_relation="new", beds=1, budget_aed=1_200_000,
                      ready=True, home_type="apartment", record_limit=1,
                      entities=[{"kind": "area", "name": name, "role": "target"} for name in ("The Greens", "Al Safa")],
                      constraints=[{"field": "budget_aed", "operation": "lte", "value": "1200000"}])
    components = {"conversation_memory": memory}
    first = asyncio.run(run._execute_plan_action("Show apartments under AED 1.2 million", components, search))
    more = asyncio.run(run._execute_plan_action("Show the next one", components,
                                               decision("page_next", subject="shown_projects")))
    assert [project["id"] for project in first["structured_summary"]["projects"]] == ["green"]
    assert [project["id"] for project in more["structured_summary"]["projects"]] == ["safa"]
    filters, limit, sort, skip = calls[0]
    assert filters["catalog_area_targets"] == (("The Greens", "master"), ("Al Safa", "area"))
    assert filters["bedrooms"] == 1 and filters["property_types"] == ["apartment"] and filters["ready_only"]
    assert filters["max_price"] == 1_200_000 and filters["exclusive_max_price"] and filters["strict_budget"]
    assert filters["verify_recommendation_scope"] and (limit, sort, skip) == (1, "cheapest", None)
    assert calls[1] == (filters, 1, sort, [rows[0]["location_key"]])
    assert run._execute_multi_area_budget_search("Search in The Greens only", memory, search,
                                                 "Search in The Greens only") is None


def test_purchase_edits_preserve_canonical_scope_and_restart_only_the_cursor(monkeypatch):
    import run
    from app.answers.buyer_context import update_active_purchase
    from app.memory.conversation_memory import ConversationMemory

    catalog = setup(monkeypatch, run)
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    memory = ConversationMemory(None)
    old = (("The Greens", "master"), ("Al Safa", "area"), ("Motor City", "master"))
    memory.set_dialogue_state({
        "action": "search", "place": "The Greens or Al Safa or Motor City", "catalog_areas": old,
        "budget_aed": 1_200_000, "search_budget_operator": "lt", "strict_budget": True,
        "ready_only": True, "beds": 1, "search_property_type": "apartment",
        "search_developers": ["Example Group"], "exclude_names": ["Old project"], "offset": 3,
    })
    old_page = [{"name": "Old project", "key": "OLD", "location_key": "OLD"}]
    memory.project_browse = {"scope": memory.get_dialogue_state(), "pages": [old_page]}
    calls = []

    def browse(filters, *, limit, sort, skip_names):
        calls.append((filters, skip_names))
        rows = [
            {"name": name, "key": name.upper(), "id": name, "location_key": name.upper(),
             "price": 800_000, "price_kind": "recent_sale"} for name in ("Court One", "Court Two")
        ]
        return [row for row in rows if row["location_key"] not in (skip_names or ())][:limit], 2, None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    update_active_purchase(memory, {}, {"budget_aed": {"value": 1_500_000}})
    assert memory.get_dialogue_state()["catalog_areas"] == old
    assert memory.project_browse["scope"]["budget_aed"] == 1_500_000
    assert memory.project_browse["pages"] == [old_page]
    assert memory.project_browse["cursor_start"] == 1

    def ask(question, **kwargs):
        action = kwargs.pop("action", "search")
        return asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory},
                                                    decision(action, **kwargs)))

    ask("Replace Al Safa with Mirdif.", task_relation="continue", record_limit=1, constraints=[
        {"field": "area", "operation": "remove", "value": "Al Safa"},
        {"field": "area", "operation": "add", "value": "Mirdif"},
    ])
    targets = (old[0], old[2], ("Mirdif", "area"))
    assert calls[-1] == ({
        "communities": ["The Greens", "Motor City", "Mirdif"], "catalog_area_targets": targets,
        "verify_recommendation_scope": True, "bedrooms": 1, "developers": ["Example Group"],
        "strict_developer": True, "property_types": ["apartment"], "verify_apartment_type": True,
        "max_price": 1_500_000, "strict_budget": True, "exclusive_max_price": True, "ready_only": True,
    }, None)
    ask("Next page", action="page_next", subject="shown_projects")
    assert calls[-1][1] == ["COURT ONE"]
    assert memory.project_browse["pages"][0] == old_page
    ask("Use two bedrooms and include off-plan too.", task_relation="continue", constraints=[
        {"field": "bedrooms", "operation": "set", "value": "2"},
        {"field": "ready", "operation": "clear", "value": None},
    ])
    assert calls[-1][0]["bedrooms"] == 2 and "ready_only" not in calls[-1][0]
    assert calls[-1][0]["max_price"] == 1_500_000 and calls[-1][0]["catalog_area_targets"] == targets
    assert calls[-1][1] is None
    ask("Show projects in Al Safa.", task_relation="new", place="Al Safa")
    assert calls[-1][0] == {"communities": ["Al Safa"], "catalog_place_level": "area"}


def test_ready_budget_review_gets_completion_for_displayed_key_only(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    from app.retrieval.evidence_capture import capture_evidence

    def fetch(sql, params):
        assert "status_group, development_status," in sql
        return [dict(key=k, location_key=k, name=k, offplan_status="On Sale",
                     status_group="Completed", development_status="FINISHED")
                for k in ("Alpha", "Beta")]

    def facts(projects, **kwargs):
        for project, price in zip(projects, (900000, 800000)):
            project.update(price=price, price_kind="recent_sale", last_sold_on="2026-10-01")

    monkeypatch.setattr(catalog, "fetch", fetch)
    monkeypatch.setattr(catalog, "_add_sale_facts", facts)
    for fn in ("_add_rent_yield", "_attach_photos", "_attach_brochures"):
        monkeypatch.setattr(catalog, fn, lambda *args, **kw: None)
    with capture_evidence() as receipts:
        projects, count = catalog.agent_projects({"max_price": 950000, "strict_budget": True,
                                                   "ready_only": True}, limit=1, sort="cheapest")
    assert count == 2 and [p["key"] for p in projects] == ["Beta"]
    assert projects[0]["status"] == "On Sale" and "status_group" not in projects[0]
    assert receipts == [{"source": "catalog_project_completion", "data": [
        {"key": "Beta", "name": "Beta", "status_group": "Completed",
         "development_status": "FINISHED", "offplan_status": "On Sale"}]}]


def test_search_currency_slot_accepts_whole_aed_only_and_rejects_disagreement():
    import pytest
    from app.answers.plan_scope import normalize_scope_slots

    def normalize(value):
        return normalize_scope_slots(decision("search", budget_aed=1575000, constraints=[
            {"field": "budget_aed", "value": value, "operation": "set"}]))

    for amount in ("1575000 AED", "AED 1,575,000", "aed1575000"):
        assert normalize(amount)["budget_aed"] == 1575000
    for amount in ("1575000 USD", "AED 1575000 AED", "AED 157,50,00", "AED 0", "AED 1500000",
                   "1575000.50 AED", "1.575 to 2m AED", "AED NaN"):
        with pytest.raises(ValueError):
            normalize(amount)


def test_single_area_strict_empty_result_retains_scope_without_a_recovery_search(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    catalog = setup(monkeypatch, run)
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    calls = []
    monkeypatch.setattr(catalog, "agent_projects", lambda filters, **kwargs: calls.append(filters) or ([], 0))
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Motor City", "beds": 0,
                               "budget_aed": 800000, "strict_budget": True, "search_budget_operator": "lt",
                               "ready_only": True, "search_property_type": "apartment"})
    plan = decision("search", task_relation="continue", place="Motor City", budget_aed=250000,
                    constraints=[{"field": "budget_aed", "operation": "set", "value": "250000 AED"}])
    result = asyncio.run(run._execute_plan_action("Change the cap to AED 250,000.", {"conversation_memory": memory}, plan))
    assert len(calls) == 1
    assert calls[0]["strict_budget"] and calls[0]["exclusive_max_price"] and calls[0]["bedrooms"] == 0
    assert calls[0]["max_price"] == 250000 and calls[0]["ready_only"]
    assert "No projects" in result["fast_answer"] and "under AED 250,000" in result["fast_answer"]
    assert "median recorded sale" in result["fast_answer"]
    assert not result["structured_summary"].get("projects")


def test_single_area_budget_edits_keep_the_boundary_and_filter_cards(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    catalog = setup(monkeypatch, run)
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    calls = []

    def browse(filters, *, limit, sort, skip_names):
        calls.append((filters, skip_names))
        # Include an exact match and an over-cap row to exercise the final screen.
        rows = [{"name": name, "id": name, "key": name, "location_key": name,
                 "price": price, "price_kind": "recent_sale"}
                for name, price in (("Lower", 945000), ("Exact", 950000), ("Higher", 951000))]
        return rows, len(rows), None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    for old_op, old_amount, edit, question, expected in (
        ("lte", 800000, "set", "Raise the limit to AED 950,000.", "lte"),
        ("lt", 1200000, "set", "Change the cap to AED 950,000.", "lt"),
        ("lt", 1200000, "lte", "Change the cap to AED 950,000.", "lt"),
        ("lt", 1200000, "lte", "Keep homes at or below AED 950,000.", "lte"),
        ("lt", 950000, "lte", "Include the exact price too.", "lte"),
        ("lt", 1200000, "lte", "Change the ceiling to AED 950,000, including the limit.", "lte"),
        ("lt", 800000, "set", "Include homes up to AED 950,000.", "lte"),
        ("lte", 1200000, "set", "Only show homes below AED 950,000.", "lt"),
        ("lt", 1200000, "lte", "Make the new limit AED 950,000 inclusive.", "lte"),
        ("lte", 800000, "lt", "Strictly less than AED 950,000 please.", "lt"),
        ("lt", 800000, "clear", "Drop the budget filter.", None),
    ):
        memory = ConversationMemory(None)
        memory.set_dialogue_state({
            "action": "search", "place": "Motor City", "beds": 1,
            "budget_aed": old_amount, "strict_budget": True, "search_budget_operator": old_op,
            "ready_only": True, "search_property_type": "apartment", "offset": 3,
            "exclude_names": ["Lower"],
        })
        cap = None if edit == "clear" else 950000
        plan = decision("search", route="project_browse", task_relation="continue", scope="continue",
                        place="Motor City", budget_aed=cap, record_limit=3,
                        constraints=[{"field": "budget_aed", "operation": edit, "value": str(cap) if cap else ""}])
        calls.clear()
        turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, plan))
        state = memory.get_dialogue_state()
        assert state["search_budget_operator"] == expected, question
        assert state["strict_budget"] is bool(expected)
        assert state["budget_aed"] == cap
        assert len(calls) == 1 and not calls[0][1]
        filters = calls[0][0]
        assert filters["ready_only"] and filters["bedrooms"] == 1 and filters["property_types"] == ["apartment"]
        assert filters.get("max_price") == cap and bool(filters.get("strict_budget")) is bool(expected)
        assert bool(filters.get("exclusive_max_price")) is (expected == "lt")
        ids = [p["id"] for p in turn["structured_summary"]["projects"]]
        assert ids == {"lt": ["Lower"], "lte": ["Lower", "Exact"], None: ["Lower", "Exact", "Higher"]}[expected]


def test_two_empty_budget_searches_only_skip_retry_for_a_fresh_changed_cap(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    catalog = setup(monkeypatch, run)
    monkeypatch.setattr(catalog, "developers_in_question", lambda question: [])
    monkeypatch.setattr(catalog, "agent_projects", lambda *args, **kwargs: ([], 0))
    for stale, next_cap, attempts in ((False, 290000, 1), (True, 290000, 2), (False, 310000, 2)):
        memory = ConversationMemory(None)
        memory.set_dialogue_state({"action": "search", "place": "Motor City", "beds": 1,
                                   "ready_only": True, "budget_aed": 310000, "strict_budget": True,
                                   "search_budget_operator": "lt", "search_property_type": "apartment"})
        old = run._execute_search_from_state("Show matching apartments", memory)
        memory.turns = [{"user_question": "Show matching apartments", "answer": old["fast_answer"]}]
        calls = []

        async def prepare(question, *args, **kwargs):
            calls.append(memory.get_dialogue_state()["place"])
            memory.patch_dialogue_state({"budget_aed": next_cap})
            return old if stale else run._execute_search_from_state(question, memory)

        monkeypatch.setattr(run, "_prepare_chat_turn_once", prepare)
        turn = asyncio.run(run._prepare_chat_turn("Change the amount and keep the other filters",
                                                 {"conversation_memory": memory}, "en"))
        assert len(calls) == attempts
        if attempts == 1:
            assert "Motor City" in turn["fast_answer"] and "under AED 290,000" in turn["fast_answer"]


def test_single_area_edit_requires_a_matching_catalog_page_before_skipping_retry(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory
    answer = "These two apartments match the selected area and bedroom filters at the recorded price."
    for saved_cap, is_page, expected_calls in [(1750000, True, 1), (1500000, True, 2), (1750000, False, 2)]:
        memory = ConversationMemory(None)
        memory.turns = [{"user_question": "Show matching projects", "answer": answer}]
        memory.set_dialogue_state({"action": "search", "place": "Motor City", "beds": 1,
                                   "ready_only": True, "budget_aed": 1500000})
        calls = []

        async def prepare(*args, **kwargs):
            calls.append(memory.get_dialogue_state().get("place"))
            memory.patch_dialogue_state({"budget_aed": 1750000})
            memory.project_browse = {"scope": {**memory.get_dialogue_state(), "budget_aed": saved_cap}}
            turn = run._fast_answer(args[0], answer)
            turn["retrieval_result"] = {"_catalog_page": is_page}
            turn["structured_summary"].update(search_page={"more": False}, catalog_place="Motor City",
                                              projects=[{"id": "test", "price": 1400000}])
            return turn

        monkeypatch.setattr(run, "_prepare_chat_turn_once", prepare)
        asyncio.run(run._prepare_chat_turn("Increase the cap to 1.75m but keep everything else",
                                           {"conversation_memory": memory}, "en"))
        assert len(calls) == expected_calls
        if expected_calls == 1:
            assert memory.get_dialogue_state()["beds"] == 1 and memory.get_dialogue_state()["ready_only"]


def test_scoped_edit_with_the_same_matches_keeps_its_verified_scope(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    original = (("Motor City", "master"), ("Mirdif", "master"))
    edited = (*original, ("Al Safa", "area"))
    answer = "These projects match your filters. Their two-bedroom recorded prices are within the current cap."
    memory.turns = [{"user_question": "Show the qualifying projects.", "answer": answer}]
    memory.set_dialogue_state({"action": "search", "catalog_areas": original})
    calls = []

    async def prepare(*args, **kwargs):
        calls.append(memory.get_dialogue_state()["catalog_areas"])
        memory.set_dialogue_state({"action": "search", "catalog_areas": edited})
        result = run._fast_answer(args[0], answer)
        result["structured_summary"]["search_page"] = {"more": False}
        return result

    monkeypatch.setattr(run, "_prepare_chat_turn_once", prepare)
    asyncio.run(run._prepare_chat_turn("Add Al Safa to the same search.", {"conversation_memory": memory}, "en"))
    assert calls == [original]
    assert memory.get_dialogue_state()["catalog_areas"] == edited


def test_dependent_comparison_uses_exact_search_rows_and_keeps_its_cursor(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "Stale result", "id": "old", "entity_type": "project"}]
    rows = [
        {"name": "Cove Court", "id": "cove", "price": 1_300_000, "price_kind": "recent_sale", "sales_count": 4},
        {"name": "Garden View", "id": "garden", "price": 1_200_000, "price_kind": "recent_sale", "sales_count": 5},
        {"name": "Lake Court", "id": "lake", "price": 990_000, "price_kind": "recent_sale", "sales_count": 7},
    ]
    q1 = "Find completed two-bedroom flats in Arjan below AED 1.5 million"
    scope = {"action": "search", "place": "Arjan", "beds": 2, "search_property_type": "apartment",
             "ready_only": True, "budget_aed": 1_500_000, "search_budget_operator": "lt",
             "exclude_names": [row["name"] for row in rows]}
    calls = []

    async def browse(question, components, item, **kwargs):
        calls.append((question, item["requested_action"]))
        assert item["requested_action"] == "search"
        memory.set_dialogue_state(scope)
        memory.project_browse = {"scope": memory.get_dialogue_state(), "pages": [rows]}
        return run._fast_answer(question, "Here are three matching projects.", projects=rows, question_type="search")

    monkeypatch.setattr(run, "_execute_plan_action", browse)
    from app.retrieval import propai_catalog

    floor_calls = []
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [
        {"name": name, "catalog_key": row["id"], "key": row["id"]} for row in rows if row["name"] == name
    ])

    def floor_area(**kwargs):
        floor_calls.append(kwargs)
        return {"value": 1200 if kwargs["project_key"] == "lake" else 1050, "count": 4}

    monkeypatch.setattr(propai_catalog, "latest_sales", floor_area)
    search = dict(decision("search"), quote=q1)
    for attribute, expected in (("price", "AED 990,000"), ("size", "**Lake Court** had the largest median recorded floor area")):
        q2 = "Compare the second and third results on " + ("recorded price" if attribute == "price" else "floor area")
        comparison = dict(decision("project_comparison"), quote=q2, subject="shown_projects", depends_on=1,
                          attribute=attribute, result_positions=[2, 3], beds=2, home_type="apartment")
        full = f"{q1}. {q2}."
        result = asyncio.run(run._execute_compound_plan(full, {"conversation_memory": memory},
                                                       [search, comparison], original_question=full))
        assert [row["id"] for row in result["structured_summary"]["projects"]] == ["cove", "garden", "lake"]
        assert expected in result["fast_answer"]
        assert "Stale result" not in result["fast_answer"]
        assert result["question_type"] == "search"
        assert memory.project_browse["pages"] == [rows]
        assert memory.get_dialogue_state()["exclude_names"] == scope["exclude_names"]
        if attribute == "price":
            assert "Garden View" in result["fast_answer"] and "Cove Court" not in result["fast_answer"]
        else:
            assert result["requested_action_coverage"][-1]["status"] == "verified"
    assert {call["project_key"] for call in floor_calls} == {"garden", "lake"}
    assert all(call["bedrooms"] == 2 and call["max_price"] == 1_500_000 and call["exclusive_max_price"]
               and call["sales_scope"] == {"status": "Existing"} for call in floor_calls)
    assert calls == [(q1, "search"), (q1, "search")]


def test_dependency_does_not_reuse_assets_after_empty_or_out_of_budget_search(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "Old project", "id": "old", "entity_type": "project"}]
    q1, q2 = "Find completed flats below my cap", "Compare the matches by price"
    full = f"{q1}. {q2}."
    actions = [dict(decision("search"), quote=q1),
               dict(decision("project_comparison"), quote=q2, subject="shown_projects", depends_on=1, attribute="price")]
    for rows in ([], [{"name": "Over budget", "id": "outside"}]):
        async def browse(question, *_args, **_kwargs):
            result = run._fast_answer(question, "No projects met the cap.", projects=rows, question_type="search")
            result["structured_summary"]["budget_miss"] = bool(rows)
            return result

        monkeypatch.setattr(run, "_execute_plan_action", browse)
        result = asyncio.run(run._execute_compound_plan(full, {"conversation_memory": memory}, actions, original_question=full))
        assert "No projects met the cap" in result["fast_answer"]
        assert "no verified matches" in result["fast_answer"]
        assert "Old project" not in result["fast_answer"]


def test_dependent_comparison_keeps_search_results_when_period_is_unsupported(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    rows = [{"name": name, "id": name} for name in ("Cove House", "Park House")]
    q1, q2 = "Find two projects in Al Furjan", "Compare their recorded prices from March 2025"
    full = f"{q1}. {q2}."
    actions = [dict(decision("search"), quote=q1),
               dict(decision("project_comparison"), quote=q2, subject="shown_projects", depends_on=1,
                    attribute="price", year=2025, month=3)]
    calls = []

    async def browse(question, *_args, **_kwargs):
        calls.append(question)
        return run._fast_answer(question, "Two search matches.", projects=rows, question_type="search")

    monkeypatch.setattr(run, "_execute_plan_action", browse)
    result = asyncio.run(run._execute_compound_plan(full, {"conversation_memory": memory}, actions, original_question=full))
    assert calls == [q1]
    assert result["structured_summary"]["projects"] == rows
    assert "doesn’t include comparison evidence for the requested dates" in result["fast_answer"]
    assert result["requested_action_coverage"][-1]["status"] == "unverified"


def test_exact_dates_reach_count_and_median_with_location_and_bed_edits(monkeypatch):
    import run
    catalog=setup(monkeypatch,run)
    calls=[]
    def latest(**kw):
        calls.append(kw); return {'count':7,'value':1250000}
    monkeypatch.setattr(catalog,'latest_sales',latest)
    monkeypatch.setattr(run,'_transaction_reply',lambda q,a,**kw:{'fast_answer':a})
    memory=Memory({'action':'search','place':'Area A','catalog_place_level':'area'})
    comp={'conversation_memory':memory}
    p=decision('sales_count',task_relation='switch',year=2025,home_type='apartment',constraints=[
        {'field':'from_date','operation':'set','value':'2025-07-01'},
        {'field':'to_date','operation':'set','value':'2025-09-30'}])
    first=asyncio.run(run._execute_plan_action('How many flats changed hands there between July and September 2025?',comp,p))
    assert '2025-09-30' in first['fast_answer']
    assert calls[-1]['sales_scope']=={'date_from':'2025-07-01','date_to':'2025-10-01'}
    assert calls[-1]['year'] is None and calls[-1]['property_type']=='apartment'
    second=asyncio.run(run._execute_plan_action('Same period for Area B',comp,decision('sales_count',place='Area B',task_relation='continue')))
    assert '2025-09-30' in second['fast_answer'] and calls[-1]['place']=='Area B'
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and calls[-1]['property_type']=='apartment'
    third=asyncio.run(run._execute_plan_action('Two bedrooms only. Typical selling price?',comp,decision('sales_stat',task_relation='continue',requested_metric='median_sale_price',constraints=[{'field':'bedrooms','operation':'set','value':'2'}])))
    assert calls[-1]['bedrooms']==2 and calls[-1]['statistic']=='median'
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and '2025-09-30' in third['fast_answer']
    fourth=asyncio.run(run._execute_plan_action('Same dates for all Dubai, all apartment sizes',comp,decision('sales_stat',task_relation='continue',place='Dubai',requested_metric='median_sale_price',constraints=[{'field':'bedrooms','operation':'clear','value':''}])))
    assert calls[-1]['place']=='Dubai' and calls[-1]['bedrooms'] is None
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and '2025-09-30' in fourth['fast_answer']


def test_referenced_cap_and_location_change_keep_strict_search_state(monkeypatch):
    import run
    setup(monkeypatch,run)
    captured=[]
    def execute(q,m):
        captured.append(m.get_dialogue_state().copy()); return {'fast_answer':'screen'}
    monkeypatch.setattr(run,'_execute_search_from_state',execute)
    memory=Memory(last_user_question='If the purchase price were 1.4m instead, what would I keep?')
    comp={'conversation_memory':memory}
    asyncio.run(run._execute_plan_action('Now find ready two-bedroom apartments in Area A below that price',comp,decision('search',task_relation='switch',place='Area A',beds=2,ready=True,home_type='apartment')))
    asyncio.run(run._execute_plan_action('Same requirements in Area B',comp,decision('search',task_relation='continue',place='Area B')))
    assert len(captured)==2
    for state in captured:
        assert state['budget_aed']==1400000 and state['strict_budget']
        assert state['search_budget_operator']=='lt' and state['search_property_type']=='apartment'
        assert state['beds']==2 and state['ready_only']
    assert captured[-1]['place']=='Area B'
