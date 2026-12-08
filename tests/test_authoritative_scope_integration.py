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
