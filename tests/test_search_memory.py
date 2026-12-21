"""Follow-ups to independent purchases must keep their own verified pages."""
import asyncio
from copy import deepcopy
import json

import pytest

import run
from app.answers.turn_resolve import resolve_contextual_turn
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


@pytest.fixture
def searches(monkeypatch):
    memory = ConversationMemory()
    calls = []

    def lookup(filters, limit, sort, skip_names):
        calls.append((deepcopy(filters), set(skip_names or ())))
        prefix = str(filters["bedrooms"])
        rows = [dict(key=f"k{prefix}-{i}", name=f"House {prefix}-{i}", price=400000 + i,
                     price_kind="recent_sale", sale_evidence_scoped=True,
                     bedroom_min=filters["bedrooms"], bedroom_max=filters["bedrooms"])
                for i in range(12)]
        return [r for r in rows if r["name"] not in (skip_names or [])][:limit], len(rows), None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", lookup)
    monkeypatch.setattr(catalog, "developers_in_question", lambda *_: [])
    actions = [
        dict(requested_action="search", route="project_browse", task_relation="new", scope="fresh",
             information_source="market", subject="unspecified", record_limit=2, place="Dubai",
             quote=q, beds=b, home_type=kind, budget_aed=cap, ready=True,
             constraints=[dict(field="budget_aed", operation="lte", value=str(cap))])
        for q, b, kind, cap in [
            ("Two completed five-bedroom villas up to AED 4.2 million", 5, "villa", 4200000),
            ("Two completed studios up to AED 950,000", 0, "apartment", 950000),
        ]
    ]
    question = " and ".join(a["quote"] for a in actions)
    turn = asyncio.run(run._execute_compound_plan(
        question, {"conversation_memory": memory}, actions, original_question=question))
    assert not turn["compound_execution_failures"]
    assert len(memory.project_browse["searches"]) == 2
    assert len(turn["structured_summary"]["projects"]) == 4
    return memory, calls


def advance(memory, ref):
    plan = run._resume_catalog_search(memory, dict(
        requested_action="page_next", subject="shown_projects", task_relation="continue",
        search_ref=ref, result_mode="advance", record_limit=2))
    turn = asyncio.run(run._execute_plan_action("Next pair", {"conversation_memory": memory}, plan))
    return [p["key"] for p in turn["structured_summary"]["projects"]]


def test_alternating_pages_and_relative_positions(searches):
    memory, calls = searches
    assert advance(memory, 1) == ["k5-2", "k5-3"]
    assert advance(memory, 2) == ["k0-2", "k0-3"]
    assert advance(memory, 1) == ["k5-4", "k5-5"]
    assert calls[0][0] == calls[2][0] == calls[4][0]
    assert calls[1][0] == calls[3][0]
    assert calls[4][1] == {f"House 5-{i}" for i in range(4)}
    for page, expected in [(None, "k0-3"), (1, "k0-1")]:
        plan = run._resume_catalog_search(memory, dict(
            requested_action="project_detail", subject="shown_projects", task_relation="switch",
            result_mode="reuse", result_page=page, result_positions=[2], search_ref=2))
        rows = run._referenced_project_rows(memory, plan, "The second studio")
        assert [r["key"] for r in rows] == [expected]
    json.dumps(memory.project_browse)


def test_budget_change_resets_one_cursor(searches):
    memory, calls = searches
    advance(memory, 1)
    advance(memory, 2)
    plan = run._resume_catalog_search(memory, dict(
        requested_action="search", route="project_browse", subject="area", task_relation="continue",
        scope="continue", result_mode="start", search_ref=1, budget_aed=4550000, record_limit=2,
        constraints=[dict(field="budget_aed", operation="set", value="4550000")]))
    asyncio.run(run._execute_plan_action("Raise the cap to AED 4,550,000", {"conversation_memory": memory}, plan))
    assert calls[-1][0] == {**calls[0][0], "max_price": 4550000}
    assert not calls[-1][1]
    assert advance(memory, 2) == ["k0-4", "k0-5"]
    assert advance(memory, 1) == ["k5-2", "k5-3"]
    assert calls[-1][0]["max_price"] == 4550000


def test_ambiguous_or_conflicting_refs_leave_state_intact(searches):
    memory, _ = searches
    old = deepcopy(memory.project_browse)
    plan = dict(requested_action="page_next", task_relation="continue", subject="shown_projects")
    for ref in (None, 0, -1, 3, True):
        assert run._resume_catalog_search(memory, dict(plan, search_ref=ref)) is None
    assert run._resume_catalog_search(memory, dict(plan, search_ref=1, beds=0)) is None
    fresh = dict(requested_action="search", task_relation="new", scope="fresh")
    assert run._resume_catalog_search(memory, dict(fresh, search_ref=1)) == fresh
    assert memory.project_browse == old
    assert run._resume_catalog_search(memory, dict(plan, beds=0))["search_ref"] == 2


def test_judge_retry_cannot_move_original_cursor(searches):
    memory, _ = searches
    staged = run._stage_judged_turn({"conversation_memory": memory}, memory)
    assert advance(staged["conversation_memory"], 1) == ["k5-2", "k5-3"]
    assert memory.get_dialogue_state()["beds"] == 0
    assert advance(memory, 1) == ["k5-2", "k5-3"]


def test_planner_receives_separate_filters_and_order(searches):
    memory, _ = searches
    prompts = []

    async def resolve(prompt):
        prompts.append(json.loads(prompt.split("Conversation input:")[-1]))
        return json.dumps(dict(route="project_browse", requested_action="page_next",
                               subject="shown_projects", task_relation="continue", search_ref=2))

    plan = asyncio.run(resolve_contextual_turn("Studio wale aur dikhao", memory, resolve))
    assert plan["search_ref"] == 2
    villa, studio = prompts[0]["independent_searches"]
    assert villa["filters"]["budget_aed"] == 4200000
    assert studio["filters"]["beds"] == 0
    assert studio["latest_projects"] == ["House 0-0", "House 0-1"]


def test_previous_page_price_uses_the_saved_bedroom_cohort(searches):
    memory, calls = searches
    advance(memory, 2)
    advance(memory, 1)
    request = dict(requested_action="project_detail", task_relation="switch", subject="shown_projects",
                   result_mode="reuse", search_ref=2, result_positions=[2], attribute="price",
                   requested_metric="recorded_sale_price", evidence_sources=["catalog", "sales"])
    plan = run._resume_catalog_search(memory, request)
    turn = asyncio.run(run._execute_plan_action("What did the second one cost?",
                                               {"conversation_memory": memory}, plan))
    projects = turn["structured_summary"]["projects"]
    assert [(p["key"], p["price"]) for p in projects] == [("k0-3", 400003)]
    assert "400,003" in turn["fast_answer"]
    assert len(calls) == 4
    assert run._resume_catalog_search(memory, dict(request, result_page=99)) is None
    for edit in ({"months": 6}, {"requested_metrics": ["sale_count"]}, {"attribute": "developer"}):
        assert run._resume_catalog_search(memory, {**request, **edit})["requested_action"] == "project_detail"


def test_recall_does_not_assign_one_budget_to_both_groups():
    from app.answers.conversation_recall import render_recall

    memory = ConversationMemory()
    memory.turns = [dict(user_question="Find villas up to AED 4,200,000 and studios up to AED 950,000",
                         information_source="market", intent_attempt={"displayed_searches": [
                             dict(home_type="villa", beds=5, budget_aed=4200000, projects=[dict(name="Valley")]),
                             dict(home_type="apartment", beds=0, budget_aed=950000, projects=[dict(name="Sands")])
                         ]})]
    request = dict(subject="shown_projects", recall_fields=["budget", "history"], beds=0,
                   recall_evidence=[dict(field="budget", turn=1, quote="studios up to AED 950,000")])
    answer = render_recall(memory, request)
    assert "950,000" in answer and "Sands" in answer
    assert "4,200,000" not in answer and "Valley" not in answer
    ambiguous = render_recall(memory, dict(subject="shown_projects", recall_fields=["history"]))
    assert "Valley" not in ambiguous and "Sands" not in ambiguous


@pytest.mark.parametrize("action,attr,metric", [
    ("attribute", "name and sale price", None),
    ("attribute", "name and sale price", "name_and_sale_price"),
    ("attribute", "name and recorded sale price", "recorded_sale_price"),
    ("project_detail", "project name, median sale price", "median_sale_price"),
    ("project_comparison", "recorded sale price", "median_sale_price"),
])
def test_duplicate_attribute_and_ordinal_stay_with_the_page(searches, action, attr, metric):
    memory, _ = searches
    advance(memory, 2)
    advance(memory, 1)
    comparison = action == "project_comparison"
    plan = run._resume_catalog_search(memory, dict(
        requested_action=action, task_relation="switch", subject="shown_projects",
        result_mode="reuse", result_page=2, result_positions=[1, 2] if comparison else [2],
        search_ref=2, requested_metric=metric, attribute=attr, evidence_sources=["catalog"],
        entities=[dict(kind="project", name="House 0-2", role="reference")]))
    assert plan["attribute"] == (None if comparison else "price")
    assert plan["requested_action"] == ("project_comparison" if comparison else "attribute")
    rows = run._referenced_project_rows(memory, plan, "उस सूची में दूसरा कौन था?")
    assert [p["key"] for p in rows] == (["k0-2", "k0-3"] if comparison else ["k0-3"])
    other = run._saved_card_fields(dict(plan, attribute="developer and price"), rows)
    assert other["attribute"] == "developer and price"


def test_typed_reference_disambiguates_and_edit_restarts_selected_search(searches):
    memory, _ = searches
    plan = dict(requested_action="page_next", task_relation="continue", result_mode="advance",
                subject="shown_projects", home_type="villa", search_ref=0)
    assert run._resume_catalog_search(memory, plan)["search_ref"] == 1
    budget = dict(plan, search_ref=1, result_mode="start", budget_aed=4600000,
                  constraints=[dict(field="budget_aed", operation="set", value="4600000")])
    assert run._resume_catalog_search(memory, budget)["requested_action"] == "search"


def test_catalog_page_size_without_a_project_noun(searches):
    memory, _ = searches
    plan = dict(requested_action="page_next", task_relation="continue",
                subject="shown_projects", search_ref=2)
    for question, expected in [("Bring four more within my current limits.", 4),
                               ("Three more bedrooms", None)]:
        assert run._resume_catalog_search(memory, plan, question)["record_limit"] == expected
    assert run._resume_catalog_search(memory, dict(plan, record_limit=2), "Four more within budget")["record_limit"] == 2


def test_grounded_area_replacement_is_not_pagination(monkeypatch):
    memory = ConversationMemory()
    state = memory.set_dialogue_state(dict(action="search", place="West", beds=2, ready_only=True,
                                          search_property_type="apartment", budget_aed=2000000))
    memory.project_browse = {"scope": state, "pages": [[{"name": "Older", "key": "old"}]]}
    monkeypatch.setattr(catalog, "known_dubai_label", lambda value: value)
    plan = dict(requested_action="page_next", task_relation="continue", result_mode="advance",
                subject="shown_projects", place="East", replace_areas=True,
                constraints=[dict(field="area", operation="set", value="East")])
    assert run._resume_catalog_search(memory, plan, "Next page") == plan
    edit = run._resume_catalog_search(memory, plan, "Move to East")
    assert (edit["requested_action"], edit["subject"], edit["result_mode"]) == ("search", "area", "start")
    memory.set_dialogue_state({"action": "sales_list", "place": "West"})
    assert run._resume_catalog_search(memory, plan, "Move to East") == plan
