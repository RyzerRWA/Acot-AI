import asyncio
from copy import deepcopy

import pytest

import run
from app.answers import intent_turns, recommend
from app.answers.semantic_contract import plan_contract_issues
from app.answers.turn_resolve import _SEMANTIC_ACTIONS, _CONTEXT_ROUTES, requested_actions
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


def execute(memory, question, **fields):
    return asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, fields))


def test_next_page_exclusions_are_cursor_proof(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state(dict(action="search", place="Dubai", beds=0, budget_aed=900000,
                                   strict_budget=True, search_property_type="apartment", limit=2))
    rows = [dict(id=str(i), name="Example " + str(i), price=800000, price_kind="recent_sale") for i in range(6)]
    calls = []

    def lookup(payload, limit, sort, skip_names):
        calls.append((payload, limit, skip_names))
        return [p for p in rows if p["name"] not in (skip_names or [])][:limit], 6, None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", lookup)
    run._execute_search_from_state("Show studio projects", memory)
    plan = dict(requested_action="page_next", task_relation="continue", subject="shown_projects",
                constraints=[dict(field="project", operation="exclude", value=r["name"]) for r in rows[:2]])
    turn = execute(memory, "Give another two, skip those shown", **plan)
    assert [p["id"] for p in turn["structured_summary"]["projects"]] == ["2", "3"]
    assert calls[-1][0] == calls[0][0]
    plan["constraints"].append(dict(field="project", operation="exclude", value="Unseen tower"))
    execute(memory, "Except the other tower", **plan)
    assert len(calls) == 2


def independent_search():
    return dict(requested_action="search", task_relation="new", route="project_browse", actions=[
        dict(requested_action="search", route="project_browse", quote="Villa ... cap", beds=5,
             home_type="villa", budget_aed=4200000),
        dict(requested_action="search", route="project_browse", quote="Flat ... cap", beds=1,
             home_type="apartment", budget_aed=950000)])


def test_separate_caps_are_grounded_by_property_not_order():
    question = ("Find a five-bedroom villa and a one-bedroom flat. "
                "My flat budget is AED 950,000 and my villa budget is AED 4.2 million.")
    plan = independent_search()
    recovered = run._ground_purchase_actions(question, plan)
    assert recovered and not plan_contract_issues(question, recovered, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
    actions = requested_actions(question, recovered)
    assert [a["budget_aed"] for a in actions] == [4200000, 950000]
    assert [a["quote"] in question and a["_budget_span"] in question for a in actions] == [True, True]
    assert run._ground_purchase_actions(question.replace("villa budget", "other budget"), plan) is None
    plan["actions"][0]["budget_aed"], plan["actions"][1]["budget_aed"] = 950000, 4200000
    assert run._ground_purchase_actions(question, plan) is None


def test_reject_unrelated_or_dependent_quote_repair():
    plan = independent_search()
    plan["actions"][1]["depends_on"] = 1
    assert run._ground_purchase_actions("five-bedroom villa AED 4.2m and one-bedroom flat AED 950k", plan) is None


def test_independent_actions_reach_both_catalog_queries(monkeypatch):
    question = ("A five-bedroom villa for my family and a one-bedroom apartment for investment. "
                "Apartment budget AED 950k and villa budget AED 4.2 million.")
    plan = independent_search()
    for item, purpose in zip(plan["actions"], ["family", "investment"]):
        item.update(subject="unspecified", information_source="market",
                    constraints=[dict(field="purpose", operation="set", value=purpose)])
    grounded = run._ground_purchase_actions(question, plan)
    assert grounded
    memory = ConversationMemory()
    memory.set_dialogue_state(dict(action="search", place="Other area", beds=2, budget_aed=1700000))
    calls = []
    def lookup(filters, **kwargs):
        calls.append(deepcopy(filters))
        return [], 0, None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", lookup)
    monkeypatch.setattr(catalog, "developers_in_question", lambda *_: [])
    turn = asyncio.run(run._execute_compound_plan(question, {"conversation_memory": memory},
                       requested_actions(question, grounded), original_question=question))
    assert not turn["compound_execution_failures"]
    assert [(f.get("communities"), f.get("property_types"), f.get("bedrooms"), f.get("max_price"))
            for f in calls] == [(None, ["villa"], 5, 4200000), (None, ["apartment"], 1, 950000)]
    assert all(f["strict_budget"] for f in calls)


def test_fresh_location_requires_current_evidence(monkeypatch):
    from app.answers import area_comparison, query_rewrite
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [])
    monkeypatch.setattr(query_rewrite, "named_location", lambda q: None)
    old = dict(action="search", place="Downtown Dubai")
    plan = dict(requested_action="search", task_relation="new", place=old["place"],
                constraints=[dict(field="area", operation="keep", value=old["place"])])
    fresh = run._fresh_purchase_location(plan, old, "Find ready apartments")
    assert fresh["place"] == "Dubai" and not fresh["constraints"]
    assert run._fresh_purchase_location(plan, old, "Find apartments in Downtown Dubai") is plan
    plan["task_relation"] = "continue"
    assert run._fresh_purchase_location(plan, old, "Change to villas") is plan


def test_empty_villa_scope_only_relaxes_location(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state(dict(action="search", place="West", search_property_type="villa", beds=3,
                                   strict_budget=True, budget_aed=2500000, search_budget_operator="lt", ready_only=True))
    monkeypatch.setattr(catalog, "browse_projects_near_budget", lambda *a, **kw: ([], 0, None))
    monkeypatch.setattr(catalog, "known_dubai_label", lambda name: name)
    calls = []
    def lookup(filters, **kwargs):
        calls.append(deepcopy(filters))
        return [dict(community=area, name="Example " + str(i), price=price, price_kind="recent_sale",
                     sale_evidence_scoped=True, location_key=str(i), last_sold_on="2026-09-01")
                for i, (area, price) in enumerate([("West", 2000000), ("A", 2000000), ("A", 2100000),
                                                   ("B", 2200000), ("C", 2500000), ("D", 2300000)])], 6
    monkeypatch.setattr(catalog, "agent_projects", lookup)
    turn = run._execute_search_from_state("Villas in West", memory)
    assert "communities" not in calls[0] and calls[0]["property_types"] == ["villa"]
    assert calls[0]["bedrooms"] == 3 and calls[0]["ready_only"] and calls[0]["exclusive_max_price"]
    assert all("**" + area + "**" in turn["fast_answer"] for area in ("A", "B", "D"))
    assert "**C**" not in turn["fast_answer"] and not turn["structured_summary"]["projects"]
    assert memory.get_dialogue_state()["place"] == "West"
    run._execute_search_from_state("Next", memory, more=True)
    assert len(calls) == 1


def test_numbered_family_cards_and_count(monkeypatch):
    areas = ["Arabian Ranches III", "Example Park II", "Coast 3", "Valley"]
    rows = [dict(area=recommend._family_area_label(name.upper()), official_area=name.upper(),
                 median_family_sale=1000000 + i, existing_villas=20, existing_sales=30,
                 existing_family_sales=15) for i, name in enumerate(areas)]
    monkeypatch.setattr(intent_turns, "fetch_family_areas", lambda pool, focus: rows)
    monkeypatch.setattr(intent_turns, "_search", lambda *args, **kwargs: ([], []))
    turn = intent_turns._family_areas_turn("Affordable places for families", {"limit": 3})
    assert [r["name"] for r in turn["structured_summary"]["community"]] == areas[:3]


def test_family_page_names_are_not_rejected_locations_in_review():
    from app.answers.response_validation import evaluation_payload
    prior = {"state": {"kind": "family_areas", "exclude_names": ["Meadow 1"], "place": "Dubai"}}
    prepared = {"response_judge_evidence": {"retrieval_receipts": [
        {"source": "recommendation_family_area_cohorts", "data": {"areas": [{"area": "Meadow"}]}}]}}
    payload = evaluation_payload("Rank by price", prior, prepared, "Meadow", "en")
    state = payload["conversation"]["state"]
    assert "exclude_names" not in state and state["previous_page_project_names"] == ["Meadow 1"]
    assert prior["state"]["exclude_names"] == ["Meadow 1"]


def test_single_action_with_two_typed_groups_does_not_collapse():
    question = "A two-bedroom villa and a studio apartment. My studio budget is AED 660k and my villa budget is AED 2.6m."
    edits = [dict(field=field, value=value, operation="set") for field, value in (
        ("property_type", "villa"), ("bedrooms", "2"), ("budget_aed", "2600000"),
        ("property_type", "apartment"), ("bedrooms", "0"), ("budget_aed", "660000"))]
    plan = dict(requested_action="search", route="project_browse", task_relation="new", constraints=edits)
    grounded = run._ground_purchase_actions(question, plan)
    assert [(a["home_type"], a["beds"], a["budget_aed"]) for a in grounded["actions"]] == [
        ("villa", 2, 2600000), ("apartment", 0, 660000)]
    assert run._ground_purchase_actions(question, dict(plan, constraints=edits[:-1])) is None


def test_failed_search_carries_only_verified_input_to_location_edit():
    question = "Show me villas under AED 2.4 million"
    prepared = {"response_judge_router": {"requested_action": "search", "task_relation": "new"},
                "response_judge_evidence": {"retrieval_receipts": [{"source": "project_search_scope",
                    "data": {"filters": {"property_types": ["villa"], "max_price": 2400000}}}]}}
    pending = run._pending_purchase_filters(question, prepared)
    assert pending and pending["operator"] == "lt"
    plan = dict(requested_action="search", task_relation="continue", beds=2, home_type="apartment",
                constraints=[dict(field="area", operation="set", value="West"),
                             dict(field="budget_aed", operation="keep", value="550000")])
    updated = run._resume_purchase_area_edit(plan, pending)
    assert updated["home_type"] == "villa" and updated["budget_aed"] == 2400000 and updated["beds"] is None
    assert run._pending_purchase_filters("Show me villas under AED 2 million", prepared) is None
    assert run._resume_purchase_area_edit(dict(plan, task_relation="new"), pending)["home_type"] == "apartment"
    plan["constraints"].append(dict(field="bedrooms", operation="set", value="3"))
    assert run._resume_purchase_area_edit(plan, pending) is plan
