"""A later operation must use the exact selection and the current filters."""
import asyncio

import pytest

import run
from app.answers.plan_scope import normalize_scope_slots
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog
from app.retrieval.evidence_capture import capture_evidence


def test_unrestricted_bedrooms_are_an_explicit_clear():
    edit = {"field": "bedrooms", "operation": "set", "value": "Any"}
    decision = {"requested_action": "sales_list", "constraints": [edit]}
    parsed = normalize_scope_slots(decision)
    assert parsed["beds"] is None and parsed["constraints"][0]["operation"] == "clear"
    assert edit["operation"] == "set"
    for invalid in ("unknown", "22", "-1"):
        with pytest.raises(ValueError):
            normalize_scope_slots({**decision, "constraints": [{**edit, "value": invalid}]})
    with pytest.raises(ValueError):
        normalize_scope_slots({**decision, "beds": 0})


def _rent_decision(**kwargs):
    return dict(requested_action="project_comparison", task_relation="switch", result_mode="reuse",
                requested_metrics=["median_annual_rent", "rental_contract_count"],
                evidence_sources=["leases"], **kwargs)


def _leases(monkeypatch):
    calls = []

    def fetch(keys, **kwargs):
        calls.append((keys, kwargs))
        return {key: {"median": 72000, "count": 9} for key in keys}

    monkeypatch.setattr(propai_catalog, "project_lease_comparison", fetch)
    return calls


def test_named_sales_switch_updates_focus_for_rents(monkeypatch):
    calls = _leases(monkeypatch)
    memory = ConversationMemory()
    memory.active_entities.update(project="Older House", community="Old Area")
    memory.active_candidates = [{"name": "Older House", "key": "A", "entity_type": "project"}]
    memory.update(user_question="Switch the sales to New House", answer="Three recorded sales",
                  retrieval_result={"_sales_search_scope": {"place": "New House", "sale_project_key": "B"}})
    assert memory.active_entities["project"] == "New House"
    assert memory.active_entities["community"] is None
    assert memory.active_candidates[0]["verified_sale_key"] == "B"
    decision = _rent_decision(subject="named_project", project="New House")
    result = asyncio.run(run._scoped_project_market_comparison("How many leases and what median rent there?",
                                                               memory, decision))
    assert calls[0][0] == ["B"]
    assert "New House" in result["fast_answer"] and "Older House" not in result["fast_answer"]


def test_sales_focus_preserves_displayed_group():
    memory = ConversationMemory()
    group = [{"name": name, "key": name} for name in ("Oak", "Birch", "Elm")]
    memory.active_candidates = group.copy()
    memory.update(user_question="Show sales at Birch", answer="One sale",
                  retrieval_result={"_sales_search_scope": {"place": "Birch", "sale_project_key": "Birch"}})
    assert memory.active_entities["project"] == "Birch"
    assert memory.active_candidates == group


@pytest.mark.parametrize("question,positions,names,expected", [
    ("What were the rents there?", [2, 4], ["Cedar", "Grove"], ["B", "D"]),
    ("And the first and third?", [1, 3], ["Cedar", "Grove"], []),
    ("What were the rents there?", [2, 4], ["Cedar", "Oak"], []),
    ("And the second and fourth?", [2, 4], ["Cedar", "Grove"], []),
])
def test_reused_pair_does_not_reapply_page_indices(monkeypatch, question, positions, names, expected):
    calls = _leases(monkeypatch)
    memory = ConversationMemory()
    memory.active_candidates = [{"name": name, "key": key, "verified_sale_key": key}
                                for name, key in zip(("Oak", "Cedar", "Aster", "Grove"), "ABCD")]
    monkeypatch.setattr(propai_catalog, "latest_sales", lambda **kw: {"count": 4, "value": 830000})
    first = "Compare the second and fourth by sales over 12 months"
    initial = asyncio.run(run._scoped_project_market_comparison(first, memory, {
        "subject": "shown_projects", "result_positions": [2, 4], "task_relation": "switch",
        "requested_action": "project_comparison", "requested_metric": "median_sale_price",
        "evidence_sources": ["sales"], "months": 12, "beds": 1, "home_type": "apartment"}))
    memory.update(user_question=first, answer=initial["fast_answer"], retrieval_result=initial["retrieval_result"])
    saved = memory.turns[-1]["project_market_comparison"]
    assert saved["source_positions"] == [2, 4]
    decision = _rent_decision(subject="shown_projects", result_positions=positions, entities=[
        {"kind": "project", "role": "target", "name": name} for name in names])
    result = asyncio.run(run._scoped_project_market_comparison(question, memory, decision))
    if expected:
        assert calls == [(expected, dict(bedrooms=1, property_type="apartment",
                                         date_from=saved["date_from"], date_to=saved["date_to"]))]
        assert result["action_status"] == "verified"
    else:
        assert not calls and result["action_status"] == "clarification"


def test_verified_ready_scope_includes_completion_in_judge_evidence(monkeypatch):
    def fetch(sql, args):
        assert "status_group, development_status," in sql
        return [dict(key="p", location_key="k", name="Hill", offplan_status="On Sale",
                     status_group="Completed", development_status="FINISHED")]

    def facts(projects, **kwargs):
        projects[0].update(price_kind="recent_sale", price=600000, last_sold_on="2026-06-01")

    monkeypatch.setattr(propai_catalog, "fetch", fetch)
    monkeypatch.setattr(propai_catalog, "_add_sale_facts", facts)
    for name in ("_add_rent_yield", "_attach_photos", "_attach_brochures"):
        monkeypatch.setattr(propai_catalog, name, lambda *args, **kw: None)
    with capture_evidence() as receipts:
        projects, _ = propai_catalog.agent_projects({"ready_only": True, "verify_recommendation_scope": True})
    assert projects[0]["status"] == "On Sale"
    proof = next(row["data"][0] for row in receipts if row["source"] == "catalog_project_completion")
    assert proof["key"] == projects[0]["key"] and proof["status_group"] == "Completed"


@pytest.mark.parametrize("failed", [True, False])
def test_confirmed_empty_lease_lookup_is_distinct_from_error(monkeypatch, failed):
    def lookup(keys, **kwargs):
        assert keys == ["S"]
        if failed:
            raise TimeoutError("lease database unavailable")
        return {}

    monkeypatch.setattr(propai_catalog, "project_lease_comparison", lookup)
    memory = ConversationMemory()
    memory.turns.append({"sales_search_scope": {"sale_project_key": "S", "place": "Seaview"}})
    plan = _rent_decision(subject="named_project", project="Seaview", months=12)
    result = asyncio.run(run._scoped_project_market_comparison("What are the rent and lease count there?", memory, plan))
    assert result["action_status"] == ("unverified" if failed else "verified")
    assert result["project_market_comparison"]["figures"] == ([{}] if failed else [{"count": 0, "median": None}])


def test_area_swap_survives_conflicting_whole_set_flag(monkeypatch):
    from app.answers import area_comparison

    monkeypatch.setattr(propai_catalog, "known_dubai_label", lambda name: name)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(area_comparison, "areas_in", lambda question: ["West", "East"])
    monkeypatch.setattr(run, "_execute_search_from_state", lambda q, m, **kwargs: m.get_dialogue_state())
    prior = {"action": "search", "place": "West or South", "budget_aed": 1750000,
             "catalog_areas": [("West", "master"), ("South", "master")], "beds": 2, "ready_only": True}
    decision = {"areas_add": ["East"], "areas_remove": ["West"], "replace_areas": True,
                "constraints": [{"field": "area", "operation": "set", "value": "East"}]}
    question = "Swap West for East"
    with capture_evidence() as receipts:
        state = run._edit_catalog_purchase_search(question, ConversationMemory(), decision, question, prior)
    assert [name for name, _ in state["catalog_areas"]] == ["South", "East"]
    assert all(state[k] == prior[k] for k in ("beds", "budget_aed", "ready_only"))
    assert receipts[-1]["data"]["retained"] == ["South"]
    decision["areas_remove"] = []
    reset = run._edit_catalog_purchase_search(question, ConversationMemory(), decision, question, prior)
    assert [name for name, _ in reset["catalog_areas"]] == ["East"]


def test_stat_comparison_then_rental_switch_reuses_both_areas(monkeypatch):
    from app.answers import area_comparison

    names = ["North Lake", "West Park"]
    calls = []

    def sales(**kwargs):
        calls.append(kwargs)
        return dict(count=10, value=1450000, last_sale="2025-12-10")

    def leases(place, level, **kwargs):
        calls.append({"place": place, **kwargs})
        return dict(count=6, median=74000)

    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [n for n in names if n in q])
    monkeypatch.setattr(propai_catalog, "latest_sales", sales)
    monkeypatch.setattr(propai_catalog, "area_lease_comparison", leases)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda n: (n, "master"))
    memory = ConversationMemory()
    base = {"information_source": "market", "subject": "area",
            "entities": [dict(kind="area", name=n, role="target") for n in names]}
    result = asyncio.run(run._contextual_analysis_turn(
        "Compare median recorded sales of studios in North Lake and West Park in 2025",
        {"conversation_memory": memory}, dict(base, task_relation="new", requested_action="sales_stat",
        comparison=True, requested_metric="median_sale_price", year=2025, beds=0,
        evidence_sources=["sales"], home_type="apartment")))
    assert all(n in result["fast_answer"] for n in names)
    assert {q["place"] for q in calls} == set(names)
    calls.clear()
    result = asyncio.run(run._contextual_analysis_turn(
        "Show annual rents for both places instead.", {"conversation_memory": memory},
        dict(base, task_relation="switch", requested_action="registered_rents", home_type="any",
             requested_metric="median_annual_rent", evidence_sources=["leases"])))
    assert all(n in result["fast_answer"] for n in names)
    assert {q["place"] for q in calls} == set(names)
    assert all(q["bedrooms"] == 0 and q["property_type"] == "apartment" and
               q["date_from"] == "2025-01-01" and q["date_to"] == "2026-01-01" for q in calls)


def test_typed_area_addition_without_duplicate_edit_keeps_active_target(monkeypatch):
    from app.answers import area_comparison

    monkeypatch.setattr(propai_catalog, "known_dubai_label", lambda name: name)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(area_comparison, "areas_in", lambda question: ["East"])
    monkeypatch.setattr(run, "_execute_search_from_state", lambda q, m, **kwargs: m.get_dialogue_state())
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "place": "West", "catalog_place_level": "master",
                               "budget_aed": 820000, "beds": 0, "ready_only": True})
    decision = {"subject": "area", "task_relation": "continue", "areas_add": ["East"],
                "entities": [dict(kind="area", name=n, role="target") for n in ["West", "East"]],
                "beds": 1, "constraints": [{"field": "bedrooms", "operation": "set", "value": "1"}]}
    q = "One bedroom and include East too"
    state = run._execute_multi_area_budget_search(q, memory, decision, q)
    assert [name for name, _ in state["catalog_areas"]] == ["West", "East"]
    assert state["beds"] == 1 and state["ready_only"] and state["budget_aed"] == 820000


@pytest.mark.parametrize("named", [True, False])
def test_rejected_overview_preserves_only_the_explicit_verified_identity(monkeypatch, named):
    memory = ConversationMemory()
    question = "Details of Harbour Place" if named else "Details of another project"
    prepared = run._fast_answer(question, "Unsupported candidate")
    prepared["response_judge_router"] = {"requested_action": "project_detail", "project": "Harbour Place"}
    prepared["retrieval_result"]["_project_identity"] = {
        "name": "Harbour Place", "verified_sale_key": "exact-key", "price": 123456}

    async def rejected(*args, **kwargs):
        return prepared, None, {}, {"verdict": "PARTIAL", "stage": "response_generation"}

    monkeypatch.setattr(run, "_review_and_repair", rejected)
    final, _ = asyncio.run(run._validated_chat_turn(question, {"conversation_memory": memory}, "en"))
    assert "Unsupported candidate" not in final["fast_answer"]
    assert not final["structured_summary"]["projects"]
    if named:
        assert memory.turns[-1]["project_identity"] == {"name": "Harbour Place", "verified_sale_key": "exact-key"}
        assert memory.active_entities["project"] == "Harbour Place"
        assert run._focused_project_reference(memory, {"subject": "named_project", "project": "Harbour Place",
                                                       "task_relation": "switch"}, "Recent sales there?")["verified_sale_key"] == "exact-key"
    else:
        assert not memory.turns[-1].get("project_identity")


def test_bedroom_evidence_survives_review_without_downloads():
    from app.answers.response_validation import evaluation_payload

    rows = [{"bedrooms": 2, "min_sqft": 922, "max_sqft": 1288, "count": 42}]
    receipts = [{"source": "propai_sales", "data": {"sample": ["x" * 2000] * 10}},
                {"source": "project_fact_sheets", "data": {"Hill": {"sales": {"by_bedrooms_12m": rows}}}}]
    prepared = {"response_judge_evidence": {"retrieval_receipts": receipts}}
    payload = evaluation_payload("Details of Hill", {}, prepared, "Hill has 42 two-bedroom sales.", "en")
    proof = payload["evidence"]["verified_handler_evidence"]
    assert "file_delivery" not in proof
    assert proof["retrieval_receipts"][0]["data"]["Hill"]["sales"]["by_bedrooms_12m"] == rows
    assert receipts[0]["source"] == "propai_sales"
