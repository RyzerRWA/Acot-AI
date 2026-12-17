"""Exercise the real ACOT entry functions with mocked model/retrieval boundaries."""
import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("amount,bedroom,home", [
    ("१८ लाख दिरहम", "दो बेडरूम", "फ्लैट"),
    ("AED 18 lakh", "do BHK", "flat"),
    ("AED 1.8 million", "two bedrooms", "apartment"),
])
def test_scoped_purchase_and_save_only_with_same_criteria(monkeypatch, amount, bedroom, home):
    import run
    from app.answers.turn_resolve import normalize_buyer_route
    from app.memory.conversation_memory import ConversationMemory
    from app.retrieval import propai_catalog as catalog

    question = f"Motor City {amount} {bedroom} {home}"
    plan = dict(route="buyer_statement", requested_action="acknowledge", task_relation="new",
                subject="area", place="Motor City", beds=2, home_type="apartment", budget_aed=1800000,
                information_source="conversation", evidence_sources=["conversation"],
                buyer_context_action="update", buyer_updates=[
                    dict(field=field, operation="set", value=value, quote=quote)
                    for field, value, quote in [
                        ("budget_aed", "1800000", amount), ("bedrooms", "2", bedroom),
                        ("location", "Motor City", "Motor City"), ("property_type", "apartment", home)]])
    for extra in [dict(result_mode=None), dict(result_mode="start", buyer_context_hypothetical=True),
                  dict(result_mode="start", task_relation="review"), dict(result_mode="start", beds=4),
                  dict(result_mode="start", purpose="rental_home"), dict(result_mode="start", place="JLT"),
                  dict(result_mode="start", home_type="villa")]:
        memory_plan = {**plan, **extra}
        assert normalize_buyer_route(question, memory_plan) == memory_plan
    calls = []
    def browse(filters, **kwargs):
        calls.append(filters)
        return [dict(id="abc", name="Elm", price=1650000, price_kind="recent_sale",
                     bedroom_min=2, bedroom_max=2, last_sale="2026-11-28")], 1, None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda area: (area, "master"))
    monkeypatch.setattr(catalog, "developers_in_question", lambda q: [])
    comp = _components(monkeypatch, run)
    comp.update(conversation_memory=ConversationMemory(), _judge_staged=True)
    canonical = "I want to buy a 2-bedroom flat in Motor City for up to AED 1800000."
    result = asyncio.run(run._prepare_acot_turn(canonical, comp, input_question=question,
        semantic_decision={**plan, "result_mode": "start", "canonical_question": canonical}))
    assert result["semantic_execution"]["action"] == "search"
    assert len(calls) == 1
    assert calls[0]["communities"] == ["Motor City"] and calls[0]["max_price"] == 1800000
    assert calls[0]["bedrooms"] == 2 and calls[0]["property_types"] == ["apartment"]
    assert result["structured_summary"]["projects"][0]["id"] == "abc"


@pytest.mark.parametrize("wording,operator", [
    ("I need a 3-bedroom in Motor City for AED 2.4M to buy.", "lte"),
    ("Motor City mein 3-bedroom under AED 2.4M chahiye", "lt"),
    ("मुझे Motor City में AED 2.4M तक 3-bedroom चाहिए।", "lte"),
])
def test_buyer_route_cannot_swallow_a_scoped_search(monkeypatch, wording, operator):
    import run
    from app.memory.conversation_memory import ConversationMemory
    from app.retrieval import propai_catalog as catalog

    plan = dict(
        route="buyer_statement", information_source="conversation", requested_action="search",
        evidence_sources=["conversation"], task_relation="new", place="Motor City", beds=3,
        budget_aed=2_400_000, purpose="investment", home_type="apartment",
        constraints=[
            dict(field="personal_budget_aed", operation="set", value="2400000"),
            dict(field="purpose", operation="set", value="investment"),
            dict(field="property_type", operation="set", value="apartment"),
        ],
        buyer_context_action="update", buyer_updates=[
            dict(field="budget_aed", operation="set", value="2400000", quote="AED 2.4M"),
            dict(field="property_type", operation="set", value="apartment", quote="3-bedroom"),
        ],
    )
    original = deepcopy(plan)
    calls = []

    def browse(filters, **kwargs):
        calls.append(filters)
        return [dict(id=str(n), name=f"Building {n}", price=n, price_kind="recent_sale",
                     bedroom_min=3, bedroom_max=3) for n in (2_350_000, 2_400_000, 2_400_001)], 3, None

    comp = _components(monkeypatch, run)
    comp.update(conversation_memory=ConversationMemory(), _judge_staged=True)
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda area: (area, "master"))
    monkeypatch.setattr(catalog, "developers_in_question", lambda q: [])
    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    turn = asyncio.run(run._prepare_acot_turn(wording, comp, semantic_decision=plan))
    assert plan == original
    assert turn["semantic_execution"]["path"] == "direct_plan"
    assert turn["response_judge_router"]["information_source"] == "market"
    assert turn["response_judge_router"]["evidence_sources"] == ["catalog", "sales"]
    assert len(calls) == 1
    assert calls[0]["communities"] == ["Motor City"] and calls[0]["bedrooms"] == 3
    assert calls[0]["max_price"] == 2_400_000 and calls[0]["strict_budget"]
    assert not calls[0].get("property_types")
    assert bool(calls[0].get("exclusive_max_price")) == (operator == "lt")
    expected = [2_350_000] if operator == "lt" else [2_350_000, 2_400_000]
    assert [p["price"] for p in turn["structured_summary"]["projects"]] == expected
    assert "Building 2350000" in turn["fast_answer"]


@pytest.mark.parametrize("action", [
    "search", "recommend", "sales_list", "sales_stat", "registered_rents", "project_comparison",
    "area_comparison", "project_detail",
])
def test_action_survives_conflicting_statement_route_in_plan_and_steps(action):
    from app.answers.turn_resolve import resolve_contextual_turn

    question = "Use these options. Count the active projects."
    step = dict(requested_action=action, route="buyer_statement", information_source="conversation",
                quote="Use these options.", task_relation="switch", result_positions=[1, 3], beds=0, months=6)
    count = dict(requested_action="project_count", route="delegate", information_source="market",
                 quote="Count the active projects.")
    calls = []

    async def planner(prompt):
        calls.append(prompt)
        return json.dumps({**step, "actions": [step, count], "secondary_actions": ["project_count"]})

    plan = asyncio.run(resolve_contextual_turn(question, None, planner))
    assert len(calls) == 1
    assert [a["requested_action"] for a in plan["actions"]] == [action, "project_count"]
    for item in (plan, plan["actions"][0]):
        assert item["requested_action"] == action and item["route"] != "buyer_statement"
        assert item["information_source"] == "market"
        assert item["result_positions"] == [1, 3] and item["beds"] == 0 and item["months"] == 6


def test_buyer_scope_keeps_explicit_type_and_independent_price_filters():
    from app.answers.turn_resolve import normalize_buyer_route

    q = "I have AED 2M. Find 3-bedroom villas below AED 1.8M."
    edits = [dict(field="personal_budget_aed", operation="set", value="2000000"),
             dict(field="budget_aed", operation="lt", value="1800000"),
             dict(field="property_type", operation="set", value="villa")]
    plan = dict(route="buyer_statement", requested_action="search", task_relation="new",
                home_type="villa", constraints=edits, budget_aed=1_800_000, buyer_updates=[
                    dict(field="property_type", operation="set", value="villa", quote="3-bedroom"),
                    dict(field="budget_aed", operation="set", value="2000000", quote="AED 2M"),
                ])
    result = normalize_buyer_route(q, plan)
    assert result["home_type"] == "villa" and result["constraints"] == edits
    assert result["budget_aed"] == 1_800_000


def test_acknowledgement_recall_and_user_input_math_stay_off_market():
    from app.answers.turn_resolve import normalize_buyer_route

    for action in ("acknowledge", "recall", "brief_update"):
        plan = dict(requested_action=action, route="buyer_statement", information_source="conversation")
        assert normalize_buyer_route("My plans", plan) == plan
    math = dict(requested_action="calculate", route="buyer_statement", information_source="conversation",
                evidence_sources=["conversation"],
                operands=[dict(field="purchase_price", value=900000, basis="paid 900k")])
    fixed = normalize_buyer_route("I paid 900k", math)
    assert fixed["route"] == "buyer_calculation" and fixed["information_source"] == "none"
    assert fixed["evidence_sources"] == ["user_inputs"]
    assert fixed["operands"] == math["operands"]


def test_direct_typed_operation_never_calls_retrieval(monkeypatch):
    import run
    q='I paid 875k. Tenant rent is 5,250 a month. What percentage comes back before costs?'
    async def unexpected(*args,**kwargs):
        raise AssertionError('A user-input calculation must not retrieve market data')
    monkeypatch.setattr(run,'_contextual_analysis_turn',unexpected)
    decision={'requested_action':'calculate','information_source':'none','calculation':'typed_gross_yield',
              'requested_metric':'gross_yield','evidence_sources':['user_inputs'],'operands':[
                  {'field':'purchase_price','basis':'paid 875k','value':875000},
                  {'field':'monthly_rent','basis':'rent is 5,250 a month','value':5250}]}
    result=asyncio.run(run._execute_plan_action('What percentage comes back before costs?',{'conversation_memory':None},decision,input_question=q))
    assert '7.20%' in result['fast_answer']
    assert result['verified_calculation'] and result['execution_contract']=='typed_calculation'


def _components(monkeypatch,run):
    monkeypatch.setattr(run,'_apply_pending_place_choice',lambda question,memory: question)
    monkeypatch.setattr(run,'_classify_small_talk',lambda question: None)
    async def no_guard(*args,**kwargs): return None
    monkeypatch.setattr(run,'_whole_request_turn',no_guard)
    return dict(hybrid_retriever=None, context_builder=None, investment_analyzer=None, rag_chain=None,conversation_memory=SimpleNamespace())


def _action(q,action):
    return dict(quote=q,requested_action=action,route='delegate')


def test_pre_resolved_malformed_plan_does_not_execute_valid_subset(monkeypatch):
    import run
    comp=_components(monkeypatch,run)
    monkeypatch.setattr(run,'_llm_generate_from',lambda *args:None)
    async def unexpected(*args,**kwargs): raise AssertionError('Invalid plan must not execute a subset')
    monkeypatch.setattr(run,'_execute_plan_action',unexpected)
    monkeypatch.setattr(run,'_execute_compound_plan',unexpected)
    q='Count the sales. Show the projects.'
    p={'requested_action':'sales_count','route':'delegate','actions':[_action('Count the sales','sales_count'),_action('invented quote','search')]}
    result=asyncio.run(run._prepare_acot_turn_inner(q,comp,original_question=q,coverage_context={'decision':p}))
    assert result['execution_contract']=='invalid_plan' and result['action_status']=='clarification'


def test_structural_repair_is_bounded_and_valid_plan_dispatched(monkeypatch):
    import run
    from app.answers import turn_resolve
    comp=_components(monkeypatch,run)
    monkeypatch.setattr(run,'_llm_generate_from',lambda *args:object())
    q='Count the sales. Show the projects.'
    valid={'requested_action':'sales_count','route':'delegate','actions':[_action('Count the sales','sales_count'),_action('Show the projects','search')]}
    broken={**valid,'actions':[_action('Count the sales','sales_count'),_action('invented quote','search')]}
    calls=[]
    async def resolve(*args,**kwargs):
        calls.append(kwargs)
        return broken if len(calls)==1 else valid
    monkeypatch.setattr(turn_resolve,'resolve_contextual_turn',resolve)
    async def compound(question,components,actions,**kwargs):
        assert len(actions)==2 and actions[1]['requested_action']=='search'
        return run._fast_answer(question,'both actions dispatched')
    monkeypatch.setattr(run,'_execute_compound_plan',compound)
    ctx={}
    result=asyncio.run(run._prepare_acot_turn_inner(q,comp,original_question=q,coverage_context=ctx))
    assert len(calls)==2 and 'review' in calls[1]
    assert ctx['execution_path']=='compound' and 'plan_contract_repair' in result['timing_ms']
