from types import SimpleNamespace
import pytest
from app.answers.buyer_context import apply_updates, context_action, guidance, render_context
from app.answers.semantic_contract import plan_contract_issues


def edit(field, value, quote):
    return dict(field=field,value=str(value),quote=quote,operation='set')


@pytest.mark.parametrize('label', ['personal_use', 'owner-occupied', 'family home', 'end_use'])
def test_grounded_purpose_alias_does_not_drop_other_fields(label):
    q='A home for our family. Budget AED 2.6m including fees. Four bedrooms.'
    updates=[edit('purpose',label,'for our family'),edit('budget_aed',2600000,'AED 2.6m'),edit('budget_basis','including fees','including fees'),edit('bedrooms',4,'Four bedrooms')]
    state,error=apply_updates({},q,updates)
    assert error is None
    assert state['purpose']['value']=='for our family'
    assert state['budget_aed']['value']==2600000 and state['bedrooms']['value']==4
    assert state['budget_basis']['value']=='including fees'


@pytest.mark.parametrize('q', ['Not for our family.', 'Investment for our family.', 'We need office space.'])
def test_purpose_not_inferred_when_negated_conflicting_or_unrelated(q):
    state,error=apply_updates({},q,[edit('purpose','personal_use',q)])
    assert error and state=={}


def test_recall_uses_saved_requirements_without_redundant_selector():
    mem=SimpleNamespace(buyer_context={'budget_aed':{'value':2600000,'quote':'2.6m'},'bedrooms':{'value':4,'quote':'Four bedrooms'}})
    state,mode,error=context_action(mem,'Remind me of my needs.',{'requested_action':'recall','recall_fields':['requirements','budget']})
    assert mode=='recall' and not error and '2,600,000' in render_context(state)
    for p in ({'requested_action':'recall','recall_fields':['history']},{'requested_action':'recall','recall_fields':['budget'],'secondary_actions':['sales_count']},{'requested_action':'recall','recall_fields':['budget'],'history':True}):
        assert context_action(mem,'Review what I said',p)==(None,None,None)


def test_candidate_gap_is_explicit_even_without_candidates():
    assert 'not established two distinct catalog candidates' in guidance({'budget_aed':{'value':1000000,'quote':'1m'}},candidate_requested=True)


def check(q,plan):
    return plan_contract_issues(q,plan,{'sales_count','calculate','search'},{'delegate'})


@pytest.mark.parametrize('marker',['Separately,','Independently:'])
def test_independent_action_missing_from_plan_detected(marker):
    q=f'Count sales in Area A. {marker} Calculate gross yield on 1m and annual rent 80k.'
    assert 'missing_independent_actions' in check(q,{'requested_action':'calculate'})
    leaf=lambda action,quote:dict(requested_action=action,route='delegate',quote=quote)
    assert 'missing_independent_actions' in check(q,{'actions':[leaf('sales_count','Count sales in Area A')]})
    assert not check(q,{'actions':[leaf('sales_count','Count sales in Area A'),leaf('calculate',f'{marker} Calculate gross yield on 1m and annual rent 80k')]})
    assert 'missing_independent_actions' in check(q,{'actions':[leaf('calculate',q)]})


def test_normal_calculation_and_dependent_explanation_not_split():
    assert not check('Calculate gross yield. Explain how it changes with vacancy.',{'requested_action':'calculate'})


@pytest.mark.parametrize(('search_quote', 'sale_quote'), [
    ('Find three buildings in Arjan', 'Count the March sales in Dubai Marina'),
    ('Arjan mein teen projects dikhao', 'Dubai Marina ki March sales kitni thi'),
    ('अरजान में तीन प्रोजेक्ट दिखाओ', 'दुबई मरीना में मार्च की बिक्री गिनो'),
])
def test_declared_second_action_requires_its_own_grounded_plan(search_quote, sale_quote):
    question = f'{search_quote}. {sale_quote}?'
    search = dict(requested_action='search', route='delegate', quote=search_quote)
    sale = dict(requested_action='sales_count', route='delegate', quote=sale_quote)
    plan = dict(requested_action='search', secondary_actions=['sales_count'])
    assert 'missing_declared_actions' in check(question, plan)
    assert 'missing_declared_actions' in check(question, {**plan, 'actions': [search]})
    assert 'missing_declared_actions' in check(question, {**plan, 'actions': [sale]})
    assert check(question, {**plan, 'actions': [search, sale]}) == ()


def test_actions_with_different_ordinal_scopes_cannot_collapse():
    question = 'Compare the projects on the first and second pages'
    leaf = dict(requested_action='sales_count', route='delegate', quote=question)
    plan = dict(actions=[{**leaf, 'result_page': 1}, {**leaf, 'result_page': 2}])
    assert 'conflicting_duplicate_subactions' in check(question, plan)


def test_mixed_language_comparison_preserves_result_reference_and_explicit_month():
    import asyncio
    import json
    from app.answers.turn_resolve import resolve_contextual_turn
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    memory.active_candidates = [{'name': 'Project A', 'id': 'a', 'entity_type': 'project'},
                                {'name': 'Project B', 'id': 'b', 'entity_type': 'project'}]
    memory.set_dialogue_state({'action': 'search', 'beds': 2})

    async def dropped_slots(_):
        return json.dumps({'route': 'delegate', 'requested_action': 'project_comparison',
                           'subject': 'shown_projects', 'task_relation': 'new', 'result_mode': 'start', 'result_positions': [1, 2]})

    plan = asyncio.run(resolve_contextual_turn('In dono mein February 2026 ke recorded sales compare karo.', memory, dropped_slots))
    assert (plan['month'], plan['year'], plan['result_positions']) == (2, 2026, [1, 2])
    assert plan['result_mode'] == 'reuse' and plan['task_relation'] == 'switch'
