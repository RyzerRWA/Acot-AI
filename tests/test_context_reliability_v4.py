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
