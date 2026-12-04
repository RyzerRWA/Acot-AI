"""Pure contract checks: original text, explicit scope edits, and stored scopes.
These tests verify executor inputs, not live LLM accuracy or database truth.
"""
from types import SimpleNamespace
from app.answers.semantic_contract import typed_calculation
from app.answers.plan_scope import (
    date_scope, exact_period_note, normalize_scope_slots, carry_task_scope,
    candidate_cap_rows, referenced_purchase_cap, covered_by_verified_quote,
)
from app.memory.dialogue_state import normalize_dialogue_state, patch_dialogue_state
import pytest


def calc(family, question, operands):
    return typed_calculation(question, {'requested_action':'calculate','information_source':'none',
        'evidence_sources':['user_inputs'],'calculation':family,
        'operands':[{'field':field,'basis':basis,'value':value} for field,basis,value in operands]})


@pytest.mark.parametrize('question,operands,expected', [
    ('Paid AED 1.6m. Rent comes to 9k every month. What fraction comes back before bills?', [('purchase_price','1.6m',1600000),('monthly_rent','9k',9000)], '6.75%'),
    ('Flat ka price AED 1.2m hai, rent 84k per year milta hai. Kharcha se pehle kitna return?', [('purchase_price','price AED 1.2m',1200000),('annual_rent','84k',84000)], '7.00%'),
    ('एक घर की कीमत AED 900,000 है और मासिक किराया AED 5,250 है। सालाना ग्रॉस रिटर्न कितना होगा?', [('purchase_price','purchase price AED 900,000',900000),('monthly_rent','monthly rent AED 5,250',5250)], '7.00%'),
    ('I paid 2.3m. The annual rent is 138k. Before bills?', [('purchase_price','2.3m',2300000),('annual_rent','138k',138000)], '6.00%'),
])
def test_source_grounding_with_short_or_translated_quotes(question,operands,expected):
    r=calc('typed_gross_yield',question,operands)
    assert r.answer and expected in r.answer


def test_sqm_conversion():
    q='I paid 1.75m for the home, floor space measures 125 square metres. How much per square foot?'
    r=calc('typed_unit_price',q,[('purchase_price','1.75m',1750000),('area_sqm','125',125)])
    assert r.answer and '1,300.64' in r.answer


def test_noi_complete_cost_basis():
    q='I bought for 1.3m, collected rent of 88k per year. Total annual owner expenses are 26k. Closing fees were 65k.'
    r=calc('typed_noi',q,[('purchase_price','1.3m',1300000),('annual_collected_rent','88k',88000),('annual_operating_costs','26k',26000),('acquisition_fees','65k',65000)])
    assert r.answer and all(v in r.answer for v in ('62,000','4.77%','4.54%'))
    assert "AED 88,000.00 collected rent − AED 26,000.00 annual operating costs" in r.answer
    assert "AED 62,000.00 ÷ AED 1,300,000.00" in r.answer
    assert "**What it means:**" in r.answer and "before borrowing costs" in r.answer


@pytest.mark.parametrize('question,operands',[
    ('Price 1m. Rent 60k. What return?', [('purchase_price','1m',1000000),('annual_rent','60k',60000)]),
    ('Price 1m or 2m. Rent 60k a year.', [('purchase_price','1m',1000000),('annual_rent','60k a year',60000)]),
    ('Price 1m. Price 2m. Rent 60k a year.', [('purchase_price','1m',1000000),('annual_rent','60k a year',60000)]),
    ('Price USD 1m. Annual rent AED 60k.', [('purchase_price','1m',1000000),('annual_rent','60k',60000)]),
    ('Price 1m. Annual rent 60k.', [('purchase_price','1m',1000000),('annual_rent','60k',65000)]),
    ('Price 1m. Rent 5k every month.', [('purchase_price','1m',1000000),('annual_rent','5k',5000)]),
])
def test_ambiguous_wrong_or_missing_inputs_still_rejected(question,operands):
    assert not calc('typed_gross_yield',question,operands).answer


def test_explicit_interval_not_whole_year():
    d=date_scope('Between July and September 2026',{'year':2026},{},carry=False)
    assert d=={'date_from':'2026-07-01','date_to':'2026-10-01'}
    assert '2026-09-30' in exact_period_note(d)


def test_inclusive_iso_dates_and_leap_day():
    d=date_scope('from 2024-02-01 to 2024-02-29',{}, {},carry=False)
    assert d['date_to']=='2024-03-01'


def test_typed_date_bounds_and_edit_keep():
    p={'constraints':[{'field':'from_date','operation':'set','value':'2025-04-01'}, {'field':'to_date','operation':'set','value':'2025-06-30'}]}
    d=date_scope('the second quarter',p,{},carry=False)
    prior={'sales_scope':d,'action':'sales_count','place':'JVC'}
    assert carry_task_scope({'requested_action':'sales_stat','task_relation':'continue'},prior)
    assert date_scope('Same period in Arjan',{},prior,carry=True)==d
    assert date_scope('Only 2 bedrooms',{'year':2025},prior,carry=True)==d
    assert date_scope('Last six months',{'months':6},prior,carry=True) is None
    assert date_scope('new question',{},prior,carry=False) is None


def test_invalid_or_partial_interval_fails_instead_of_broadening():
    for decision in ({'constraints':[{'field':'from_date','operation':'set','value':'2026-03-01'}]},
                     {'constraints':[{'field':'from_date','operation':'set','value':'2026-03-01'},{'field':'to_date','operation':'set','value':'2026-02-01'}]}):
        with pytest.raises(ValueError): date_scope('requested dates',decision,{},carry=False)


def test_typed_scalar_edits_and_area_target():
    decision=normalize_scope_slots({'requested_action':'search','constraints':[
        {'field':'budget_aed','operation':'lt','value':'1400000'}, {'field':'ready','operation':'set','value':'true'},
        {'field':'bedrooms','operation':'set','value':'2'}, {'field':'property_type','operation':'set','value':'apartment'}],
        'entities':[{'kind':'area','role':'target','name':'JLT'}]})
    assert (decision['budget_aed'],decision['ready'],decision['beds'],decision['home_type'],decision['place'])==(1400000,True,2,'apartment','JLT')


def test_search_state_keeps_hard_operator_and_type():
    state=normalize_dialogue_state({'action':'search','search_budget_operator':'lt','search_property_type':'apartment','ready_only':True,'budget_aed':1400000})
    edited=patch_dialogue_state(state,{'place':'Arjan'})
    assert edited['search_budget_operator']=='lt' and edited['search_property_type']=='apartment' and edited['ready_only']
    assert normalize_dialogue_state({**edited,'action':'sales_count'})['search_budget_operator'] is None


def test_cap_boundary_and_unknown_prices():
    rows=[{'price':900000},{'price':1000000},{'price':1200000},{'price':None}]
    assert candidate_cap_rows(rows,1000000,True)==rows[:1]
    assert candidate_cap_rows(rows,1000000,False)==rows[:2]


def test_reference_uses_prior_buyer_price_not_answer():
    m=SimpleNamespace(last_user_question='And if the purchase price were 1.4m instead, what percentage would I keep?')
    assert referenced_purchase_cap('Show homes below that price',m)==(True,1400000)
    m.last_user_question='Purchase price 1.4m or 1.6m.'
    assert referenced_purchase_cap('Show homes below that price',m)==(True,None)
    assert referenced_purchase_cap('New search in Marina',m)==(False,None)


def test_verified_quote_punctuation_and_unrelated_requirement():
    assert covered_by_verified_quote('what fraction comes back before costs','What fraction comes back before costs?')
    assert not covered_by_verified_quote('net income after costs','What fraction comes back before costs?')
