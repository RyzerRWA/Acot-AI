"""Unseen wording and typed-plan boundaries, without a model or database.

Fixtures represent planner output; these do not establish live planner accuracy.
"""
import pytest
from app.answers.semantic_contract import typed_calculation, plan_contract_issues


def op(field, basis, value):
    return {'field':field,'basis':basis,'value':value}


def plan(family, operands, metric=None, **extra):
    return dict(calculation=family, requested_action='calculate', information_source='none',
                evidence_sources=['user_inputs'], operands=operands, requested_metric=metric, **extra)


@pytest.mark.parametrize('question,price,rent,field,p,r,expected', [
    ('I paid 750k. The tenant pays rent of 4,500 every month. What percentage comes back before bills?', 'paid 750k','rent of 4,500 every month','monthly_rent',750000,4500,'7.20%'),
    ('Buying price is AED 960,000; letting income is 72k a year. How much of the price comes back yearly?', 'price is AED 960,000','letting income is 72k a year','annual_rent',960000,72000,'7.50%'),
    ('I invested 1.8 million. Rent received is 135 thousand per year. Return before expenses?', 'invested 1.8 million','Rent received is 135 thousand per year','annual_rent',1800000,135000,'7.50%'),
    ('What fraction of my outlay comes back? A home costing 2.4m with rent of 12k a month.', 'costing 2.4m','rent of 12k a month','monthly_rent',2400000,12000,'6.00%'),
    ('Apartment price 525k, annual rent 0. What is the gross return while empty?', 'price 525k','annual rent 0','annual_rent',525000,0,'0.00%'),
])
def test_same_operation_different_wording(question,price,rent,field,p,r,expected):
    result=typed_calculation(question,plan('typed_gross_yield',[op('purchase_price',price,p),op(field,rent,r)],'gross_yield'))
    assert result.answer and expected in result.answer


def test_net_income_from_explicit_totals():
    q='I bought for 1.4m, collected rent 95k per year, total owner expenses 23k each year and acquisition fees 70k. How much is left and what percent of my capital is that?'
    r=typed_calculation(q,plan('typed_noi',[op('purchase_price','bought for 1.4m',1400000),op('annual_collected_rent','collected rent 95k per year',95000),op('annual_operating_costs','total owner expenses 23k each year',23000),op('acquisition_fees','acquisition fees 70k',70000)],'noi'))
    assert '72,000.00' in r.answer and '5.14%' in r.answer and '4.90%' in r.answer


def test_area_conversion_not_geographical_retrieval():
    q='I paid 950k. Floor space is 100 sqm. What is the cost per square foot?'
    r=typed_calculation(q,plan('typed_unit_price',[op('purchase_price','paid 950k',950000),op('area_sqm','Floor space is 100 sqm',100)],'price_per_sqft'))
    assert '882.58' in r.answer and '9,500.00' in r.answer


def test_compounding_from_new_values():
    q='Initial value 800k, grows 8 percent every year, for three years. What would that be worth?'
    r=typed_calculation(q,plan('typed_compound_growth',[op('purchase_price','Initial value 800k',800000),op('growth_rate_pct','grows 8 percent every year',8),op('years','three years',3)],'exit_value'))
    assert '1,007,769.60' in r.answer and 'Actual future sale prices remain unknown' in r.answer


@pytest.mark.parametrize('question,price,rent,field,p,r',[
    ('Price 1m, rent 5k monthly.','Price 1m','rent 5k monthly','annual_rent',1000000,5000),
    ('Price 1m, rent 60k per year.','Price 1m','rent 60k per year','annual_rent',2000000,60000),
    ('Price 1m, rent 60k per year.','Price 1m','rent 70k per year','annual_rent',1000000,70000),
    ('Price 1m or 2m, rent 60k per year.','Price 1m or 2m','rent 60k per year','annual_rent',1000000,60000),
    ('Price USD 1m, rent 60k per year.','Price USD 1m','rent 60k per year','annual_rent',1000000,60000),
    ('Price 1m, rent 60k.','Price 1m','rent 60k','annual_rent',1000000,60000),
    ('Price 0, rent 60k per year.','Price 0','rent 60k per year','annual_rent',0,60000),
])
def test_missing_ambiguous_or_invented_operands_rejected(question,price,rent,field,p,r):
    result=typed_calculation(question,plan('typed_gross_yield',[op('purchase_price',price,p),op(field,rent,r)]))
    assert result.issue and not result.answer


def test_calculation_does_not_absorb_unrelated_market_or_secondary_action():
    q='Price 1m, annual rent 60k. Show projects too.'
    operands=[op('purchase_price','Price 1m',1000000),op('annual_rent','annual rent 60k',60000)]
    assert typed_calculation(q,plan('typed_gross_yield',operands,secondary_actions=['search'])) is None
    p=plan('typed_gross_yield',operands);p['information_source']='market'
    assert typed_calculation(q,p) is None
    p=plan('typed_gross_yield',operands,'net_yield')
    assert typed_calculation(q,p).issue=='metric_mismatch'


def test_gross_yield_grounds_short_quotes_and_discloses_receipt_assumption():
    q = 'I pay AED 1,240,000 and collect AED 86,800 a year. Gross yield?'
    operands = [op('purchase_price', 'AED 1,240,000', 1240000), op('annual_rent', 'AED 86,800 a year', 86800)]
    result = typed_calculation(q, plan('typed_gross_yield', operands, 'gross_yield'))
    assert '7.00%' in result.answer and 'If the stated receipts are gross rental income' in result.answer
    unrelated = q.replace(' a year', ' a year in dividends')
    assert typed_calculation(unrelated, plan('typed_gross_yield', operands, 'gross_yield')).answer is None


def test_subject_recovers_only_from_consistent_entity_fields():
    from app.answers.semantic_contract import normalize_subject

    label = 'North Residence 2'
    malformed = {'subject': label, 'project': label, 'entities': [{'kind': 'project', 'role': 'target', 'name': label}]}
    normalized = normalize_subject(malformed)
    assert normalized['subject'] == 'named_project' and normalized['project'] == label
    assert normalize_subject({**malformed, 'subject': 'area', 'requested_action': 'project_detail'})['subject'] == 'named_project'
    assert 'key' not in normalized['entities'][0]
    assert plan_contract_issues(label, {**malformed, 'project': 'Another Building'}, set(), set()) == ('invalid_subject_type',)


ALLOWED={'sales_count','calculate','search','chart'}
ROUTES={'delegate','guidance'}


def action(quote, kind='sales_count', **extras):
    return dict(quote=quote,requested_action=kind,route='delegate',**extras)


def issues(q,actions):
    return plan_contract_issues(q,{'actions':actions},ALLOWED,ROUTES)


def test_independent_actions_preserve_order_and_scope():
    q='Count homes in JVC. Then compare my expenses. Show Marina projects.'
    actions=[action('Count homes in JVC'),action('compare my expenses','calculate'),action('Show Marina projects','search')]
    assert not issues(q,actions)
    assert len(actions)==3


@pytest.mark.parametrize('bad,expected',[
    (action('invented wording'),'ungrounded_subaction_quote'),
    ({'quote':'Show projects','requested_action':'unknown','route':'delegate'},'unsupported_subaction'),
    ({'quote':'Show projects','requested_action':'search','route':'unknown'},'invalid_subaction_route'),
    (None,'invalid_action_object'),
])
def test_invalid_subaction_cannot_silently_disappear(bad,expected):
    assert expected in issues('Count homes. Show projects.',[action('Count homes'),bad])


def test_duplicate_label_with_distinct_scope_cannot_silently_merge():
    assert 'conflicting_duplicate_subactions' in issues('Count homes.',[action('Count homes',place='JVC'),action('Count homes',place='Arjan')])
    assert not issues('Count homes.',[action('Count homes',place='JVC'),action('Count homes',place='JVC')])


def test_ordinary_single_plan_unchanged():
    assert not plan_contract_issues('What about JVC?',{'requested_action':'search'},ALLOWED,ROUTES)
    assert not plan_contract_issues('Hello',None,ALLOWED,ROUTES)


@pytest.mark.parametrize("source_action, dependency, expected", [
    ("search", 1, None),
    ("search", None, None),
    ("search", 2, "invalid_action_dependency"),
    ("search", True, "invalid_action_dependency"),
    ("sales_count", 1, "incompatible_action_dependency"),
])
def test_same_turn_comparison_dependency_must_point_to_an_earlier_search(source_action, dependency, expected):
    from app.answers.turn_resolve import requested_actions

    question = "Find two waterfront projects. Compare their sale prices."
    plan = {"actions": [
        action("Find two waterfront projects", source_action),
        action("Compare their sale prices", "project_comparison", subject="shown_projects", depends_on=dependency),
    ]}
    found = plan_contract_issues(question, plan, ALLOWED | {"project_comparison"}, ROUTES)
    if expected:
        assert expected in found
    else:
        assert not found
        grounded = requested_actions(question, plan)
        assert [item.get("_action_index") for item in grounded] == ([1, 2] if dependency else [None, None])


@pytest.mark.parametrize('amount,basis,value', [
    ('price 1.25m','price 1',1),
    ('price 1 million','price 1',1),
    ('price 1,200,000','price 1',1),
    ('annual maintenance costs 10k','annual maintenance costs 10k',10000),
])
def test_truncated_or_wrong_role_operand_rejected(amount,basis,value):
    q=amount+'; annual rent 60k.'
    r=typed_calculation(q,plan('typed_gross_yield',[op('purchase_price',basis,value),op('annual_rent','annual rent 60k',60000)]))
    assert r.issue and not r.answer


def test_diagnostics_does_not_confuse_missing_evidence_and_lookup_failure():
    from app.answers.semantic_contract import execution_summary
    p={'requested_action':'sales_count','route':'delegate'}
    assert execution_summary(p,{'timing_ms':{'evidence_lookup_error':True}})['outcome']=='lookup_failed'
    assert execution_summary(p,{'action_status':'unverified'})['outcome']=='evidence_unverified'
    assert execution_summary(p,{'execution_contract':'invalid_plan'})['outcome']=='planning_failed'
    assert execution_summary(p,{'verified_calculation':True,'action_status':'verified'})['outcome']=='arithmetic_verified'
    assert execution_summary(p,{})['outcome']=='rendered_not_independently_verified'
