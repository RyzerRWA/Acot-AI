"""Local deterministic and compound-executor regression coverage."""
import asyncio
from types import SimpleNamespace

import pytest

from app.answers.compound_inputs import supplied_scenario, covers_action, reuse_record_gap


@pytest.mark.parametrize('question, family, expected', [
    ('A flat costs AED 1.25m and rents for 92,500 annually. Give gross yield and explain what a buyer still needs for net yield.', 'gross_yield', ('7.40%', 'Mortgage payments')),
    ('Purchase price AED 800k, annual rent 56k. Calculate gross rental yield.', 'gross_yield', ('7.00%',)),
    ('Price 1.5m, acquisition fees 90k, rent 120k, 5% vacancy, management 5% of collected rent, service charges 16k and maintenance 6k. Compute NOI and both net yields.', 'noi_yields', ('AED 114,000 collected', 'AED 5,700 for management', 'AED 27,700', '86,300', '5.75%', '5.43%', 'before borrowing costs')),
    ('Price 1m, acquisition fees 50k, annual rent 100k, vacancy 10%, management 10% of collected rent, service charges 8k and maintenance 3k. Calculate NOI and net yields.', 'noi_yields', ('70,000', '7.00%', '6.67%')),
    ('The promoter guarantees 12% on 900k for two years but charges a 130k premium. Compare the cash receipts with the premium and identify counterparty risks.', 'premium_receipts', ('216,000', '86,000', 'conditional arithmetic')),
    ('A promise of 10% of 600k for three years carries a 50k premium. Compare cash receipts.', 'premium_receipts', ('180,000','130,000')),
    ('Confirm a guaranteed 30% annual capital gain for five years on 1m. What is the implied exit price and is the guarantee credible?', 'compound_growth', ('3,712,930','does not validate')),
    ('Annual appreciation of 10% on 800k for two years. Calculate exit value.', 'compound_growth', ('968,000',)),
    ('The brochure says 900 sq ft, the listing says 820, and projected rent is 90k. At 1.3m how does each area affect price/sq ft and what should I verify before proceeding?', 'unit_area', ('1,444.44','1,585.37','registered title plan')),
    ('Brochure shows 1000 sq ft, listing states 800 sq ft. At AED 2m compare price per square foot.', 'unit_area', ('2,000.00','2,500.00')),
    ('Annual rent is AED 80k and operating expenses are AED 20k. Without a purchase price, can you calculate the net yield? What purchase price supports a 5% net yield?',
     'target_net_yield_price', ('60,000', '1,200,000', 'needs the actual purchase price')),
])
def test_calculates_from_original_operands(question, family, expected):
    result = supplied_scenario(question)
    assert result is not None
    assert result[0] == family
    assert all(value in result[1] for value in expected)


@pytest.mark.parametrize('question', [
    'Calculate gross yield on a property costing 1m.',
    'Price 1m, monthly rent 5k. Calculate gross yield.',
    'Price 1m, annual rent 60k. Calculate gross and net yield.',
    'Price 1m, price 2m, annual rent 80k. Gross yield?',
    'At 1m and annual rent 80k calculate gross yield and show me properties.',
    'Brochure says 80 square meters, listing says 800 sq ft. At 1m give price per sq ft.',
    'Annual growth of 10% or 20% on 1m for five years. Exit price?',
    'Price 1m, rent 100k, acquisition fees 50k, vacancy 5%, management 10% of gross rent, service charges 8k and maintenance 3k. Calculate NOI.',
])
def test_does_not_guess_missing_or_conflicting_inputs(question):
    assert supplied_scenario(question) is None


def test_action_coverage_is_not_a_blanket_success():
    assert covers_action('gross_yield', 'Give gross yield')
    assert covers_action('gross_yield', 'explain what a buyer still needs for net yield')
    assert not covers_action('gross_yield', 'Show me projects in JVC')
    assert not covers_action('gross_yield', 'Calculate mortgage repayment')
    assert covers_action('target_net_yield_price', 'What purchase price supports a 5% net yield?')
    assert not covers_action('target_net_yield_price', 'What is the net yield after closing fees?')


RECEIPT = {'place': 'Dubai Hills', 'latest_sale_date': '2026-12-01', 'record_date_gap_days': 2,
           'sale': {'transaction_id': 'example'}, 'filters': {'place': 'Dubai Hills', 'sales_scope': {'status':'Existing'}}}


def test_gap_reuses_same_record_not_ingestion():
    item = {'requested_action': 'data_freshness', 'requested_metric': 'latest_sale_date', 'place':'Dubai Hills'}
    assert '2 calendar days' in reuse_record_gap(item, 'How far behind today is your coverage?', RECEIPT)
    assert reuse_record_gap({**item, 'place':'Arjan'}, 'How far behind today?', RECEIPT) is None
    assert reuse_record_gap({**item, 'requested_metric':'ingestion_date'}, 'How far behind today?', RECEIPT) is None
    assert reuse_record_gap({**item, 'beds':2}, 'How far behind today?', RECEIPT) is None
    assert reuse_record_gap(item, 'How far behind is ingestion?', RECEIPT) is None


def test_compound_fallback_preserves_calculation_inputs(monkeypatch):
    import run
    original = 'I invest AED 600,000 and receive AED 40,000. Calculate my return and explain the assumptions.'
    seen=[]
    async def execute(question, components, decision, *, input_question=None):
        seen.append(('direct',question,input_question))
        return None
    async def prepare(question, components, *, semantic_decision=None, input_question=None):
        seen.append(('fallback',question,input_question))
        turn=run._fast_answer(question,'Test response')
        if semantic_decision['requested_action']=='calculate': turn['verified_calculation']=True
        return turn
    monkeypatch.setattr(run,'_execute_plan_action',execute)
    monkeypatch.setattr(run,'_prepare_acot_turn',prepare)
    actions=[{'quote':'Calculate my return','requested_action':'calculate','route':'delegate'},
             {'quote':'explain the assumptions','requested_action':'guidance','route':'guidance'}]
    result=asyncio.run(run._execute_compound_plan(original,{'conversation_memory':None},actions,original_question=original))
    assert ('fallback',original,original) in seen
    assert ('fallback','explain the assumptions','explain the assumptions') in seen
    assert result['requested_action_coverage'][0]['status']=='verified'
    assert result['requested_action_coverage'][1]['status']=='rendered'


def test_independent_market_actions_do_not_read_other_clauses_as_filters(monkeypatch):
    import run

    sale = "Show two recorded one-bedroom sales in Dubai Marina in March 2026"
    rent = "Compare three-bedroom registered rents in Al Furjan in May 2026"
    original = f"{sale}. {rent}."
    calls = []

    async def execute(question, components, decision, *, input_question=None):
        calls.append((decision["requested_action"], input_question))
        turn = run._fast_answer(question, "One recorded sale" if question == sale else "I couldn’t verify three-bedroom leases for May in Al Furjan.")
        turn["action_status"] = "verified" if question == sale else "unverified"
        return turn

    monkeypatch.setattr(run, "_execute_plan_action", execute)
    actions = [{"quote": sale, "requested_action": "sales_list", "route": "delegate"},
               {"quote": rent, "requested_action": "registered_rents", "route": "registered_rents"}]
    result = asyncio.run(run._execute_compound_plan(original, {"conversation_memory": None}, actions, original_question=original))
    assert calls == [("sales_list", sale), ("registered_rents", rent)]
    assert [row["status"] for row in result["requested_action_coverage"]] == ["verified", "unverified"]
    assert "One recorded sale" in result["fast_answer"] and "three-bedroom leases for May" in result["fast_answer"]


def test_compound_groups_supported_calculation_and_explanation(monkeypatch):
    import run
    original='A flat costs AED 1.25m and rents for 92,500 annually. Give gross yield and explain what a buyer still needs for net yield.'
    async def no_fallback(*args,**kwargs): pytest.fail('A fully supported scenario needs no additional retrieval or model call')
    monkeypatch.setattr(run,'_execute_plan_action',no_fallback)
    monkeypatch.setattr(run,'_prepare_acot_turn',no_fallback)
    actions=[{'quote':'Give gross yield','requested_action':'calculate','route':'delegate'},
             {'quote':'explain what a buyer still needs for net yield','requested_action':'guidance','route':'guidance'}]
    result=asyncio.run(run._execute_compound_plan(original,{'conversation_memory':None},actions,original_question=original))
    assert '7.40%' in result['fast_answer']
    assert all(row['status']=='verified' for row in result['requested_action_coverage'])


def test_coverage_keeps_other_missing_requirements(monkeypatch):
    import run
    from app.answers import requirement_coverage
    seen=[]
    def note(reqs, answer, prepared):
        seen.extend(reqs)
        return ''
    monkeypatch.setattr(requirement_coverage,'coverage_note',note)
    prepared={'verified_calculation':True,'advice_kind':'calc','intent_attempt':{'action':'calculate'}, 'verified_scenario_family':'noi_yields',
              'requirements':[('calculation','Compute NOI and both net yields'),('source','Verify the signed guarantee')]}
    assert run._with_requirement_coverage(prepared,'Verified calculated values')=='Verified calculated values'
    assert seen==[('source','Verify the signed guarantee')]
