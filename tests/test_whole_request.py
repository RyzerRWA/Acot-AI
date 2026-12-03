"""Whole-request regression cases; no external API or database required."""
import asyncio
from datetime import date
import pytest
from app.answers import whole_request as w


@pytest.mark.parametrize('text,expected', [
    ('Is QA Fictional Azure Lantern 391 by QA Fictional Sand Arc a registered launch? Give a source or say what cannot be verified.', ('QA Fictional Azure Lantern 391','QA Fictional Sand Arc')),
    ('Is Ocean Court by Example Homes officially registered with DLD?', ('Ocean Court','Example Homes')),
    ('What is the source for the new launch?', None),
    ('Is Ocean Court by Example Homes registered? Show me 3 projects.', None),
])
def test_registration_subjects(text, expected):
    assert w.registration_subjects(text) == expected


def test_registration_evidence_not_confused_with_official_registration():
    subjects = ('Ocean Court','Example Homes')
    assert 'no exact project-name match' in w.registration_answer(subjects, [])
    assert 'could not verify the stated developer' in w.registration_answer(subjects, [{'developer':'Other Homes'}])
    assert 'not official launch-registration evidence' in w.registration_answer(subjects, [{'developer':'Example Homes'}])


@pytest.mark.parametrize('price,expected', [('2m',('80,000','40,000','2,040,000','2,080,000')), ('750k',('30,000','15,000','765,000','780,000'))])
def test_fee_premise(price, expected):
    answer = w.fee_premise(f'I heard the DLD transfer fee is always 10%. For a {price} resale check the premise before computing my budget.')
    assert answer and all(value in answer for value in expected)
    assert 'conditional subtotals' in answer


def test_fee_does_not_absorb_financing_or_multiple_prices():
    assert w.fee_premise('Verify DLD transfer fee on 2m resale with a mortgage') is None
    assert w.fee_premise('Verify DLD transfer fee on 2m resale or on 3m resale') is None


def test_pulse_independent_scope():
    question = 'The market pulse shows Madinat Al Mataar 16,063 sales. Give exact start/end dates and filters and reconcile your count to the card.'
    assert w.pulse_request(question) == 16063
    def lookup(**kw):
        assert kw['place'] == 'Madinat Al Mataar' and kw['catalog_place_level'] == 'area'
        assert kw['count_only'] is True
        assert kw['sales_scope'] == {'date_from':'2025-12-04', 'date_to':'2026-12-04'}
        return {'count':20000, 'last_sale':'2026-12-01'}
    answer, receipt = w.pulse_answer(('Madinat Al Mataar','area'),16063,date(2026,12,3),lookup)
    assert '+3,937' in answer and 'I cannot confirm the card uses this same window' in answer
    assert receipt['dashboard_scope_verified'] is False


def test_invalid_pulse_receipt_not_zero():
    with pytest.raises(ValueError):
        w.pulse_answer(('Arjan','master'),100,date(2026,12,3),lambda **kw:{})


def test_rental_guard_keeps_metrics_separate():
    text = 'What was the median annual new-contract rent in JLT in 2025 versus renewals? Give counts and remove nonannual contract bias.'
    assert w.rental_comparison(text)
    assert not w.rental_comparison(text+' Also show sales.')
    assert not w.rental_comparison(text+' Apartments only.')
    assert w.covered_requirement('annual_rent_comparison','in JLT in 2025 versus renewals')
    assert w.covered_requirement('annual_rent_comparison','remove nonannual contract bias')
    assert not w.covered_requirement('annual_rent_comparison','verify the source for counts')
    assert not w.covered_requirement('annual_rent_comparison','forecast rent counts')


@pytest.mark.parametrize('beds,days,budget,school,work', [(3,90,'2.1m','Al Barsha','DIFC'),(2,60,'1.53m','JLT','Business Bay')])
def test_family_constraints_and_strict_screen(beds,days,budget,school,work):
    text = f'We need a {beds}-bed in {days} days, {budget} all-in, school in {school} and work at {work}. Compare two areas, then show how losing car access changes your choice.'
    scope = w.family_scenario(text)
    assert scope['days']==days and scope['beds']==beds and scope['school']==school and scope['work']==work
    calls=[]
    def browse(filters, **kwargs):
        calls.append(filters)
        assert filters['ready_only'] and filters['strict_budget']
        assert filters['bedrooms']==beds and filters['max_price']==scope['budget']*100//102
        return [],0,None
    answer=w.family_answer(scope,date(2026,12,3),lambda p:(p,'master'),browse)
    assert len(calls)==2 and calls[0]['communities']==[school] and calls[1]['communities']==[work]
    assert 'move-in deadline, not a commute limit' in answer
    assert 'not verified available units' in answer and 'Without a car' in answer


def test_family_guard_does_not_drop_extra_property_requirements():
    text = 'We need a 3-bed villa in 90 days, 2.1m all-in, school in Al Barsha and work at DIFC. Compare two areas without a car.'
    assert w.family_scenario(text) is None


def test_whole_request_registration_and_fee_before_generic_retrieval(monkeypatch):
    import run
    from app.retrieval import propai_catalog
    seen=[]
    monkeypatch.setattr(propai_catalog,'exact_project_candidates',lambda name: seen.append(name) or [])
    monkeypatch.setattr(run,'record_evidence',lambda *a:None)
    result=asyncio.run(run._whole_request_turn('Is Ocean Court by Example Homes a registered launch? Give a source or say what cannot be verified.',None))
    assert seen==['Ocean Court'] and result['advice_kind']=='registration_check'
    assert result['structured_summary']['projects']==[]
    result=asyncio.run(run._whole_request_turn('I heard the DLD transfer fee is always 10%. For a 2m resale check the premise before computing my budget.',None))
    assert '2,040,000' in result['fast_answer'] and result['advice_kind']=='fee_premise'
    assert asyncio.run(run._whole_request_turn('Show me projects in Dubai Marina.',None)) is None
