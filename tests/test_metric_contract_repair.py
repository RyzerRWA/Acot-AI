"""Validate the typed plan before execution, without a model or database."""
import pytest
from app.answers.semantic_contract import plan_contract_issues, typed_metric_mismatch

@pytest.mark.parametrize('family,metric', [
    ('typed_gross_yield','gross_yield'), ('typed_noi','noi'),
    ('typed_noi','net_yield'), ('typed_unit_price','price_per_sqft'),
    ('typed_unit_price','price_per_sqm'), ('typed_compound_growth','exit_value'),
])
def test_compatible_family_and_metric(family,metric):
    p={'requested_action':'calculate','calculation':family,'requested_metric':metric}
    assert not typed_metric_mismatch(p)
    assert not plan_contract_issues('Calculate',p,{'calculate'},{'delegate'})

@pytest.mark.parametrize('family,metric', [
    ('typed_gross_yield','net_yield'), ('typed_noi','price_per_sqft'),
    ('typed_unit_price','sale_count'), ('typed_compound_growth','resale_price_growth'),
])
def test_mismatch_rejected_before_execution(family,metric):
    p={'requested_action':'calculate','calculation':family,'requested_metric':metric}
    assert plan_contract_issues('Calculate',p,{'calculate'},{'delegate'}) == ('typed_metric_mismatch',)
    leaf={**p,'quote':'Calculate','route':'delegate'}
    assert 'typed_metric_mismatch' in plan_contract_issues('Calculate',{'actions':[leaf]},{'calculate'},{'delegate'})

def test_legacy_calculator_not_blocked():
    assert not plan_contract_issues('Calculate',{'requested_action':'calculate','calculation':'equal_exit_cost','requested_metric':'cash_flow'},{'calculate'},{'delegate'})
