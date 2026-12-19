import pytest

from app.answers.semantic_contract import typed_calculation


def calculate(question, price=1250000, rent=90000, cadence="annual_rent"):
    return typed_calculation(question, {
        "requested_action": "calculate", "calculation": "typed_gross_yield",
        "requested_metric": "gross_yield",
        "information_source": "none", "evidence_sources": ["user_inputs"],
        "operands": [
            {"field": "purchase_price", "basis": f"AED {price:,}", "value": price},
            {"field": cadence, "basis": f"AED {rent:,}", "value": rent},
        ],
    })


def test_amount_only_quote_in_joint_yield_scenario():
    result = calculate("For a Dubai apartment priced at AED 1,250,000 with annual rent of AED 90,000, "
                       "calculate gross yield. What else is needed for net yield?")
    assert not result.issue
    assert all(term in result.answer for term in ("7.20%", "90,000", "1,250,000", "vacancy", "operating costs"))


def test_monthly_receipt_before_price():
    result = calculate("Monthly rent AED 4,500 with a purchase price of AED 800,000. Gross yield?",
                       800000, 4500, "monthly_rent")
    assert not result.issue and "6.75%" in result.answer


@pytest.mark.parametrize("question", [
    "Annual rent AED 1,250,000 with purchase price AED 90,000.",
    "Price AED 1,250,000 with monthly rent AED 90,000.",
    "Price USD 1,250,000 with annual rent AED 90,000.",
    "Price AED 1,250,000 with rent AED 90,000.",
    "Price AED 1,250,000 with annual rent AED 90,000, price AED 1,200,000.",
    "Price AED 1,250,000 with annual rent AED 90,000 or AED 100,000.",
    "Service charges AED 1,250,000 with annual rent AED 90,000.",
    "Price AED 1,250,000 with annual salary AED 90,000.",
])
def test_reject_unverified_joint_receipts(question):
    result = calculate(question)
    assert not result.answer and result.issue
