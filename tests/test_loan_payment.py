from app.answers.finance_calc import _loan_payment


def test_payment_and_total_interest_in_code():
    text = _loan_payment("Calculate the monthly payment and total interest on AED 1.2m over 25 years at 4.5%, monthly reducing balance.")
    assert "AED 6,669.99" in text and "AED 800,997.00" in text


def test_rate_reset_increase_matches_shown_payments():
    text = _loan_payment("My 1m loan resets from 4% to 6% with 20 years remaining. Estimate the monthly payment increase.")
    assert "AED 6,059.80" in text and "AED 7,164.31" in text and "AED 1,104.51 more" in text


def test_not_a_loan_question():
    assert _loan_payment("What monthly rent should I charge on a 2m flat at 6% yield?") is None
    assert _loan_payment("Interest-only loan of AED 1m at 5% for 10 years: monthly cost?") is None
