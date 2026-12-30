import asyncio

import pytest

import run
from app.answers.finance_calc import rental_return_scope, rental_return_scenario, unqualified_rental_amount
from app.answers.response_validation import deterministic_conflicts
from app.answers.turn_resolve import single_action_decision
from app.memory.conversation_memory import ConversationMemory


def operand(field, value, basis):
    return {"field": field, "value": value, "basis": basis}


def plan(**fields):
    return {"requested_action": "calculate", "route": "buyer_calculation",
            "information_source": "none", "task_relation": "new",
            "requested_metric": "rental_returns", "calculation": "rental_return_scenario", **fields}


BASE = ("I buy for AED 1.2 million, rent is AED 9,000 per month, annual maintenance is AED 12,000, "
        "and I expect two vacant months. What are my gross yield, NOI and net yield?")


def baseline():
    update = {}
    answer = rental_return_scenario(BASE, plan(), None, update=update)
    assert answer
    return answer, update


def test_monthly_rent_and_vacancy_use_separate_yield_bases():
    answer, update = baseline()
    assert "AED 78,000" in answer and "gross yield is 9.00%" in answer and "net yield is 6.50%" in answer
    assert update["strategy_inputs"]["annual_rent"] == "108000"
    assert update["scenario_results"]["collected_rent"] == "90000"


def test_followup_changes_both_operands_and_keeps_price_and_vacancy():
    _, previous = baseline()
    update = {}
    decision = plan(task_relation="continue", operands=[
        operand("rent_change_pct", -10, "rent falls by 10%"),
        operand("cost_change_pct", 25, "maintenance rises by 25%"),
    ])
    answer = rental_return_scenario(
        "What if rent falls by 10% and maintenance rises by 25%? Compare.", decision, previous, update=update)
    assert "| Gross yield | 9.00% | 8.10% |" in answer
    assert "| Net yield | 6.50% | 5.50% |" in answer
    assert "| NOI | AED 78,000 | AED 66,000 |" in answer
    assert update["strategy_inputs"]["purchase_price"] == "1200000.0"
    assert update["strategy_inputs"]["vacancy_months"] == "2"
    assert previous["strategy_inputs"]["annual_rent"] == "108000"
    prepared = {"response_judge_router": decision,
                "response_judge_evidence": {"financial_scenario": update}}
    assert not deterministic_conflicts(prepared, answer)
    assert deterministic_conflicts(prepared, answer.replace("| 9.00% | 8.10% |", "| 9.00% | 6.75% |"))


def test_invalid_or_absolute_percent_change_cannot_reuse_scenario_as_an_answer():
    _, previous = baseline()
    assert rental_return_scenario("Rent falls by 20%", plan(task_relation="continue", operands=[
        operand("rent_change_pct", 20, "rent falls by 20%")]), previous, update={}) is None
    assert rental_return_scenario("Rent changes to 20%", plan(task_relation="continue"), previous, update={}) is None
    assert rental_return_scenario("Rent falls by 20%", plan(), previous, update={}) is None


@pytest.mark.parametrize("edit", [
    ("AED 9,000 per month", "AED 9,000"),
    ("rent is AED", "actual collected rent is AED"),
    ("two vacant months", "thirteen vacant months"),
    ("annual maintenance is AED 12,000", "annual maintenance is AED 12,000 plus AED 1,500"),
    ("annual maintenance is AED 12,000", "annual maintenance is USD 12,000"),
])
def test_incomplete_or_conflicting_input_never_returns_verified_result(edit):
    assert rental_return_scenario(BASE.replace(*edit), plan(), None, update={}) is None


def test_single_quoted_action_cannot_erase_grounded_parent_rental_inputs():
    question = ("Purchase for AED 950,000, annual rent AED 85,000, annual operating costs AED 8,000 "
                "and one month of vacancy. Calculate my gross and net yields.")
    parent = plan(calculation="typed_noi", requested_metric="noi", operands=[
        operand("purchase_price", 950000, "purchase for aed 950,000"),
        operand("annual_rent", 85000, "annual rent aed 85,000"),
        operand("annual_operating_costs", 8000, "annual operating costs aed 8,000"),
        operand("vacancy_months", 1, "one month of vacancy"),
    ])
    child = {**parent, "operands": parent["operands"][:-1], "quote": "Calculate my gross and net yields."}
    merged = single_action_decision({**parent, "actions": [child]}, [child], question=question)
    executable = rental_return_scope(merged, None)
    memory = ConversationMemory()
    turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, executable))
    assert "8.95%" in turn["fast_answer"] and "7.36%" in turn["fast_answer"]
    assert turn["verified_calculation"]
    assert turn["advice_kind"] == "calc"
    assert memory.finance_scenario is None  # state commits only after finalization
    assert turn["_strategy_update"]["strategy_inputs"]["vacancy_months"] == "1"


def test_judge_conflict_detector_distinguishes_vacancy_adjusted_rent_and_gross_yield():
    answer, calculated = baseline()
    prepared = {"question": BASE, "response_judge_router": plan(),
                "response_judge_evidence": {"financial_scenario": calculated}}
    assert not deterministic_conflicts(prepared, answer)
    assert deterministic_conflicts(prepared, answer.replace("gross yield is 9.00%", "gross yield is 7.50%"))


def test_missing_rent_period_stays_a_clarification():
    from app.answers.response_validation import evaluation_payload, verified_template_verdict

    question = BASE.replace("AED 9,000 per month", "AED 9,000")
    turn = asyncio.run(run._execute_plan_action(
        question, {"conversation_memory": ConversationMemory()}, plan()))
    answer = turn["fast_answer"]
    payload = evaluation_payload(question, {}, turn, answer, "en")
    assert "Is the AED 9,000 rent monthly or annual?" in answer
    assert not turn.get("verified_calculation")
    assert verified_template_verdict(turn, answer, payload, None) == "VALID_LIMITATION"
    assert unqualified_rental_amount(BASE) is None


def test_planner_contract_accepts_financial_outputs_on_calculations_only():
    from app.answers.semantic_contract import plan_contract_issues

    decision = plan(requested_metrics=["noi", "gross_yield", "net_yield"])
    args = ({"calculate", "search"}, {"buyer_calculation"})
    assert not plan_contract_issues(BASE, decision, *args)
    assert "invalid_metric_ids" in plan_contract_issues(BASE, {**decision, "requested_action": "search"}, *args)
