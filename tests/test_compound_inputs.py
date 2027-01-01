"""Local deterministic and compound-executor regression coverage."""
import asyncio
from types import SimpleNamespace

import pytest

from app.answers.compound_inputs import supplied_scenario, covers_action, reuse_record_gap


def _strategy(name, **fields):
    return {"requested_action": "calculate", "calculation": name, "operands": [
        {"field": field, "value": value, "basis": basis} for field, (value, basis) in fields.items()]}


def test_recalculation_retries_only_if_figures_are_stale():
    from run import _repeats_previous_answer
    question = "Increase my deposit to 30 percent"
    text = "With your existing cash reserve and a deposit of 25%, the illustrative purchase price is AED 800,000."
    memory = SimpleNamespace(turns=[{"answer": text}], finance_scenario={
        "kind": "purchase_cash_scenario", "strategy_inputs": {"deposit_pct": "25"}})
    turn = {"fast_answer": text, "use_fast": True, "verified_calculation": True,
            "_strategy_update": {"kind": "purchase_cash_scenario", "strategy_inputs": {"deposit_pct": "30"}}}
    assert _repeats_previous_answer(question, turn, memory)
    turn["fast_answer"] = text.replace("25%", "30%").replace("800,000", "666,667")
    assert not _repeats_previous_answer(question, turn, memory)
    turn["verified_calculation"] = False
    assert _repeats_previous_answer(question, turn, memory)


def test_purchase_balance_to_mortgage_to_cash_flow_through_executor():
    import run
    import time
    memory = run.ConversationMemory(llm_client=None)
    def ask(q, **fields):
        plan = dict(_strategy("purchase_cash_scenario", **fields), route="buyer_calculation",
                    task_relation="continue" if memory.finance_scenario else "new")
        turn = asyncio.run(run._execute_plan_action(q, {"conversation_memory": memory}, plan))
        assert turn["verified_calculation"] and turn["action_status"] == "verified"
        turn["conversation_memory"] = memory
        run._finalize_acot_turn(turn, turn["fast_answer"], time.perf_counter(), defer_freshness=True)
        return turn["fast_answer"]
    ask("Should I put AED 600k down on a ready home or buy off-plan?", available_cash=(600000, "AED 600k"))
    ask("Reserve AED 100k and use a 25% deposit", reserve_aed=(100000, "AED 100k"), deposit_pct=(25, "25%"))
    answer = ask("Monthly payment at 4.5% interest over 25 years?",
                 mortgage_rate_pct=(4.5, "4.5% interest"), mortgage_years=(25, "25 years"))
    assert "AED 8,337.49" in answer and "AED 1,500,000" in answer
    assert "8,337.49" in answer.splitlines()[0] and "assuming you borrow" in answer
    answer = ask("AED 120,000 annual rent and AED 18,000 in annual operating expenses. Can rent cover it?",
                 annual_rent=(120000, "AED 120,000 annual rent"),
                 annual_expenses=(18000, "AED 18,000 in annual operating expenses"))
    assert "surplus" in answer and "AED 162.51" in answer and "AED 8,500" in answer
    assert "162.51" in answer.splitlines()[0] and "lost rent" in answer
    answer = ask("Reduce annual rent to AED 96k", annual_rent=(96000, "annual rent to AED 96k"))
    assert "shortfall" in answer and "AED 1,837.49" in answer
    assert "other income or savings" in answer and "surplus" not in answer
    assert memory.finance_scenario["scenario_results"]["monthly_cash_flow_aed"] == "-1837.49"
    answer = ask("Set the rate at 0%", mortgage_rate_pct=(0, "rate at 0%"))
    assert "AED 5,000" in answer and "AED 1,500" in answer
    assert "principal and interest" not in answer


def test_fresh_cash_allocation_to_emi_and_rent_keeps_verified_inputs():
    import time
    import run
    memory = run.ConversationMemory(llm_client=None)

    def ask(question, metric, **operands):
        plan = dict(_strategy("purchase_cash_scenario", **operands), route="buyer_calculation",
                    requested_metric=metric, task_relation="continue" if memory.finance_scenario else "new")
        turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, plan))
        assert turn and turn["verified_calculation"] and turn["action_status"] == "verified"
        turn["conversation_memory"] = memory
        run._finalize_acot_turn(turn, turn["fast_answer"], time.perf_counter(), defer_freshness=True)
        return turn["fast_answer"]

    answer = ask("I have AED 750,000 in cash. Keep AED 150,000 aside for emergencies and assume "
                 "a 30% down payment. What property price can I afford?", "affordable_purchase_price",
                 available_cash=(750000, "AED 750,000 in cash"),
                 reserve_aed=(150000, "AED 150,000 aside for emergencies"), deposit_pct=(30, "30% down payment"))
    assert "AED 2,000,000" in answer and "AED 600,000" in answer
    assert memory.finance_scenario["scenario_results"]["remaining_balance_aed"] == "1400000"
    # The captured continuation had no operands, despite explicit rate and term.
    answer = ask("If I finance the remaining amount at 4.25% annual interest for 20 years, "
                 "what will my monthly EMI be?", "monthly_emi")
    assert "AED 8,669.28" in answer
    answer = ask("Suppose the annual rent is AED 135,000 and annual operating expenses are AED 22,000. "
                 "Will the rent cover my EMI? Explain my monthly cash flow.", "monthly_cash_flow_after_emi",
                 annual_rent=(135000, "annual rent is AED 135,000"),
                 annual_expenses=(22000, "annual operating expenses are AED 22,000"))
    assert "surplus" in answer and "AED 747.39" in answer
    assert memory.finance_scenario["strategy_inputs"] == {
        "available_cash": "750000", "reserve_aed": "150000", "deposit_pct": "30",
        "mortgage_rate_pct": "4.25", "mortgage_years": "20", "annual_rent": "135000",
        "annual_expenses": "22000"}


def test_fresh_cash_percentage_reserve_and_unrelated_prior_scenario():
    from app.answers.finance_calc import strategy_comparison
    previous = {"kind": "purchase_cash_scenario", "strategy_inputs": {
        "available_cash": "900000", "reserve_aed": "80000", "mortgage_years": "25"}}
    plan = dict(_strategy(previous["kind"], available_cash=(500000, "AED 500k"),
                          reserve_pct=(10, "10%"), deposit_pct=(25, "25%")), task_relation="new")
    update = {}
    q = "With AED 500k savings, reserve 10% and put down 25%. What price can I afford?"
    assert "1,800,000" in strategy_comparison(q, plan, previous, update=update)
    assert update["strategy_inputs"] == {"available_cash": "500000", "reserve_pct": "10", "deposit_pct": "25"}
    swapped = _strategy(previous["kind"], available_cash=(500000, "AED 500k"),
                        deposit_pct=(10, "10%"), reserve_pct=(25, "25%"))
    assert strategy_comparison(q, swapped) is None


@pytest.mark.parametrize("text, fields", [
    ("reserve AED 40k and keep 10% aside", dict(reserve_aed=(40000, "AED 40k"), reserve_pct=(10, "10%"))),
    ("reserve AED 500k", dict(reserve_aed=(500000, "AED 500k"))),
    ("transfer fees of 4%", dict(deposit_pct=(4, "4%"))),
    ("deposit of 100%", dict(deposit_pct=(100, "100%"))),
    ("deposit of -20%", dict(deposit_pct=(20, "20%"))),
    ("deposit 25% plus another AED 15k", dict(deposit_pct=(25, "25%"))),
    ("reserve AED 50k", dict(reserve_aed=(5000, "AED 50k"))),
])
def test_new_cash_scenario_rejects_conflicting_or_unconfirmed_allocation(text, fields):
    from app.answers.finance_calc import strategy_comparison
    plan = _strategy("purchase_cash_scenario", available_cash=(500000, "AED 500k"), **fields)
    update = {}
    assert strategy_comparison("Cash AED 500k, " + text, plan, update=update) is None
    assert not update


def test_missing_mortgage_operands_need_a_single_unambiguous_loan():
    from app.answers.finance_calc import strategy_comparison
    family = "purchase_cash_scenario"
    previous = {"kind": family, "strategy_inputs": {
        "available_cash": "500000", "reserve_pct": "10", "deposit_pct": "25"}}
    plan = dict(_strategy(family), task_relation="continue", requested_metric="monthly_emi")
    question = "Monthly EMI on the balance for 15 years at an annual interest rate of 5%?"
    update = {}
    assert "1,350,000" in strategy_comparison(question, plan, previous, update=update)
    assert update["strategy_inputs"]["mortgage_years"] == "15"
    partial = dict(plan, operands=[{"field": "mortgage_years", "basis": "15 years", "value": 15}])
    assert strategy_comparison(question, partial, previous) == strategy_comparison(question, plan, previous)
    partial["operands"][0]["value"] = 30
    assert strategy_comparison(question, partial, previous) is None
    assert strategy_comparison(question, dict(plan, task_relation="new"), previous) is None
    assert strategy_comparison(question, plan, None) is None
    for q in ("Mortgage over 20 years at 3% or 4% interest?",
              "EMI at 5% monthly interest over 20 years?", "5% annual rent over 20 years?",
              "EMI for a new AED 900k loan at 4% interest over 20 years?",
              "EMI at 4% interest over 25 years with a rate reset?",
              "At 4% interest, EMI over 15 years versus 20 years?",
              "Monthly EMI for a deposit of 5% over 20 years?",
              "EMI with a rental rate of 5% over 20 years?",
              "EMI at 4% interest over 20 years, interest-only?"):
        staged = {}
        assert strategy_comparison(q, plan, previous, update=staged) is None
        assert not staged


def test_conditional_financing_needs_verified_roles_units_and_scope():
    from app.answers.finance_calc import strategy_comparison
    kind = "purchase_cash_scenario"
    def edit(**fields):
        return dict(_strategy(kind, **fields), task_relation="continue")
    state = {"kind": kind, "strategy_inputs": {"available_cash": "450000"}}
    plan = edit(mortgage_rate_pct=(5, "5% interest"), mortgage_years=(20, "20 years"))
    q = "5% interest over 20 years"
    assert strategy_comparison(q, plan, state) is None
    state["strategy_inputs"].update(deposit_pct="30", reserve_pct="10")
    assert strategy_comparison(q, plan, None) is None
    assert strategy_comparison(q, dict(plan, task_relation="new"), state) is None
    assert strategy_comparison(q + " interest-only", plan, state) is None
    assert strategy_comparison(q + " loan of AED 900k", plan, state) is None
    saved = {}
    assert "AED 945,000" in strategy_comparison(q, plan, state, update=saved)
    for rent, costs in [("AED 9000 monthly rent", "AED 5000 annual costs"),
                        ("AED 9000 annual expenses", "AED 5000 annual rent")]:
        flow = edit(annual_rent=(9000, rent), annual_expenses=(5000, costs))
        assert strategy_comparison(f"{rent} and {costs}", flow, saved) is None
    assert strategy_comparison("Annual rent AED 9000", edit(annual_rent=(9000, "Annual rent AED 9000")), saved) is None


def test_handover_missing_inputs_readback_and_signed_edit():
    from app.answers.finance_calc import handover_scope, strategy_comparison
    plan = dict(requested_action="calculate", calculation="handover_break_even", route="buyer_calculation",
                task_relation="new", operands=[])
    q = "Off-plan home for AED 1.35m against a completed home costing AED 1,650,000, with delivery in two years."
    state = {}
    assert "150,000" in strategy_comparison(q, handover_scope(q, plan, None), update=state)
    assert not plan["operands"]
    assert state["strategy_inputs"] == {"ready_price": "1650000", "alternative_price": "1350000", "wait_years": "2"}
    recall = dict(plan, task_relation="continue", result_mode="reuse", evidence_sources=["conversation"])
    assert "150,000" in strategy_comparison("What was the annual threshold?", recall, state)
    for text in ("How about six months earlier?", "What about 3 years?", "What about AED 750k?"):
        assert strategy_comparison(text, recall, state) is None
    edit = dict(plan, task_relation="continue", operands=[
        {"field": "add_wait_months", "value": -4, "basis": "four months"}])
    new = {}
    earlier = "Handover four months earlier."
    assert "180,000" in strategy_comparison(earlier, handover_scope(earlier, edit, state), state, update=new)
    assert new["strategy_inputs"]["wait_months"] == "20"
    assert edit["operands"][0]["value"] == -4
    later = "Handover four months later."
    assert strategy_comparison(later, handover_scope(later, edit, state), state) is None


def test_handover_omissions_require_unique_prices_roles_and_period():
    from app.answers.finance_calc import handover_scope, strategy_comparison
    plan = dict(requested_action="calculate", calculation=None, route="delegate", task_relation="new",
                requested_metric="break_even_rental_income", operands=[])
    q = "Ready apartment costing AED 2 million with an off-plan apartment costing AED 1.7 million, handed over in 30 months."
    resolved = handover_scope(q, plan, None)
    assert resolved["calculation"] == "handover_break_even" and not plan["calculation"]
    assert "120,000" in strategy_comparison(q, resolved)
    for fields in (dict(requested_metric="gross_yield"), dict(requested_action="search"),
                   dict(calculation="purchase_cash_scenario"), dict(evidence_sources=["sales"]),
                   dict(task_relation="continue"), dict(actions=[{"requested_action": "calculate"}])):
        other = dict(plan, **fields)
        assert handover_scope(q, other, None) is other
    for bad in (q.replace("off-plan", "ready"), q.replace("handed over", "mortgage ends"),
                q.replace("costing", "deposit of"), q + " Or 36 months?",
                q + " Include AED 5000 costs.", q.replace("2 million", "2,00,0")):
        staged = {}
        assert handover_scope(bad, plan, None) is plan
        assert strategy_comparison(bad, plan, update=staged) is None
        assert not staged
    conflict = dict(plan, operands=[dict(field="ready_price", value=2100000, basis="Ready apartment costing AED 2 million")])
    assert handover_scope(q, conflict, None) is conflict


def test_handover_scope_checks_direction_against_original_quote():
    from app.answers.finance_calc import handover_scope, strategy_comparison
    state = dict(kind="handover_break_even", strategy_inputs={
        "ready_price": "1850000", "alternative_price": "1550000", "wait_months": "30"})
    for quote, question in [("6 महीने पहले", "अगर हैंडओवर 6 महीने पहले हो तो क्या होगा?"),
                            ("six months earlier", "What if it is handed over six months earlier?")]:
        plan = dict(requested_action="calculate", route="buyer_calculation", calculation=state["kind"],
                    task_relation="continue", operands=[dict(field="add_wait_months", value=6, basis=quote)])
        fixed = handover_scope(question, plan, state)
        assert fixed["operands"][0]["field"] == "subtract_wait_months"
        assert plan["operands"][0]["field"] == "add_wait_months"
        assert "150,000" in strategy_comparison(question, fixed, state)
        assert handover_scope(question, plan, None) is plan
        assert handover_scope(question + " Or eight months later?", plan, state) is plan
        assert handover_scope(question.replace(quote, "not " + quote), plan, state) is plan


def test_handover_revisions_preserve_prices_and_rebase_across_languages():
    from copy import deepcopy
    from app.answers.finance_calc import strategy_comparison
    kind = "handover_break_even"
    state = dict(kind=kind, strategy_inputs={"ready_price": "1850000", "alternative_price": "1550000",
                                             "wait_months": "24"})
    for text, basis, change, amount, total in [
        ("Agar 6 months aur delay ho, kitna rent?", "6 months aur delay", "add_wait_months", 6, 30),
        ("Allow for six additional months.", "six additional months", "add_wait_months", 6, 36),
        ("अगर हैंडओवर ४ महीने पहले हो?", "४ महीने पहले", "subtract_wait_months", 4, 32),
        ("What about a 4-month delay?", "4-month", "add_wait_months", 4, 36),
        ("Handover 6 mahine pehle ho toh?", "6 mahine", "subtract_wait_months", 6, 30),
        ("अगर ६ महीने की देरी हो?", "६ महीने", "add_wait_months", 6, 36),
        ("Change the total to 20 months.", "20 months", "wait_months", 20, 20),
    ]:
        plan = dict(_strategy(kind, **{change: (amount, basis)}), task_relation="continue")
        before = deepcopy(state)
        new = {}
        reply = strategy_comparison(text, plan, state, update=new)
        assert state == before
        assert reply and f"{total} months" in reply
        assert new["strategy_inputs"] == {**state["strategy_inputs"], "wait_months": str(total)}
        assert float(new["scenario_results"]["annual_net_rent_threshold_aed"]) == pytest.approx(3600000 / total)
        state = new


@pytest.mark.parametrize("text,field,basis", [
    ("6 months aur delay", "wait_months", "6 months"),
    ("6 mahine pehle", "add_wait_months", "6 mahine"),
    ("Not a 6-month delay", "add_wait_months", "6-month delay"),
    ("6 more months earlier", "add_wait_months", "6 more months earlier"),
    ("6 additional years", "add_wait_months", "6 additional years"),
    ("6 months or 10 months later", "add_wait_months", "6 months"),
    ("6 additional months", "subtract_wait_months", "6 additional months"),
    ("6 months", "add_wait_months", "6 months"),
    ("6 months earlier", "subtract_wait_months", "6 months earlier"),
])
def test_uncertain_handover_edit_cannot_overwrite_verified_scenario(text, field, basis):
    from app.answers.finance_calc import strategy_comparison
    kind = "handover_break_even"
    state = dict(kind=kind, strategy_inputs={"ready_price": "1850000", "alternative_price": "1550000",
                                             "wait_months": "6"})
    update = {}
    plan = dict(_strategy(kind, **{field: (6, basis)}), task_relation="continue")
    assert strategy_comparison(text, plan, state, update=update) is None
    assert not update and state["strategy_inputs"]["wait_months"] == "6"


def test_duration_changes_rebase_after_each_accepted_turn():
    from app.answers.finance_calc import strategy_comparison
    kind = "handover_break_even"
    q = "Ready apartment AED 1.9m versus off-plan AED 1.55m with handover in three years"
    original = _strategy(kind, ready_price=(1900000, "Ready apartment AED 1.9m"),
                         alternative_price=(1550000, "off-plan AED 1.55m"), wait_years=(3, "three years"))
    state = {}
    assert "116,666.67" in strategy_comparison(q, original, update=state)
    for field, value, phrase, total in [
        ("add_wait_months", 18, "another 18 months", 54),
        ("subtract_wait_years", 1, "one year earlier", 42),
        ("wait_months", 24, "24 months", 24),
        ("add_wait_years", 1.5, "1.5 years later", 42),
    ]:
        edit = dict(_strategy(kind, **{field: (value, phrase)}), task_relation="continue")
        next_state = {}
        reply = strategy_comparison("What if handover is " + phrase, edit, state, update=next_state)
        assert f"{total} months" in reply
        if total == 54:
            assert "77,777.78" in reply and "6,481.48" in reply
        assert "wait_years" not in next_state["strategy_inputs"]
        state = next_state
    for field, phrase, value in [("add_wait_months", "two months earlier", 2),
                                 ("wait_months", "another two months", 2),
                                 ("subtract_wait_months", "42 months earlier", 42),
                                 ("add_wait_months", "another 2 years", 2)]:
        edit = dict(_strategy(kind, **{field: (value, phrase)}), task_relation="continue")
        assert strategy_comparison(phrase, edit, state) is None
    edit = dict(_strategy(kind, add_wait_months=(6, "six months later")), task_relation="continue")
    assert strategy_comparison("six months later", edit, {"kind": kind, "strategy_inputs": {
        "ready_price": "900000", "alternative_price": "800000"}}) is None


def test_vacancy_uses_prior_project_evidence_and_refreshes_after_budget_change(monkeypatch):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    caps = []
    def pool(filters, **kwargs):
        caps.append(filters["max_price"])
        beds = filters["bedrooms"]
        return [dict(name=f"Example {beds}", location_key=str(beds), price=filters["max_price"],
                     median_rent_aed=39169.5 if not beds else 57000, sales_count=4, rent_contracts=5)]
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", pool)
    kind = "portfolio_split"
    state = {}
    original = _strategy(kind, total_budget=(1800000, "AED 1.8m"), unit_count=(2, "two studios"))
    strategy_comparison("AED 1.8m for two studios or a one-bedroom?", original, update=state)
    edit = dict(_strategy(kind, vacancy_months=(2, "two months")), task_relation="continue")
    updated = {}
    answer = strategy_comparison("Both vacant for two months per year", edit, state, update=updated)
    assert "65,282.50" in answer and "47,500" in answer and "17,782.50" in answer
    assert "17,782.50" in answer.splitlines()[0] and "after vacancy" in answer
    assert caps == [900000, 1800000]
    change = dict(_strategy(kind, total_budget=(2200000, "AED 2.2m")), task_relation="continue")
    assert "10 months" in strategy_comparison("Use AED 2.2m", change, updated)
    assert caps[-2:] == [1100000, 2200000]
    for n in (0, 12, 13):
        plan = dict(_strategy(kind, vacancy_months=(n, f"{n} months")), task_relation="continue")
        result = strategy_comparison(f"Vacant for {n} months", plan, updated)
        assert bool(result) == (n <= 12)
        if n == 12:
            assert "same rent" in result


def test_financial_results_survive_review_but_not_a_new_search():
    import time
    import run
    from app.answers.finance_calc import strategy_comparison
    state = {}
    plan = _strategy("purchase_cash_scenario", available_cash=(600000, "AED 600k"))
    answer = strategy_comparison("I have AED 600k", plan, update=state)
    assert state["scenario_results"]["assumed_deposit_pct"] == "20"
    edit = dict(_strategy("purchase_cash_scenario", reserve_aed=(100000, "AED 100k"),
                          deposit_pct=(25, "25%")), task_relation="continue")
    saved = {}
    answer = strategy_comparison("Reserve AED 100k and pay 25%", edit, state, update=saved)
    assert saved["scenario_results"] == {
        "reserve_aed": "100000", "initial_payment_aed": "500000",
        "illustrative_price_aed": "2000000", "remaining_balance_aed": "1500000"}
    memory = SimpleNamespace(update=lambda **kwargs: None, finance_scenario=None)
    def finish(text, **extra):
        turn = run._fast_answer("Question", text)
        turn.update(conversation_memory=memory, **extra)
        run._finalize_acot_turn(turn, text, time.perf_counter(), defer_freshness=True)
    finish(answer, _strategy_update=saved)
    review = dict(task_relation="review", route="guidance", information_source="conversation")
    finish("Here is the explanation", _keep_strategy=run._continues_financial_context(review, memory.finance_scenario))
    assert memory.finance_scenario == saved
    assert not run._continues_financial_context(dict(review, task_relation="new"), saved)
    assert not run._continues_financial_context(dict(review, project="Another project"), saved)
    assert not run._continues_financial_context(dict(edit, route="buyer_calculation", calculation="portfolio_split"), saved)
    finish("A new search", _keep_strategy=run._continues_financial_context(
        dict(task_relation="switch", requested_action="search"), saved))
    assert memory.finance_scenario is None


def test_invalid_cash_edit_does_not_stage_an_update():
    from app.answers.finance_calc import strategy_comparison
    previous = {"kind": "purchase_cash_scenario", "strategy_inputs": {"available_cash": "300000"}}
    update = {}
    edit = dict(_strategy(previous["kind"], reserve_aed=(350000, "AED 350k")), task_relation="continue")
    assert strategy_comparison("Reserve AED 350k", edit, previous, update=update) is None
    assert not update


def test_handover_edits_keep_prices_then_change_only_one_price():
    from app.answers.finance_calc import strategy_comparison
    family = "handover_break_even"
    original, updated, final = {}, {}, {}
    plan = _strategy(family, ready_price=(1800000, "ready AED 1.8M"),
                     alternative_price=(1450000, "off-plan AED 1.45M"))
    assert strategy_comparison("ready AED 1.8M or off-plan AED 1.45M?", plan, update=original)
    wait = dict(_strategy(family, wait_months=(42, "42 months")), task_relation="continue")
    assert "100,000 per year" in strategy_comparison("Assume 42 months", wait, original, update=updated)
    price = dict(_strategy(family, alternative_price=(1520000, "off-plan to AED 1.52M")), task_relation="continue")
    result = strategy_comparison("Switch off-plan to AED 1.52M", price, updated, update=final)
    assert "80,000 per year" in result and "42 months" in result
    assert "wait_months" not in original["strategy_inputs"]
    assert updated["strategy_inputs"]["alternative_price"] == "1450000"
    assert final["strategy_inputs"]["ready_price"] == "1800000"
    assert final["scenario_results"]["annual_net_rent_threshold_aed"] == "80000"
    assert updated["scenario_results"]["annual_net_rent_threshold_aed"] == "100000"
    assert strategy_comparison("Assume 42 years", wait, original) is None
    assert strategy_comparison("Assume 42 months", wait) is None
    assert strategy_comparison("Assume 42 months", {**wait, "task_relation": "new"}, original) is None


def test_cash_edits_retain_explicit_reserve_and_do_not_contaminate_other_tasks():
    from app.answers.finance_calc import strategy_comparison
    family = "purchase_cash_scenario"
    previous = {"kind": family, "strategy_inputs": {"available_cash": "420000"}}
    changed, latest = {}, {}
    edit = dict(_strategy(family, deposit_pct=(25, "25%"), reserve_aed=(70000, "AED 70k")), task_relation="continue")
    result = strategy_comparison("25% deposit, keep AED 70k aside", edit, previous, update=changed)
    assert "1,400,000" in result and "1,050,000" in result
    cash = dict(_strategy(family, available_cash=(520000, "AED 520k")), task_relation="continue")
    result = strategy_comparison("Use AED 520k cash", cash, changed, update=latest)
    assert "1,800,000" in result and "1,350,000" in result
    switch = dict(_strategy(family, reserve_pct=(10, "10%")), task_relation="continue")
    assert "1,872,000" in strategy_comparison("Reserve 10%", switch, latest)
    assert strategy_comparison("Reserve 10%", switch, {"kind": "net_yield"}) is None
    assert strategy_comparison("Reserve 10% plus 3% fees", switch, latest) is None
    invalid = dict(_strategy(family, deposit_pct=(105, "105%")), task_relation="continue")
    assert strategy_comparison("105%", invalid, latest) is None


@pytest.mark.parametrize("question,operation,expected", [
    ("Increase my budget by AED 400k", "increase", 2600000),
    ("Another AED 400k for the same options", None, 2600000),
    ("What if I reduce the budget by AED 400k?", "decrease", 1800000),
    ("I have AED 400k less", None, 1800000),
    ("Lower the total to AED 400k", "set", 400000),
    ("Set it at AED 400k", None, 400000),
    ("Raise it to AED 400k", "increase", None),
    ("Cut it by AED 400k", "increase", None),
    ("Add AED 400k", "set", None),
])
def test_portfolio_budget_edit_preserves_options_and_vacancy(monkeypatch, question, operation, expected):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    calls = []
    def pool(filters, **kw):
        calls.append((filters["bedrooms"], filters["max_price"]))
        return []
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", pool)
    previous = dict(kind="portfolio_split", strategy_inputs=dict(total_budget="2200000", unit_count="2", vacancy_months="3"),
                    portfolio_options={"unit_count": dict(property_type="apartment", beds=0),
                                       "alternative_count": dict(property_type="apartment", beds=3)})
    plan = dict(_strategy("portfolio_split", total_budget=(400000, "AED 400k")),
                task_relation="continue", budget_op=operation)
    updated = {}
    answer = strategy_comparison(question, plan, previous, update=updated)
    if expected is None:
        assert answer is None and not calls and not updated
    else:
        assert calls == [(0, expected // 2), (3, expected)]
        assert updated["strategy_inputs"] == {**previous["strategy_inputs"], "total_budget": str(expected)}
        assert updated["portfolio_options"] == previous["portfolio_options"]
    assert previous["strategy_inputs"]["total_budget"] == "2200000"


def test_portfolio_scope_is_a_location_not_an_area_comparison():
    from app.answers.turn_resolve import _normalize_portfolio_target, single_action_decision
    question = "In Dubai, with AED 4m, compare 3 studios against a 3-bedroom townhouse for income and risk."
    plan = dict(_strategy(None, total_budget=(4000000, "AED 4m"), unit_count=(3, "3 studios"),
                         alternative_count=(1, "a 3-bedroom townhouse")),
                requested_action="area_comparison", route="delegate", subject="area", place="Dubai",
                task_relation="new", requested_metric="investment_performance",
                entities=[dict(kind="area", name="Dubai")],
                constraints=[dict(field="bedrooms", operation="set", value="3")])
    result = _normalize_portfolio_target(question, plan)
    assert (result["requested_action"], result["route"], result["calculation"]) == (
        "calculate", "buyer_calculation", "portfolio_split")
    assert result["operands"] == plan["operands"] and result["constraints"] == plan["constraints"]
    action = {**plan, "quote": question}
    wrapped = {**plan, "actions": [action]}
    assert single_action_decision(wrapped, [action], question=question)["calculation"] == "portfolio_split"
    for override in (
        dict(entities=[dict(kind="area", name="Mudon"), dict(kind="area", name="JVT")]),
        dict(place="Dubai Marina"), dict(project="Example"), dict(year=2025),
        dict(constraints=[dict(field="bedrooms", operation="set", value="4")]),
        dict(secondary_actions=["sales_list"]), dict(actions=[{"requested_action": "area_comparison"}]),
        dict(task_relation="review"), dict(operands=plan["operands"][:2]),
    ):
        other = {**plan, **override}
        assert _normalize_portfolio_target(question, other) is other
    assert _normalize_portfolio_target(question.replace("3 studios", "4 studios"), plan) is plan


def test_portfolio_budget_proof_uses_last_accepted_total_and_checked_delta(monkeypatch):
    from app.answers import intent_turns, response_validation
    from app.answers.finance_calc import strategy_comparison
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", lambda *a, **kw: [])
    state = dict(kind="portfolio_split", strategy_inputs=dict(total_budget="4200000", unit_count="3"))
    plan = dict(_strategy("portfolio_split", total_budget=(300000, "AED 300k")),
                task_relation="continue", budget_op="decrease")
    answer = strategy_comparison("Reduce it by AED 300k", plan, state)
    assert "AED 4,200,000 − AED 300,000 = **AED 3,900,000**" in answer
    prepared = {"response_judge_evidence": {"verified_calculation": answer}}
    valid = "From AED 4.2m subtract AED 300k to get AED 3.9m."
    assert not response_validation.deterministic_conflicts(prepared, valid, requirements=[])
    for changed in ("AED 3.7m", "AED 301k", "12%"):
        assert response_validation.deterministic_conflicts(prepared, valid + " " + changed, requirements=[])


def test_complete_portfolio_switch_drops_stale_vacancy_but_refinements_keep_it(monkeypatch):
    from app.answers import intent_turns
    from app.answers.finance_calc import portfolio_scope, strategy_comparison
    old = dict(kind="portfolio_split", strategy_inputs=dict(total_budget="2000000", unit_count="2",
                                                            alternative_count="1", vacancy_months="4"),
               portfolio_options=dict(unit_count=dict(property_type="apartment", beds=0),
                                      alternative_count=dict(property_type="apartment", beds=1)))
    q = "Compare a three-bedroom townhouse with two 1BR flats on AED 5m."
    plan = dict(_strategy("portfolio_split", total_budget=(5000000, "AED 5m"), unit_count=(2, "two 1BR flats"),
                         alternative_count=(1, "a three-bedroom townhouse")), task_relation="continue", budget_op="set")
    calls = []
    def pool(filters, **kw):
        calls.append((filters["property_type"], filters["max_price"]))
        return [dict(name="Example", location_key=str(len(calls)), price=filters["max_price"],
                     median_rent_aed=85000, sales_count=8, rent_contracts=9)]
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", pool)
    fresh = portfolio_scope(q, plan, old)
    assert fresh["task_relation"] == "new" and plan["task_relation"] == "continue"
    saved = {}
    answer = strategy_comparison(q, fresh, old, update=saved)
    assert calls == [("townhouse", 5000000), ("apartment", 2500000)]
    assert "vacancy_months" not in saved["strategy_inputs"] and "85,000 more" in answer
    assert portfolio_scope(q, plan, saved) is plan
    keep = portfolio_scope(q, dict(plan, scope="continue"), old)
    carried = {}
    answer = strategy_comparison(q, keep, old, update=carried)
    assert carried["strategy_inputs"]["vacancy_months"] == "4"
    assert "8/12" in answer and "AED 2,500,000 per home" in answer
    edit = dict(_strategy("portfolio_split", total_budget=(3500000, "AED 3.5m")), task_relation="continue")
    assert portfolio_scope("Change to AED 3.5m", edit, old) is edit


def test_portfolio_rejects_unfunded_changes():
    from app.answers.finance_calc import strategy_comparison
    edit = dict(_strategy("portfolio_split", total_budget=(900000, "AED 900k")),
                task_relation="continue", budget_op="decrease")
    for previous in (None, dict(kind="portfolio_split", strategy_inputs=dict(total_budget="900000", unit_count="2"))):
        assert strategy_comparison("Reduce the budget by AED 900k", edit, previous) is None


def test_portfolio_edit_does_not_reuse_old_cap_or_project_rows(monkeypatch):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    previous = {"kind": "portfolio_split", "strategy_inputs": {"total_budget": "2500000", "unit_count": "3"}}
    caps = []
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool",
                        lambda filters, **kwargs: caps.append(filters["max_price"]) or [])
    edit = dict(_strategy("portfolio_split", total_budget=(2100000, "AED 2.1m")), task_relation="continue")
    updated = {}
    assert "700,000" in strategy_comparison("Change to AED 2.1m", edit, previous, update=updated)
    assert updated["scenario_results"] == {"equal_split_cap_aed": "700000"}
    assert caps == [700000, 2100000]


@pytest.mark.parametrize("price, expected", [(1700000, "AED 150,000"), (1400000, "equal"), (1300000, "less")])
def test_ready_cost_threshold_uses_roles_not_order(price, expected):
    from app.answers.finance_calc import strategy_comparison
    q = f"Off-plan at AED 1.4m versus a completed apartment priced at AED {price:,}?"
    plan = _strategy("handover_break_even", alternative_price=(1400000, "Off-plan at AED 1.4m"),
                     ready_price=(price, f"completed apartment priced at AED {price:,}"))
    assert expected in strategy_comparison(q, plan)
    assert strategy_comparison(q + " Include a 4% mortgage", plan) is None
    plan["operands"][0]["field"], plan["operands"][1]["field"] = "ready_price", "alternative_price"
    assert strategy_comparison(q, plan) is None


def test_price_first_clauses_require_separate_grounded_roles():
    from app.answers.finance_calc import strategy_comparison
    q = "AED 960k for a completed home vs AED 840k for one under construction?"
    plan = _strategy("handover_break_even", ready_price=(960000, "completed home AED 960k"),
                     alternative_price=(840000, "under construction AED 840k"))
    assert "AED 60,000 a year" in strategy_comparison(q, plan)
    assert strategy_comparison(q.replace("960k", "970k"), plan) is None
    assert strategy_comparison(q.replace("under construction", "completed"), plan) is None


def test_deposit_scenario_distinguishes_reserve_and_financing():
    from app.answers.finance_calc import strategy_comparison
    q = "I have AED 375k cash for a deposit versus staged payments"
    plan = _strategy("purchase_cash_scenario", available_cash=(375000, "AED 375k"))
    result = strategy_comparison(q, plan)
    assert all(s in result for s in ("Illustration only", "75,000", "300,000", "1,500,000", "1,200,000"))
    assert strategy_comparison(q, {**plan, "task_relation": "continue"}) is None
    plan["operands"][0]["value"] = 375
    assert strategy_comparison(q, plan) is None


@pytest.mark.parametrize("first,n,second,m,expected", [
    ("two studios", 2, "one spacious two-bedroom apartment", 1, [("apartment", 0), ("apartment", 2)]),
    ("a four-bedroom villa", 1, "3 two-bed townhouses", 3, [("villa", 4), ("townhouse", 2)]),
    ("three 1BR flats", 3, "two 3-bedroom villas", 2, [("apartment", 1), ("villa", 3)]),
])
def test_portfolio_binds_each_home_and_reuses_it_for_vacancy(monkeypatch, first, n, second, m, expected):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    calls = []
    def pool(filters, **kwargs):
        calls.append((filters["property_type"], filters["bedrooms"]))
        assert filters["match_rental_type"]
        assert filters["max_price"] == 6000000 // (n if len(calls) == 1 else m)
        return [dict(name="Example", location_key=str(len(calls)), price=filters["max_price"],
                     median_rent_aed=60000, sales_count=10, rent_contracts=8)]
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", pool)
    state = {}
    plan = _strategy("portfolio_split", total_budget=(6000000, "AED 6m"),
                     unit_count=(n, first), alternative_count=(m, second))
    result = strategy_comparison(f"With AED 6m, compare {first} versus {second}", plan, update=state)
    assert calls == expected and f"{abs(n-m)*60000:,} more" in result.splitlines()[0]
    edit = dict(_strategy("portfolio_split", vacancy_months=(3, "3 months")), task_relation="continue")
    result = strategy_comparison("Both vacant for 3 months", edit, state)
    assert calls == expected and f"{abs(n-m)*45000:,} more" in result.splitlines()[0]
    assert str(expected[int(n < m)][0]) in result.splitlines()[0] or "studios" in result.splitlines()[0]
    plan["operands"][-1]["value"] = m + 1
    assert strategy_comparison(f"With AED 6m, compare {first} versus {second}", plan) is None


def test_portfolio_legacy_plan_preserves_second_bedroom_count(monkeypatch):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    calls = []
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool",
                        lambda f, **kw: calls.append(f["bedrooms"]) or [])
    plan = _strategy("portfolio_split", total_budget=(2400000, "AED 2.4m"), unit_count=(2, "two studios"))
    result = strategy_comparison("AED 2.4m for two studios or a spacious 3BR apartment?", plan)
    assert calls == [0, 3] and "3-bedroom apartment" in result
    calls.clear()
    assert strategy_comparison("AED 2.4m for two studios or 1 2BR?", plan)
    assert calls == [0, 2]


def test_portfolio_never_defaults_unbound_bedroom_evidence():
    from app.answers.finance_calc import strategy_comparison
    plan = _strategy("portfolio_split", total_budget=(2400000, "AED 2.4m"),
                     unit_count=(2, "two studios"), alternative_count=(1, "one spacious"))
    assert strategy_comparison("AED 2.4m for two studios or one spacious three-bedroom apartment?", plan) is None


def test_portfolio_rental_scope_is_opt_in_and_preserves_studio(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    queries = []
    monkeypatch.setattr(catalog, "fetch", lambda sql, params: queries.append((sql, params)) or [])
    rows = [dict(id="example", price=800000)]
    catalog._add_rent_yield(rows, bedrooms=0)
    catalog._add_rent_yield(rows, bedrooms=0, property_type="apartment")
    catalog._add_rent_yield(rows, bedrooms=3, property_type="townhouse")
    rent_queries = [q for q in queries if "from propai_rents" in q[0]]
    sale_queries = [q for q in queries if "from propai_sales" in q[0]]
    assert rent_queries[0][1] == (["example"], 0) and "btrim(property_type)" not in rent_queries[0][0]
    assert rent_queries[1][1] == (["example"], "apartment", 0) and "btrim(property_type)" in rent_queries[1][0]
    assert rent_queries[2][1] == (["example"], "townhouse", 3) and "townhouse.location_key" in rent_queries[2][0]
    assert all("rent_psf" in q[0] or "price_psf" in q[0] for q in rent_queries + sale_queries)
    assert all("development_status = 'Existing'" in q[0] for q in sale_queries)


def test_parallel_portfolio_preserves_order_evidence_and_session_context(monkeypatch):
    from contextvars import ContextVar
    from threading import Event, get_ident
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    from app.database import postgres
    from app.retrieval.evidence_capture import capture_evidence, record_evidence

    session = ContextVar("test_session")
    session.set("buyer-one")
    parent = get_ident()
    second = Event()
    stats = dict(pool_max=3, pool_available=1, pool_size=1, requests_waiting=0)
    monkeypatch.setattr(postgres, "_pool", SimpleNamespace(get_stats=lambda: stats))

    def fetch(filters, **kwargs):
        assert session.get() == "buyer-one"
        beds = filters["bedrooms"]
        if stats["requests_waiting"] or stats["pool_max"] == 1:
            assert get_ident() == parent
        elif beds == 0:
            assert second.wait(3), "The second independent read never started"
        record_evidence("cohort", {"beds": beds})
        if beds:
            second.set()
        return [dict(name=f"Home {beds}", location_key=str(beds), price=filters["max_price"],
                     median_rent_aed=60000, sales_count=12, rent_contracts=7)]

    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", fetch)
    plan = _strategy("portfolio_split", total_budget=(2400000, "AED 2.4m"), unit_count=(2, "two studios"))
    def compare():
        update = {}
        with capture_evidence() as receipts:
            answer = strategy_comparison("AED 2.4m for two studios or a spacious 3BR apartment?", plan, update=update)
        return answer, receipts, update
    result = compare()
    assert result[0].index("Home 0") < result[0].index("Home 3")
    assert [r["data"]["beds"] for r in result[1] if r["source"] == "cohort"] == [0, 3]
    assert result[1][-1]["source"] == "portfolio_examples"
    stats["requests_waiting"] = 1
    assert compare() == result
    stats.update(requests_waiting=0, pool_max=1)
    assert compare() == result


def test_portfolio_compares_matched_unit_categories_and_preserves_partial(monkeypatch):
    from app.answers import intent_turns
    from app.answers.finance_calc import strategy_comparison
    q = "Split AED 3m across three apartments or purchase one?"
    plan = _strategy("portfolio_split", total_budget=(3000000, "AED 3m"), unit_count=(3, "three apartments"))
    rows = [[dict(name="Oak", location_key="a", price=900000, median_rent_aed=54000, gross_yield_pct=6.0, sales_count=22, rent_contracts=8)],
            [dict(name="Elm", location_key="b", price=2500000, median_rent_aed=125000, gross_yield_pct=5.0, sales_count=12, rent_contracts=9)]]
    def matching_rows(filters, **kwargs):
        assert filters["property_types"] == ["apartment"] and filters["ready_only"]
        assert filters["max_price"] == (1000000 if filters["bedrooms"] == 0 else 3000000)
        return rows[filters["bedrooms"]]
    monkeypatch.setattr(intent_turns, "_verified_recommendation_pool", matching_rows)
    result = strategy_comparison(q, plan)
    assert all(s in result for s in ("2,700,000", "162,000", "6.00%", "5.00%", "37,000 more"))
    assert "37,000 more" in result.splitlines()[0] and "before costs" in result.splitlines()[0]
    assert result.index("Oak") < result.index("Elm") and "historical midpoints" in result
    assert strategy_comparison(q + " including fees", plan) is None
    rows[1].clear()
    partial = strategy_comparison(q, plan)
    assert "6.00%" in partial and "5.00%" not in partial and "couldn’t verify" in partial
    assert "can’t say which earns more" in partial.splitlines()[0]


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
