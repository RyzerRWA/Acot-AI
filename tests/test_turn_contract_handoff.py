import asyncio

import pytest

import run
from app.answers import response_validation as validation
from app.answers.finance_calc import rental_return_scenario
from app.answers.project_facts import find_unverified_numbers
from app.answers.semantic_contract import TurnContract
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog
from app.retrieval.evidence_capture import capture_evidence


def linked_request(**edits):
    return dict(requested_action="project_comparison", subject="shown_projects",
                requested_metrics=["median_sale_price", "median_annual_rent"],
                evidence_sources=["sales", "leases"], **edits)


def test_same_page_search_and_comparison_share_one_scoped_lease_table(monkeypatch):
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "beds": 0, "search_property_type": "apartment"})
    page = [{"key": k, "name": k, "price": 800000, "price_kind": "recent_sale"} for k in ("X", "Y")]
    calls = []

    async def search(*args, **kwargs):
        turn = run._fast_answer("Show flats", "Recorded sales", projects=page)
        turn["structured_summary"]["search_page"] = {"more": False, "bedrooms": 0}
        return turn

    def leases(keys, **filters):
        calls.append((keys, filters))
        return {k: {"median": 88000, "count": 7} for k in keys}

    monkeypatch.setattr(run, "_execute_plan_action", search)
    monkeypatch.setattr(catalog, "project_lease_comparison", leases)
    actions = [dict(route="project_browse", requested_action="search", quote="Show flats",
                    evidence_sources=["catalog", "sales", "leases"], requested_metrics=["median_annual_rent"]),
               linked_request(route="delegate", quote="Compare annual rents", depends_on=1)]
    question = "Show flats and compare annual rents"
    result = asyncio.run(run._execute_compound_plan(
        question, {"conversation_memory": memory}, actions, original_question=question))
    assert len(calls) == 1 and calls[0][0] == ["X", "Y"] and calls[0][1]["bedrooms"] == 0
    assert result["fast_answer"].count("| Project | Median annual rent | Contracts |") == 1
    assert len(result["project_search_leases"]["rows"]) == 2
    assert result["requested_action_coverage"][1]["status"] == "verified"
    assert not result["compound_execution_failures"]


@pytest.mark.parametrize("beds,home", [(0, "apartment"), (1, "apartment"), (4, "villa"), (3, "townhouse")])
def test_linked_lease_scope_is_the_current_page(monkeypatch, beds, home):
    page = [{"key": k, "name": k, "price": 920000, "price_kind": "recent_sale"} for k in ("X", "Y", "Z")]
    scope = {"action": "search", "beds": beds, "search_property_type": home,
             "sales_window": {"months": catalog.RECENT_SALE_MONTHS}}
    decision = linked_request(result_positions=[3, 1], months=catalog.RECENT_SALE_MONTHS)
    calls = []

    def lookup(keys, **filters):
        calls.append((keys, filters))
        return {"X": {"median": 74500, "count": 4}}

    monkeypatch.setattr(catalog, "project_lease_comparison", lookup)
    with capture_evidence() as receipts:
        turn = asyncio.run(run._compare_search_results("Show annual rents", decision, (page, scope)))
    assert len(calls) == 1 and calls[0][0] == ["Z", "X"]
    assert calls[0][1]["bedrooms"] == beds and calls[0][1]["property_type"] == home
    assert turn["action_status"] == "unverified"
    assert "| Z | No matching records | 0 |" in turn["fast_answer"]
    assert "| X | AED 74,500 | 4 |" in turn["fast_answer"]
    assert TurnContract.from_plan(decision).evidence_status(turn)["lease_status_by_project"] == [
        {"key": "Z", "status": "no_records"}, {"key": "X", "status": "verified"}]
    turn["response_judge_evidence"] = {"retrieval_receipts": receipts}
    assert not validation.deterministic_conflicts(turn, turn["fast_answer"])
    assert validation.deterministic_conflicts(turn, turn["fast_answer"].replace("74,500", "74,510"))
    assert validation.deterministic_conflicts(turn, turn["fast_answer"].replace("| 4 |", "| 5 |"))


@pytest.mark.parametrize("change", [dict(beds=3), dict(months=6), dict(result_positions=[1, 4]),
                                     dict(home_type="villa"), dict(stat="mean")])
def test_linked_incompatible_scope_cannot_borrow_figures(monkeypatch, change):
    monkeypatch.setattr(catalog, "project_lease_comparison", lambda *a, **k: pytest.fail("wrong cohort"))
    page = [{"name": k, "key": k} for k in ("One", "Two")]
    scope = {"action": "search", "beds": 0, "search_property_type": "apartment"}
    result = asyncio.run(run._compare_search_results("Compare", linked_request(**change), (page, scope)))
    assert result["action_status"] == "unverified"


def test_preserve_displayed_project_reference_during_recovery(monkeypatch):
    from app.retrieval import dld_query

    memory = ConversationMemory()
    memory.llm_client = object()
    run._record_understanding("Compare project rents", linked_request(result_positions=[1, 2]), memory)
    monkeypatch.setattr(dld_query, "answer", lambda *a: pytest.fail("unscoped lookup"))
    result = asyncio.run(run._dld_query_rescue("Compare", memory, {"conversation_memory": memory},
                                             "en", {"verdict": "VALID_LIMITATION"}, "Which projects?"))
    assert result is None


@pytest.mark.parametrize("clause", ["charge AED 7,000 per month", "I would charge AED 7,000 monthly",
                                   "ask for AED 84,000 per year"])
def test_rental_cashflow_preserves_inputs_for_edits(clause):
    previous = {}
    question = f"I buy for AED 1 million, {clause}, annual maintenance AED 8000 and two vacant months."
    plan = {"task_relation": "new", "requested_metric": "rental_returns"}
    assert rental_return_scenario(question, plan, None, update=previous)
    assert previous["strategy_inputs"]["annual_rent"] == "84000"
    revised = {}
    assert rental_return_scenario("Rent falls by 5% and maintenance rises by 10%.",
                                  dict(plan, task_relation="continue"), previous, update=revised)
    assert float(revised["scenario_results"]["noi"]) == 57700


def test_signed_percentage_roles_keep_all_existing_financial_guards():
    prior = {"kind": "rental_return_scenario", "strategy_inputs": {
        "purchase_price": "1200000", "annual_rent": "96000",
        "annual_operating_costs": "10000", "vacancy_months": "1"}}
    question = "Rent rises by 3% and operating expenses fall by 8%."
    rent = dict(field="signed_rent_change_pct", value=3, basis="Rent rises by 3%")
    cost = dict(field="signed_cost_change_pct", value=-8, basis="operating expenses fall by 8%")
    plan = dict(task_relation="continue", operands=[rent, cost])
    updated = {}
    assert rental_return_scenario(question, plan, prior, update=updated)
    assert float(updated["strategy_inputs"]["annual_rent"]) == 98880
    assert float(updated["strategy_inputs"]["annual_operating_costs"]) == 9200
    for operands in ([dict(rent, value=-3), cost], [rent, dict(cost, value=-9)],
                     [rent, dict(rent, field="rent_change_pct"), cost]):
        assert rental_return_scenario(question, dict(plan, operands=operands), prior, update={}) is None


@pytest.mark.parametrize("clause", ["service charge AED 7000 per month", "charge AED 7000",
                                    "charge AED 7000 or 8000 monthly", "pay AED 7000 monthly",
                                    "charge AED 7000 monthly for parking"])
def test_ambiguous_or_non_rental_charges_do_not_become_income(clause):
    state = {}
    question = f"Buy for AED 1 million, {clause}, annual maintenance AED 8000 and two vacant months."
    assert rental_return_scenario(question, {"task_relation": "new"}, None, update=state) is None
    assert not state


def test_numbers_are_identified_individually():
    assert find_unverified_numbers("AED 66,000 and AED 98,000", "AED 66,000") == ["98,000"]


@pytest.mark.parametrize("end", ["2025-05-31", "2025-06-01"])
def test_search_refinement_respects_display_and_sql_date_formats(monkeypatch, end):
    from datetime import date
    from app.answers import turn_resolve
    from app.answers.plan_scope import resume_search_measures

    monkeypatch.setattr(turn_resolve, "market_today", lambda: date(2025, 5, 31))
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "place": "West", "beds": 3, "budget_aed": 2500000})
    memory.project_browse = {"scope": memory.get_dialogue_state(), "lease_period": ("2024-05-31", "2025-05-31")}
    plan = dict(requested_action="search", task_relation="continue", constraints=[
        {"field": "bedrooms", "operation": "set", "value": "0"},
        {"field": "from_date", "operation": "set", "value": "2024-05-31"},
        {"field": "to_date", "operation": "set", "value": end}])
    updated = resume_search_measures(plan, memory, "Change to studios for the same period.")
    assert updated["requested_metrics"] == ["median_annual_rent"]
    assert [c["operation"] for c in updated["constraints"]] == ["set", "keep", "keep"]
    assert all(c["operation"] == "set" for c in plan["constraints"])
    fresh = dict(plan, task_relation="new")
    assert resume_search_measures(fresh, memory, "New place, same period") is fresh
    plan["constraints"][1]["value"] = "2025-02-01"
    assert resume_search_measures(plan, memory, "Same period") is plan


@pytest.mark.parametrize("question", ["Make that a studio.", "उसी बजट में स्टूडियो", "Ab studio dikhao"])
def test_search_filter_edit_keeps_measures_without_repeating_period(monkeypatch, question):
    from datetime import date
    from app.answers import turn_resolve
    from app.answers.plan_scope import resume_search_measures

    monkeypatch.setattr(turn_resolve, "market_today", lambda: date(2025, 5, 31))
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "place": "West", "beds": 2})
    memory.project_browse = {"scope": memory.get_dialogue_state(), "lease_period": ("2024-05-31", "2025-05-31")}
    plan = dict(requested_action="search", task_relation="continue", scope="continue", beds=0,
                constraints=[{"field": "bedrooms", "operation": "set", "value": "0"}])
    assert resume_search_measures(plan, memory, question)["requested_metrics"] == ["median_annual_rent"]
    for edit in (dict(requested_metric="median_sale_price"), dict(scope="fresh"), dict(months=6),
                 dict(attribute="size"), dict(task_relation="new")):
        changed = {**plan, **edit}
        assert "leases" not in resume_search_measures(changed, memory, question).get("evidence_sources", [])


def test_lease_scope_and_key_mismatch_fails_even_if_amounts_are_valid():
    prepared = run._fast_answer("Search", "Results", projects=[{"name": "A", "key": "A"}])
    prepared["structured_summary"]["search_page"] = {"bedrooms": 0}
    prepared["response_judge_router"] = {"requested_action": "search"}
    prepared["project_search_leases"] = {"bedrooms": 1, "rows": [{"key": "B"}]}
    assert len(validation.deterministic_conflicts(prepared, "Results")) == 2


def test_coverage_retains_repeated_action_gaps():
    contract = TurnContract.from_plan({"requested_action": "project_detail",
                                       "actions": [{"requested_action": "project_detail"}] * 2})
    status = contract.evidence_status({"requested_action_coverage": [
        {"action": "project_detail", "status": "verified"},
        {"action": "project_detail", "status": "unverified"}]})
    assert status["missing_operations"] == ["project_detail"]


def test_card_copy_gets_scope_matched_rents_without_changing_rank_inputs():
    from app.answers.grounding import align_registered_rents

    rows = [{"key": "A", "name": "Alpha", "median_rent_aed": 82000, "rent_contracts": 14, "gross_yield_pct": 7}]
    turn = run._fast_answer("Rent?", "Dated result", projects=rows)
    turn["project_search_leases"] = {"rows": [{"key": "A", "median_annual_rent": 78500, "contracts": 6}]}
    align_registered_rents(turn)
    card = turn["structured_summary"]["projects"][0]
    assert card["median_rent_aed"] == 78500 and card["rent_contracts"] == 6 and card["gross_yield_pct"] is None
    assert rows[0]["rent_contracts"] == 14 and rows[0]["gross_yield_pct"] == 7
    assert turn["retrieval_result"]["structured_data"]["projects"] == [card]


def test_personal_cap_is_grounded_and_excludes_fee_inclusive_or_conflicting_amounts():
    from app.answers.semantic_contract import buyer_search_scope

    plan = dict(requested_action="search", budget_aed=1500000, constraints=[
        {"field": "personal_budget_aed", "operation": "set", "value": "1500000"}])
    for question, field in [
        ("I have AED 1.5 million to buy a flat.", "budget_aed"),
        ("I have AED 1.5 million all-in to buy a flat.", "personal_budget_aed"),
        ("I have AED 1.7 million to buy a flat.", "personal_budget_aed")]:
        assert buyer_search_scope(question, plan)["constraints"][0]["field"] == field


@pytest.mark.parametrize("scalar", ["investment_performance", "median_sale_price_and_median_annual_rent"])
def test_typed_metrics_and_copied_area_set_survive_compound_execution(monkeypatch, scalar):
    scope = {"action": "search", "catalog_areas": (("Business Bay", "master"), ("Jumeirah Village Circle", "master")),
             "beds": 0, "place": "Business Bay or Jumeirah Village Circle"}
    decision = linked_request(requested_metric=scalar)
    decision["constraints"] = [{"field": "area", "operation": "set", "value": name}
                               for name in ("JVC", "Business Bay")]
    page = [{"name": name, "key": name, "price": 900000, "price_kind": "recent_sale"} for name in ("A", "B")]
    monkeypatch.setattr(catalog, "project_lease_comparison",
                        lambda keys, **kw: {k: {"count": 7, "median": 80000} for k in keys})
    result = asyncio.run(run._compare_search_results("Compare prices and rents", decision, (page, scope)))
    assert result["action_status"] == "verified"
    decision["constraints"].pop()
    result = asyncio.run(run._compare_search_results("Change location", decision, (page, scope)))
    assert result["action_status"] == "unverified"


def test_full_verbatim_finance_roles_survive_followup():
    question = ("Suppose I buy an apartment for AED 1.25 million, charge AED 8,500 per month, "
                "pay AED 12,000 in annual maintenance, and expect two vacant months per year.")
    operands = [{"field": field, "value": value, "basis": quote} for field, value, quote in [
        ("purchase_price", 1250000, "AED 1.25 million"), ("monthly_rent", 8500, "AED 8,500 per month"),
        ("annual_operating_costs", 12000, "AED 12,000 in annual maintenance"),
        ("vacancy_months", 2, "two vacant months per year")]]
    original = {}
    assert rental_return_scenario(question, {"task_relation": "new", "operands": operands},
                                  None, update=original)
    changed = {}
    result = rental_return_scenario("5. What if rent falls by 10% and maintenance rises by 20%?",
                                    {"task_relation": "continue"}, original, update=changed)
    assert "| NOI | AED 73,000 | AED 62,100 |" in result
    assert "| Net yield | 5.84% | 4.97% |" in result
