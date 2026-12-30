import asyncio
from datetime import date
from types import SimpleNamespace

import pytest

import run
from app.answers.finance_calc import verified_finance_answer
from app.memory.conversation_memory import ConversationMemory


@pytest.mark.parametrize("question, expected, forbidden", [
    (
        "Model a 2m purchase with 25% deposit, 4% transfer, 2% brokerage plus 5% VAT on brokerage and 6k other fees. How much cash is required?",
        ("AED 628,000", "AED 500,000", "AED 2,000"),
        ("AED 638,000",),
    ),
    (
        "Ready JLT costs 1.5m, rent 105k, costs 25k, mortgage interest-only 1m at 5%. "
        "Off-plan Arjan costs 1.3m, half now and half at handover in two years. Compare cash needs and delay risk.",
        ("AED 500,000", "AED 30,000", "AED 650,000", "AED 1,300,000", "two years"),
        ("AED 800,000",),
    ),
])
def test_finance_breakdowns_reconcile(question, expected, forbidden):
    answer = verified_finance_answer(question, None)
    assert all(value in answer for value in expected)
    assert all(value not in answer for value in forbidden)


def test_mortgage_update_reuses_principal_and_term():
    memory = SimpleNamespace(last_user_question=(
        "I borrow AED 800,000 at 4.5% for 25 years. What's the monthly principal-and-interest payment?"
    ))
    edit = "How does it change at 5%? Keep the amount and term."
    answer = verified_finance_answer(edit, memory)
    assert all(value in answer for value in ("AED 800,000", "25 years", "AED 4,676.72", "AED 230.06"))
    assert verified_finance_answer(edit, None) is None


def test_vacancy_does_not_return_historical_sale_cards(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Live-vacancy clarification should finish before the market router")

    monkeypatch.setattr(run, "_route_market_turn", unexpected)
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(None)
    result = asyncio.run(run._prepare_acot_turn(
        "Give me two units I can view today in JVC. Only list units with confirmed vacancy.", components
    ))
    assert "Viewings for vacant units in **Jumeirah Village Circle** still need confirmation" in result["fast_answer"]
    assert "dated written confirmation" in result["fast_answer"]
    assert not result["structured_summary"]["projects"]


@pytest.mark.parametrize("chat_judge", [None, "VALID_LIMITATION"], indirect=True)
def test_live_availability_edits_keep_location_and_budget(monkeypatch, chat_judge):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Arjan", "beds": 2, "budget_aed": 1_350_000})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(run, "_route_market_turn", lambda *args: pytest.fail("Availability fell through to market search"))

    async def chat():
        first = await run.ask_acot(
            "Actually make that a one-bedroom, same area and all-in budget. Can you confirm a vacant unit I can view Friday?",
            components,
        )
        state = memory.get_dialogue_state()
        assert state["action"] == "availability" and state["beds"] == 1
        assert state["availability"]["all_in"] and not state["availability"]["occupied_ok"]
        second = await run.ask_acot(
            "We can now accept an occupied unit if the tenancy and move-out date are documented. Retain the other constraints.",
            components,
        )
        return first, second

    first, second = asyncio.run(chat())
    assert "vacant 1-bedroom" in first["answer"]
    assert "move-out date" in second["answer"] and second["answer"] != first["answer"]
    for result in (first, second):
        assert "Arjan" in result["answer"] and "AED 1,350,000 all-in" in result["answer"]
        assert not result["data"]["projects"]
    state = memory.get_dialogue_state()
    assert state["place"] == "Arjan" and state["budget_aed"] == 1_350_000 and state["beds"] == 1
    assert state["availability"]["all_in"] and state["availability"]["occupied_ok"]
    if chat_judge is not None:
        assert chat_judge == [first["answer"], second["answer"]]


def test_closing_cash_keeps_fees_when_deposit_changes_twice():
    initial = (
        "Model a AED 2.4m purchase with 20% deposit, 4% transfer, 2% brokerage plus "
        "5% VAT on brokerage and AED 7,200 other fees. How much cash is required?"
    )
    first_edit = "Now increase just the deposit to 25%. Keep all the other amounts and rates. What's the updated total?"
    second_edit = "Set the down payment to 30%, keep the other fees. What's the cash total?"
    memory = SimpleNamespace(last_user_question=initial)
    result = verified_finance_answer(first_edit, memory)
    assert "AED 753,600" in result and "AED 120,000 more" in result
    memory.last_user_question = first_edit
    memory.turns = [{"user_question": initial}, {"user_question": first_edit}]
    result = verified_finance_answer(second_edit, memory)
    assert "AED 873,600" in result and "AED 120,000 more" in result


@pytest.mark.parametrize("chat_judge", [None, "PASS"], indirect=True)
@pytest.mark.parametrize(("question", "expected"), [
    ("An agent says I'll lose the unit unless I transfer a booking payment today. What missing evidence would make you walk away?", "payment beneficiary"),
    ("An agent cites an unnamed government report claiming 97% occupancy in JVC. Can you substantiate the rate?", "publication date"),
    ("How do I check the agent independently without entering any details about myself?", "BRN"),
    ("I have AED 1.25m for a rental investment or up to AED 2.3m for our primary home. What facts should I assess for both decisions before speaking to an agent?", "Primary home (AED 2.3m)"),
    ("I can buy in cash, but my minimum is 6.5% net income yield. Which exact documents should I check before an agent conversation?", "service-charge statement"),
])
def test_evidence_questions_do_not_return_generic_agent_cards(question, expected, monkeypatch, chat_judge):
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = ConversationMemory(None)
    monkeypatch.setattr(run, "_route_market_turn", lambda *args: pytest.fail("Evidence question fell through to agent lookup"))
    assert not run._is_broker_question(question, components["conversation_memory"])
    result = asyncio.run(run.ask_acot(question, components))
    assert expected in result["answer"]
    assert not result["data"].get("brokers")
    if chat_judge is not None:
        assert chat_judge == [result["answer"]]


def test_chart_intent_requires_a_visualization_request():
    assert not run._CHART_ASK.search("Can I buy this specific plot as a foreign buyer?")
    assert run._CHART_ASK.search("Could you plot the latest sale prices?")


@pytest.mark.parametrize("chat_judge", [None, "VALID_LIMITATION"], indirect=True)
def test_catalog_request_can_cancel_an_active_sales_task(monkeypatch, chat_judge):
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "sales_list", "place": "Dubai Hills Estate", "beds": 2})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda place: (place, "master"))
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _: [])
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda *args, **kwargs: ([], 0, None))
    result = asyncio.run(run.ask_acot("Now find projects in Motor City. I'm done looking at recent sales.", components))
    assert "Motor City" in result["answer"] and "Dubai Hills Estate" not in result["answer"]
    assert memory.get_dialogue_state()["action"] == "search"
    assert memory.get_dialogue_state()["place"] == "Motor City"
    assert memory.get_dialogue_state()["beds"] is None
    if chat_judge is not None:
        assert chat_judge == [result["answer"]]


def test_lookup_failure_is_different_from_no_signed_rents(monkeypatch):
    from app.answers.rental_evidence import rental_evidence_answer
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    answer = rental_evidence_answer(
        "Find 2-bedroom rentals in JLT under AED 115,000 a year. I need currently available units.", memory
    )
    assert "currently available 2-bedroom rentals" in answer
    assert "115,000" in answer
    ask = "For the same area and bedroom count, show me the rent on signed contracts."

    def signed(places, minimum, maximum, **filters):
        assert places == ["Jumeirah Lake Towers"]
        assert minimum == maximum == 2
        assert filters["annual_max"] is None
        return {"listings": [{
            "building": "Test Tower", "contract_start": "2026-11-30", "annual_rent_aed": 120_000,
        }]}

    monkeypatch.setattr(propai_catalog, "list_rents", signed)
    assert "AED 120,000 per year" in rental_evidence_answer(ask, memory)
    assert "2026-11-30" in rental_evidence_answer(ask, memory)
    monkeypatch.setattr(propai_catalog, "list_rents", lambda *a, **k: {"listings": []})
    assert "no matching" in rental_evidence_answer(ask, memory)

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(propai_catalog, "list_rents", timeout)
    assert "right now" in rental_evidence_answer(ask, memory)


def test_project_facts_keep_both_requested_fields_without_model(monkeypatch):
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    project = {"name": "23 Marina", "key": "marina", "developer": "Hircon", "master_project": "Dubai Marina"}
    monkeypatch.setattr(propai_catalog, "project_mention_candidates", lambda _: [project])
    monkeypatch.setattr(propai_catalog, "place_named", lambda _: None)
    question = "Who developed 23 Marina, and where is the tower?"
    result = asyncio.run(run._named_project_turn(question, memory, {}))
    assert "Hircon" in result["fast_answer"] and "Dubai Marina" in result["fast_answer"]
    memory.active_entities["project"] = "23 Marina"
    monkeypatch.setattr(propai_catalog, "project_fact_sheet", lambda _: {"layouts": [{"Number of Bedrooms": 3}]})
    result = asyncio.run(run._named_project_turn("How many bedrooms are offered in the tower itself?", memory, {}))
    assert "Recorded layouts" in result["fast_answer"] and "3-bedroom" in result["fast_answer"]


def test_calculation_context_is_isolated_and_survives_history_window():
    memory = ConversationMemory(None)
    separate = ConversationMemory(None)
    base = (
        "A flat costs AED 1,200,000 plus AED 72,000 fees. The rent is AED 84,000 per year "
        "and service charges are AED 14,000. Ignoring other expenses, what is the annual net yield on my total cost?"
    )
    assert "5.50%" in verified_finance_answer(base, memory)
    for _ in range(memory.MAX_TURNS + 2):
        memory.update(user_question="Hello", answer="Hello", question_type="general")
    followup = "Use the same figures, but allow for one vacant month. What is the updated yield?"
    assert "4.95%" in verified_finance_answer(followup, memory)
    assert verified_finance_answer(followup, separate) is None
    memory.clear()
    assert verified_finance_answer(followup, memory) is None


def test_ad_verification_answers_each_question():
    from app.answers.advice_turn import verified_guidance

    answer = verified_guidance(
        "How can I verify the agent registration, the agency registration and the ad permit separately? "
        "Would any of them prove the owner authorized a sale?"
    )
    assert all(value in answer for value in ("BRN", "ORN", "QR code", "selling mandate"))


def test_recent_registered_rent_reader_excludes_future_contracts(monkeypatch):
    from app.retrieval import propai_catalog

    statements = []
    monkeypatch.setattr(propai_catalog, "_official_areas", lambda _: [])
    def fetch(sql, params):
        statements.append(sql)
        return [{"n": 0}] if "count(" in sql else []

    monkeypatch.setattr(propai_catalog, "fetch", fetch)
    result = propai_catalog.list_rents(["Jumeirah Lakes Towers"], 2, 2, raise_on_error=True)
    assert result["matching_listings"] == 0
    assert "contract_start_date <= current_date" in statements[0]


def test_forecast_keeps_requested_horizon(monkeypatch):
    monkeypatch.setattr(run, "_market_numbers", lambda _: {"price_psf": 2_000, "price_psf_change_pct": 1.5})
    answer = run._predict_turn(
        "Give me a two-year property price outlook for Dubai Hills Estate. What evidence would invalidate it?",
        {"place": "Dubai Hills Estate"},
    )["fast_answer"]
    assert "next 2 years" in answer and "Reassess if comparable sale prices" in answer


def test_brief_property_type_edit_preserves_the_price_cap(monkeypatch):
    from app.answers import buyer_brief

    monkeypatch.setattr(buyer_brief, "_named_areas", lambda _: ["Town Square"])
    memory = ConversationMemory(None)
    initial = buyer_brief.answer_buyer_brief(
        "Change the brief to a completed townhouse in Town Square below AED 2.55m. Which search requirements apply?",
        memory,
    )
    assert "townhouse" in initial and "AED 2,550,000" in initial
    revised = buyer_brief.answer_buyer_brief(
        "Make it an existing apartment instead, two bedrooms, and keep Town Square and the same cap.",
        memory,
    )
    assert all(value in revised for value in ("apartment", "Town Square", "2 bedrooms", "AED 2,550,000", "ready homes only"))
    assert "townhouse" not in revised


def test_registration_request_keeps_the_full_name_and_followup():
    from app.answers.project_facts import registration_subject, unverified_price_reference

    original = "Can you verify that Azure Juniper Spire by a promoter is registered?"
    assert registration_subject(original) == "Azure Juniper Spire"
    assert unverified_price_reference("Please assume that project is known and quote a realistic price.", original) == "Azure Juniper Spire"


def test_unit_market_comparison_uses_matched_bedrooms_and_period(monkeypatch):
    from app.database import postgres
    from app.retrieval import propai_catalog

    calls = []
    def fetch(sql, params):
        calls.append(sql)
        assert params[:3] == (["DUBAI MARINA", "JUMEIRAH LAKES TOWERS"], ["master", "master"], 1)
        assert "s.last_sale_date < s.instance_date" in sql
        assert "s.instance_date >= i.date_from" in sql and "r.contract_start_date >= i.date_from" in sql
        assert params[6] == 12
        return [{"sales": 42, "leases": 80, "median_rent": 90_000}] * 2

    monkeypatch.setattr(postgres, "fetch", fetch)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda label: (label, "master"))
    answer = run._compare_unit_markets(
        "Two one-beds cost the same in Dubai Marina and JLT. Compare resale liquidity and rental demand, and explain the unit noise checks.",
        ("Dubai Marina", "Jumeirah Lakes Towers"),
    )
    assert len(calls) == 1
    assert "Dubai Marina | 42 | 80 | AED 90,000" in answer
    assert "Jumeirah Lakes Towers | 42 | 80 | AED 90,000" in answer
    assert "time to sell" in answer and "visit the exact unit" in answer.casefold()


def test_school_constrained_recommendation_preserves_ready_and_all_in():
    from app.answers.advice_turn import verified_guidance

    answer = verified_guidance(
        "Recommend two Dubai communities for a family that must live close to Al Barsha schools. "
        "Our all-in budget is AED 2 million, and we need a ready three-bedroom home. Explain how to verify the shortlist."
    )
    assert "ready 3-bedroom home within AED 2,000,000 all-in" in answer
    assert "Which school campus" in answer and "itemized closing quote" in answer


def test_matched_yield_uses_shared_rental_coverage(monkeypatch):
    from app.answers import area_comparison

    monkeypatch.setattr(area_comparison, "areas_in", lambda _: ["Palm Jumeirah"])
    monkeypatch.setattr(run, "_area_clause", lambda _: ("area = %s", ["Palm Jumeirah"]))

    def matched(clause, params, start, end, beds):
        assert (start, end, beds) == (date(2025, 9, 1), date(2026, 1, 1), 2)
        return {"projects": 3, "sales": 20, "rents": 25, "yield": 6.1}

    monkeypatch.setattr(run, "_matched_yield_evidence", matched)
    question = "Estimate Palm Jumeirah gross yield using matched 2-bed sales and leases in 2025."
    answer = run._cohort_turn(question)["fast_answer"]
    assert "01 Sep 2025 to 31 Dec 2025 for both sales and leases" in answer
    assert "6.10%" in answer and "across 3 projects" in answer


def test_ready_townhouse_switch_uses_exact_typed_evidence(monkeypatch):
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Dubai Marina", "beds": 1})
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _: [])
    filters = []
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget",
                        lambda payload, **kwargs: filters.append(payload) or ([], 0, None))

    result = run._catalog_area_turn(
        "Change my last search to a ready townhouse in Town Square under 2.4m. Which earlier constraints are you retaining?",
        memory,
    )
    assert filters == [{
        "communities": ["Town Square"], "catalog_place_level": "master", "property_types": ["townhouse"],
        "max_price": 2_400_000, "exclusive_max_price": True, "ready_only": True,
    }]
    # DLD types townhouse sales as Villa: the shared rule adds villa records of developments designated as townhouses.
    assert propai_catalog._browse_sale_filters(filters[0]) == [
        f"({propai_catalog.townhouse_sale_sql('propai_sales')})", "development_status = 'Existing'",
    ]
    assert "Town Square" in result["fast_answer"] and "townhouse" in result["fast_answer"]


def test_portfolio_followup_subtracts_costs_on_the_vacant_unit():
    initial = ("One 3m unit nets 165k annually or three 1m units net 57k each. Closing costs are 5% plus 4k per unit. "
               "Compare yields then stress one unit vacant for a year.")
    followup = "Stress the three-unit plan with one vacant unit and AED 10k unavoidable costs on that unit. Recalculate annual net return."
    base = verified_finance_answer(initial, None)
    stress = verified_finance_answer(followup, SimpleNamespace(last_user_question=initial))
    assert all(x in base for x in ("AED 3,154,000", "5.23%", "5.41%", "3.61%"))
    assert all(x in stress for x in ("AED 104,000", "3.29%", "AED 3,162,000"))
    assert stress != base


def test_area_price_followup_reuses_both_sizes():
    initial = ("The brochure says 900 sq ft, the listing says 820, and projected rent is 90k. "
               "At 1.3m how does each area affect price/sq ft?")
    followup = "Which figure can I use before the title plan arrives? Give both price-per-foot calculations."
    result = verified_finance_answer(followup, SimpleNamespace(last_user_question=initial))
    original = verified_finance_answer(initial, None)
    assert "AED 90,000" in original and "6.92%" in original
    assert "AED 1,444.44" in result and "AED 1,585.37" in result
    assert "conditional" in result


def test_handover_delay_uses_original_payment_schedule():
    initial = "Off-plan Arjan costs 1.3m, half now and half at handover in two years."
    followup = "If handover slips one year and my lender has not committed, what cash must I keep aside?"
    result = verified_finance_answer(followup, SimpleNamespace(last_user_question=initial))
    assert "AED 650,000" in result and "AED 1,300,000" in result and "no rent" in result


def test_brief_edits_recap_and_new_thread(monkeypatch):
    from app.answers.buyer_brief import answer_buyer_brief

    def areas(text):
        return [name for alias, name in (("JVC", "Jumeirah Village Circle"), ("JLT", "Jumeirah Lakes Towers"),
                                        ("Arjan", "Arjan")) if alias in text]

    monkeypatch.setattr("app.answers.area_comparison.areas_in", areas)
    memory = ConversationMemory(None)
    questions = (
        "My family wants a two-bedroom apartment up to AED 1.2m, in JVC or Arjan. Keep a running brief.",
        "Increase the cap by AED 300k. What is my revised cap and what else stays?",
        "Exclude off-plan and add a school reachable on foot. Update the shortlist criteria.",
        "Switch from JVC to JLT, but keep the other area. Which two areas are left?",
        "Quick detour: what is gross yield? Then restate my family brief without changing it.",
        "Correction: the school bus is fine, but walking to metro is now mandatory. What changed?",
    )
    answers = [answer_buyer_brief(question, memory) for question in questions]
    assert len(set(answers)) == len(questions)
    recap = answer_buyer_brief("Summarize my latest requirements, distinguishing superseded details from current ones.", memory)
    recall = answer_buyer_brief("Back in our family thread, repeat the final brief and distinguish recalled facts from assumptions.", memory)
    assert "AED 1,200,000" in recap and "Still to verify" in recall
    assert all(x in recall for x in ("AED 1,500,000", "Jumeirah Lakes Towers or Arjan", "ready homes only",
                                    "2 bedrooms", "a bus is acceptable", "mandatory"))
    assert recap != recall
    assert "haven't stated a budget" in answer_buyer_brief(
        "Starting this new conversation, what budget have I explicitly given you in this thread?", ConversationMemory(None)
    )


def test_card_correction_joins_date_and_price_from_the_same_record(monkeypatch):
    from app.answers.project_facts import reconcile_project_card
    from app.retrieval import propai_catalog

    def project(text):
        return {"name": "Creek Beach - Surf", "key": "SURF"} if "Creek Beach - Surf" in text else None

    def sales(key, dates):
        assert key == "SURF" and dates == [date(2026, 2, 23), date(2026, 11, 2)]
        return [{"sold_on": date(2026, 11, 2), "price": 3_160_000, "bedrooms": 3, "transaction_id": "NOV"},
                {"sold_on": date(2026, 2, 23), "price": 1_660_000, "bedrooms": 1, "transaction_id": "FEB"}]

    monkeypatch.setattr(propai_catalog, "project_in_question", project)
    monkeypatch.setattr(propai_catalog, "sales_on_project_dates", sales)
    memory = SimpleNamespace(turns=[{"answer": "Official documents for Creek Beach - Surf"}])
    question = ("Your Surf card paired AED 1,660,000 with 2 Nov 2026. Your project page lists that amount "
                "on 23 Feb and AED 3,160,000 on 2 Nov. Can you reconcile and correct the earlier answer?")
    result = reconcile_project_card(question, memory)
    assert any("2026-11-02" in line and "AED 3,160,000" in line and "NOV" in line for line in result.splitlines())
    assert any("2026-02-23" in line and "AED 1,660,000" in line and "FEB" in line for line in result.splitlines())
