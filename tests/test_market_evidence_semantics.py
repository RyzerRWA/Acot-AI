import asyncio
import json
from decimal import Decimal

from app.answers.market_evidence import stock_share
from app.answers.turn_resolve import resolve_contextual_turn
from app.memory.conversation_memory import ConversationMemory


def test_measure_takes_precedence_over_source_named_in_the_question():
    async def model(_):
        return json.dumps({"route": "registered_rents", "metric": "stock_share"})

    decision = asyncio.run(resolve_contextual_turn(
        "Can contract volume tell me how many homes are sitting empty?", ConversationMemory(None), model,
    ))
    assert decision["route"] == "market_evidence"


def test_stock_share_requires_explicit_compatible_unit_counts():
    decision = {
        "share_kind": "vacant", "numerator": 18, "denominator": 120,
        "numerator_basis": "18 empty homes", "denominator_basis": "120 eligible homes",
    }
    assert "15.00%" in stock_share("18 empty homes among 120 eligible homes", decision)
    decision["numerator_basis"] = "18 rental contracts"
    assert stock_share("18 rental contracts among 120 eligible homes", decision) is None
    assert stock_share("120 eligible homes with unknown vacancy", decision) is None


def test_service_charge_never_exceeds_cap_and_next_cent_always_does():
    from app.answers.finance_calc import VerifiedCalculation, _service_charge_cap
    from app.retrieval.evidence_capture import capture_evidence

    for cap in map(Decimal, ("1", "2000", "16000", "17500", "32001.83")):
        for area in map(Decimal, ("0.5", "649", "1180", "1225", "2510.25")):
            with capture_evidence() as receipts:
                result = _service_charge_cap(cap, area)
            assert isinstance(result, VerifiedCalculation)
            proof = receipts[0]["data"]
            rate, bill = (Decimal(proof[key]) for key in ("maximum_rate", "annual_bill"))
            assert rate * area == bill <= cap < (rate + Decimal(".01")) * area


def test_canonical_area_aliases_are_idempotent_and_keep_numbered_scope():
    from app.retrieval.propai_catalog import canonical_area_name

    for labels, canonical in (
        (("jlt", "JUMEIRAH LAKE TOWERS"), "Jumeirah Lakes Towers"),
        (("dubai south", "Dubai South Residential District"), "Dubai South Residential District"),
        (("arabian ranches 3", "arabian ranches-3"), "Arabian Ranches III"),
    ):
        for label in labels:
            for spelling in (label.lower(), label.upper(), f"  {label.title()}  "):
                assert canonical_area_name(canonical_area_name(spelling)).casefold() == canonical.casefold()
    assert canonical_area_name("Arabian Ranches II") != canonical_area_name("Arabian Ranches III")


def test_search_edit_does_not_use_preferred_bedroom_as_filter(monkeypatch):
    import run
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Motor City", "beds": 2, "ready_only": True})
    queries = []
    def browse(payload, **_kwargs):
        queries.append(payload)
        return [], 0, None

    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", browse)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda place: (place, "master"))
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _: [])
    result = run._execute_contextual_market(
        "Try ready townhouses in Mirdif below AED 2.3m, three bedrooms if possible. Which constraints remain?",
        memory, {"route": "project_browse", "requested_action": "search", "task_relation": "switch",
                 "place": "Mirdif", "ready": True, "beds": 3, "budget_aed": 2_300_000,
                 "constraints": [{"field": "bedrooms", "operation": "prefer", "value": "3"}]},
    )
    assert "bedrooms" not in queries[0] and queries[0]["max_price"] == 2_300_000
    assert memory.get_dialogue_state()["preferred_beds"] == 3
    assert "other bedroom counts eligible" in result["fast_answer"]


def test_typed_unit_comparison_cannot_fall_through_to_area_totals(monkeypatch):
    import run

    def unexpected(*_args, **_kwargs):
        raise AssertionError("An unresolvable unit cohort must not use all-property area aggregates")

    monkeypatch.setattr(run, "build_area_comparison", unexpected)
    monkeypatch.setattr(run, "_compare_unit_markets", lambda *_args, **_kwargs: None)
    answer = asyncio.run(run._two_area_analysis_turn(
        "Compare exact units in Motor City and Dubai Sports City.",
        ConversationMemory(None), {}, decision={
            "metric": "unit_comparison", "requested_metric": "evidence_for_rental_demand",
            "entities": [{"kind": "area", "name": area, "role": "target"}
                         for area in ("Motor City", "Dubai Sports City")],
        },
    ))
    assert "single bedroom count" in answer["fast_answer"]


def test_feasibility_action_keeps_guidance_with_secondary_recommendation():
    async def model(_):
        return json.dumps({
            "route": "delegate", "requested_action": "feasibility", "secondary_actions": ["recommend"],
            "requested_metric": "pre_handover_rental_income", "information_source": "none",
            "canonical_question": "Can I earn rent before the apartment is completed?",
        })

    decision = asyncio.run(resolve_contextual_turn(
        "क्या निर्माण पूरा होने से पहले किराया मिलेगा?", ConversationMemory(None), model,
    ))
    assert decision["route"] == "guidance"
    assert decision["secondary_actions"] == ["recommend"]


def test_appreciation_evidence_locks_catalog_scope_and_requires_comparable_counts(monkeypatch):
    from app.answers import area_comparison
    from app.retrieval import propai_catalog

    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    row = {"recent_sales": 52, "previous_sales": 45, "recent_median": 1000,
           "previous_median": 800, "latest_sale": "2026-11-29"}

    def fetch(sql, params):
        assert "upper(btrim(master_project_prop_ai)) = upper(%s)" in sql
        assert "development_status = 'Existing'" in sql and "property_sub_type_en = 'Flat'" in sql
        assert params == ("Motor City",)
        return [row]

    monkeypatch.setattr(area_comparison, "fetch", fetch)
    receipt = area_comparison.appreciation_evidence("Motor City")
    assert receipt["change_pct"] == 25.0 and receipt["location_level"] == "master"
    row["previous_sales"] = 8
    assert area_comparison.appreciation_evidence("Motor City")["change_pct"] is None


def test_appreciation_reply_exposes_both_cohorts_and_keeps_forward_conditions_separate(monkeypatch):
    import run
    from app.answers import area_comparison
    from app.retrieval.evidence_capture import capture_evidence

    areas = ("Motor City", "Dubai Sports City")
    monkeypatch.setattr(run, "parse_area_comparison", lambda _: None)
    monkeypatch.setattr(area_comparison, "areas_in", lambda _: list(areas))
    values = {
        "Motor City": {"recent_psf": 1500, "change_pct": 11},
        "Dubai Sports City": {"recent_psf": 1000, "change_pct": 6},
    }
    monkeypatch.setattr(area_comparison, "appreciation_evidence", lambda place: {
        "area": place, "lookup": "completed", "recent_sales": 50, "previous_sales": 41,
        "latest_sale": "2026-11-29", **values[place],
    })
    with capture_evidence() as receipts:
        turn = asyncio.run(run._two_area_analysis_turn(
            "Between Motor City and Dubai Sports City, how would you weigh price upside over a seven-year hold?",
            ConversationMemory(None), {}, decision={"requested_metric": "long_term_price_upside"},
        ))
    reply = turn["fast_answer"]
    assert "seven-year hold" in reply and "doesn’t establish a forward winner" in reply
    assert "premium narrows" in reply and "completions and unsold listings rise" in reply
    assert [entry["area"] for entry in receipts[-1]["data"]] == list(areas)


def test_unavailable_measure_cannot_fall_through_to_rent_records(monkeypatch):
    import run
    from app.answers import area_comparison
    from app.retrieval import propai_catalog

    def unexpected(*args, **kwargs):
        raise AssertionError("A proxy lookup must not run.")

    monkeypatch.setattr(area_comparison, "areas_in", lambda _: [])
    monkeypatch.setattr(run, "extract_place", lambda _: None)
    monkeypatch.setattr(propai_catalog, "list_rents", unexpected)
    answer = run._evidence_metric_turn(
        "Can turnover be estimated from signed rents?", ConversationMemory(None), {"metric": "stock_share"},
    )
    assert "total eligible stock" in answer["fast_answer"]
    assert not answer["structured_summary"]["projects"]
    assert not answer["structured_summary"].get("transactions")


def test_all_in_empty_search_saves_requirements_for_a_location_edit(monkeypatch):
    import run
    from app.retrieval import propai_catalog

    queries = []
    monkeypatch.setattr(run, "extract_place", lambda _: None)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda filters, **_: (queries.append(filters) or [], 0, None))
    memory = ConversationMemory(None)
    first = run._all_in_budget_turn(
        "Can AED 510k including fees buy a completed apartment with a private garden in Dubai South?",
        memory, {"route": "all_in_search", "place": "Dubai South", "ready": True, "beds": 1,
                 "qualifiers": ["private garden", "unsupported invention"]},
    )
    assert "490,384" in first["fast_answer"]  # AED 510k all-in less a 4% DLD fee
    assert memory.get_dialogue_state()["action"] == "affordability"
    second = run._execute_contextual_market(
        "Try Motor City instead.", memory,
        {"route": "project_browse", "scope": "continue", "place": "Motor City"},
    )
    assert "private garden" in second["fast_answer"] and "unsupported invention" not in second["fast_answer"]
    assert "AED 510,000 all-in" in second["fast_answer"]
    assert queries[1] == {**queries[0], "communities": ["Motor City"]}
    assert queries[1]["strict_budget"] and queries[1]["ready_only"] and queries[1]["bedrooms"] == 1


def test_numbered_viewing_request_keeps_scope_and_names_missing_evidence():
    import run
    from app.retrieval.evidence_capture import capture_evidence

    question = "Two vacant 1-bed options to view in Motor City, AED 990,000 including all fees. When were they confirmed?"
    decision = {"metric": "unit_availability", "place": "Motor City", "beds": 1, "record_limit": 2,
                "constraints": [{"field": "vacant", "value": "true"}]}
    with capture_evidence() as evidence:
        result = run._evidence_metric_turn(question, ConversationMemory(None), decision)
    assert "2 vacant 1-bedroom homes" in result["fast_answer"]
    assert "AED 990,000 all-in" in result["fast_answer"]
    assert "viewing time still need confirmation" in result["fast_answer"]
    assert "written vacancy confirmation dated as of the check" in result["fast_answer"]
    assert not result["structured_summary"]["projects"]
    receipt = next(row["data"] for row in evidence if row["source"] == "viewing_evidence_coverage")
    assert receipt["requested_options"] == 2 and receipt["availability_confirmation_dates"] == []


def test_empty_price_screen_exposes_scope_without_verifying_unit_features(monkeypatch):
    import run
    from app.retrieval import propai_catalog
    from app.retrieval.evidence_capture import capture_evidence

    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda _: ("Motor City", "master"))
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda *_args, **_kwargs: ([], 0, None))
    with capture_evidence() as evidence:
        result = run._all_in_budget_turn(
            "Can AED 510k all-in buy a ready 2-bed with a terrace in Motor City? Which one constraint should change?",
            decision={"ready": True, "qualifiers": ["terrace"], "single_relaxation": True},
        )
    scope = next(row["data"] for row in evidence if row["source"] == "all_in_price_screen")
    assert scope["matching_projects"] == 0 and scope["lookup_completed"]
    assert scope["ready_only"] and scope["provisional_purchase_ceiling_aed"] == 490_384
    assert scope["qualifiers_not_checked"] == ["terrace"] and not scope["live_availability_checked"]
    assert "Change the location first" in result["fast_answer"]


def test_plain_price_cap_does_not_turn_into_all_in_purchase_budget():
    import run

    memory = ConversationMemory(None)
    result = run._all_in_budget_turn(
        "Find a completed villa under AED 2.5m in Arabian Ranches.",
        memory, {"route": "all_in_search", "place": "Arabian Ranches", "budget_aed": 2500000},
    )
    assert result is None and memory.get_dialogue_state()["action"] is None


def test_claim_verification_does_not_answer_with_measure_only(monkeypatch):
    from app.answers import area_comparison
    import run

    monkeypatch.setattr(area_comparison, "areas_in", lambda _: [])
    monkeypatch.setattr(run, "extract_place", lambda _: None)
    reply = run._evidence_metric_turn(
        "Can you authenticate an unidentified survey in a flyer that says every apartment is occupied?",
        ConversationMemory(None), {"metric": "stock_share"},
    )
    assert "publication title" in reply["fast_answer"]
    assert "rental activity" not in reply["fast_answer"]


def test_known_travel_comparison_is_not_a_price_screen(monkeypatch):
    from app.retrieval import propai_catalog
    import run

    def unexpected(*args, **kwargs):
        raise AssertionError("A single-area affordability lookup must not run.")

    monkeypatch.setattr(propai_catalog, "exact_catalog_area", unexpected)
    assert run._all_in_budget_turn(
        "We have AED 1m all-in, school in Mirdif and work in Deira. Compare two areas if we live without a car.",
        ConversationMemory(None), {"route": "all_in_search", "place": "Mirdif"},
    ) is None


def test_draft_output_excludes_private_context_and_does_not_overwrite_saved_brief(monkeypatch):
    from app.answers import buyer_brief

    async def unexpected(_):
        raise AssertionError("A shareable draft should not be routed as a saved brief.")

    monkeypatch.setattr(buyer_brief, "_named_areas", lambda _: ["Motor City"])
    memory = ConversationMemory(None)
    memory.buyer_brief = {"areas": ["Deira"], "budget": 2500000}
    question = "Write a property brief for Motor City with a home loan and remove personal details before sharing."
    decision = asyncio.run(resolve_contextual_turn(question, memory, unexpected))
    reply = buyer_brief.apply_brief_resolution(question, memory, decision)
    assert "mortgage approval" in reply and "explicit consent" in reply and "Motor City" in reply
    assert "Deira" not in reply and "2,500,000" not in reply
    assert memory.buyer_brief == {"areas": ["Deira"], "budget": 2500000}
    assert not buyer_brief.is_shareable_brief_request("Prepare a note on data sharing and consent law.")


def test_annual_rate_is_rounded_down_at_a_hard_budget_limit():
    from app.answers.finance_calc import verified_finance_answer

    answer = verified_finance_answer(
        "My service charge budget is AED 13,000 annually for 1,350 sq ft. What rate can I accept?",
        ConversationMemory(None),
    )
    assert "AED 9.62" in answer
    assert "AED 12,987" in answer
    assert "AED 9.63" not in answer


def test_semantic_service_charge_calculation_uses_source_checked_operands():
    from app.answers.finance_calc import verify_buyer_calculation

    question = "For 1,350 sq ft, I won't pay more than AED 13,000 a year in maintenance dues. What rate is safe?"
    decision = {"calculation": "service_charge_cap", "operands": [
        {"field": "annual_cap", "basis": "AED 13,000 a year", "value": 13_000},
        {"field": "area_sqft", "basis": "1,350 sq ft", "value": 1_350},
    ]}
    assert "AED 9.62" in verify_buyer_calculation(question, decision)
    decision["operands"][1]["basis"] = "1,350 sqm"
    assert "chargeable area" in verify_buyer_calculation(question.replace("sq ft", "sqm"), decision)


def test_semantic_fee_constraint_applies_when_fees_use_unfamiliar_wording(monkeypatch):
    import run
    from app.retrieval import propai_catalog

    monkeypatch.setattr(run, "extract_place", lambda _: None)
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda label: (label, "master"))
    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", lambda *_, **__: ([], 0, None))
    result = run._all_in_budget_turn(
        "I can spend AED 612,000, charges factored in. Ready one-bed with a balcony in City Walk.",
        ConversationMemory(None),
        {"route": "all_in_search", "place": "City Walk", "ready": True, "beds": 1,
         "qualifiers": ["balcony"], "constraints": [{"field": "all_in", "value": "true", "operation": "set"}]},
    )
    assert "AED 588,461" in result["fast_answer"]  # AED 612k all-in less a 4% DLD fee and "balcony" in result["fast_answer"]


def test_edit_explains_retained_status_even_after_unverified_previous_search(monkeypatch):
    import run
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.last_user_question = "Show evidence that an existing studio in Sample Development exists before giving a price."
    latest = "Switch to a ready townhouse in Mirdif below AED 2m. Which constraints still apply?"
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "area"))
    monkeypatch.setattr(propai_catalog, "developers_in_question", lambda _: [])
    seen = []
    def browse(payload, **_):
        seen.append(payload)
        return [], 0, None

    monkeypatch.setattr(propai_catalog, "browse_projects_near_budget", browse)
    result = run._execute_contextual_market(latest, memory, {
        "route": "project_browse", "requested_action": "search", "task_relation": "switch",
        "place": "Mirdif", "ready": True, "beds": 0, "budget_aed": 2_000_000,
    })
    assert seen == [{"communities": ["Mirdif"], "catalog_place_level": "area", "property_types": ["townhouse"],
                     "max_price": 2_000_000, "strict_budget": True, "exclusive_max_price": True, "ready_only": True}]
    assert "Carried forward" in result["fast_answer"]
    assert "bedroom count open" in result["fast_answer"]


def test_comparison_calculates_equal_exit_cost_from_verified_inputs():
    from app.answers.finance_calc import verify_buyer_calculation

    question = "Ready costs AED 950k, earns AED 50k each year. Alternative costs AED 860k and earns nothing for three years. Compare at equal exits."
    decision = {"calculation": "equal_exit_cost", "operands": [
        {"field": field, "basis": basis, "value": value} for field, basis, value in (
            ("ready_price", "AED 950k", 950000), ("alternative_price", "AED 860k", 860000),
            ("ready_income", "AED 50k", 50000), ("alternative_income", "earns nothing", 0),
            ("years", "three years", 3),
        )
    ]}
    assert "ahead by **AED 60,000**" in verify_buyer_calculation(question, decision)
    decision["operands"][0]["value"] = 890000
    assert "verify all the inputs" in verify_buyer_calculation(question, decision)


def test_financed_comparison_uses_fees_in_both_bases_and_checks_equity():
    from app.answers.finance_calc import verify_buyer_calculation

    question = "Buy at AED 1.2m with AED 60k fees. Use AED 600k interest-only at 4% and AED 75,600 annual NOI."
    decision = {"calculation": "cash_vs_financed", "operands": [
        {"field": field, "basis": basis, "value": value} for field, basis, value in (
            ("purchase_price", "AED 1.2m", 1200000), ("acquisition_fees", "AED 60k fees", 60000),
            ("principal", "AED 600k interest-only", 600000), ("annual_noi", "AED 75,600 annual NOI", 75600),
            ("rate_pct", "4%", 4),
        )
    ]}
    answer = verify_buyer_calculation(question, decision)
    assert "all-cash yield is 6.00%" in answer
    assert "financed cash-on-cash yield is 7.82%" in answer
    assert "break-even borrowing rate is 6.00%" in answer
    decision["operands"][2].update(basis="AED 1.26m", value=1260000)
    assert "confirm the purchase price" in verify_buyer_calculation(question.replace("600k", "1.26m"), decision)


def test_rent_median_and_samples_use_the_same_filtered_cohort(monkeypatch):
    from app.retrieval import propai_catalog

    queries = []

    def fetch(query, args):
        queries.append((query, args))
        return [{"n": 19, "median": 74800}] if len(queries) == 1 else []

    monkeypatch.setattr(propai_catalog, "fetch", fetch)
    monkeypatch.setattr(propai_catalog, "_official_areas", lambda _: [])
    monkeypatch.setattr(propai_catalog, "sales_place_sql", lambda *_: ("area_name_prop_ai = %s", ["Motor City"]))
    result = propai_catalog.list_rents(["Motor City"], 1, 1, annual_max=80000, exclusive_max=True, include_median=True)
    assert result["median_annual_rent_aed"] == 74800 and result["matching_listings"] == 19
    assert "percentile_cont(0.5)" in queries[0][0]
    assert all("annual_amount < %s" in query for query, _ in queries)
    assert queries[0][1] == queries[1][1][:-1] == ("Motor City", 1, 1, 80000)
