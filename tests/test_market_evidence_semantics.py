import asyncio
import json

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
    assert "500,000" in first["fast_answer"]
    assert memory.get_dialogue_state()["action"] == "affordability"
    second = run._execute_contextual_market(
        "Try Motor City instead.", memory,
        {"route": "project_browse", "scope": "continue", "place": "Motor City"},
    )
    assert "private garden" in second["fast_answer"] and "unsupported invention" not in second["fast_answer"]
    assert "AED 510,000 all-in" in second["fast_answer"]
    assert queries[1] == {**queries[0], "communities": ["Motor City"]}
    assert queries[1]["strict_budget"] and queries[1]["ready_only"] and queries[1]["bedrooms"] == 1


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
