import asyncio
from types import SimpleNamespace

import run
from app.answers.intent_turns import record_project_recommendation_evidence
from app.answers.recommend import format_explain_on_screen
from app.answers.response_validation import reconcile_recommendation_comparisons
from app.answers.semantic_contract import plan_contract_issues
from app.answers.turn_resolve import coalesce_linked_recommendation, requested_actions
from app.retrieval.evidence_capture import capture_evidence


def test_supporting_evidence_stays_with_the_same_recommendation_only():
    from app.answers.turn_resolve import _coalesce_recommendation_evidence, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES

    first, second = "Suggest two completed studios", "Back the picks with sales and rents"
    question = f"{first}. {second}."
    common = dict(place="Marina", subject="area", home_type="apartment", beds=0,
                  budget_aed=980000, ready=True, evidence_sources=["catalog", "sales", "leases"],
                  deliverables=[{"kind": "source", "quote": second}])
    source = dict(common, requested_action="recommend", route="delegate", quote=first, record_limit=2)
    support = dict(common, requested_action="market_evidence", route="market_evidence", quote=second,
                   metric="source_verification", requested_metric="sales_and_rental_evidence",
                   depends_on=1, result_mode="reuse", constraints=[{"field": "bedrooms", "operation": "set", "value": "0"}])
    plan = dict(common, requested_action="recommend", record_limit=2, secondary_actions=["market_evidence"],
                actions=[source, support], route="delegate")
    assert plan_contract_issues(question, plan, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES) == ("incompatible_action_dependency",)
    merged = _coalesce_recommendation_evidence(question, plan)
    assert merged == {**plan, "actions": [], "secondary_actions": []}
    assert not plan_contract_issues(question, merged, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
    for edit in ({"beds": 2}, {"months": 3}, {"place": "Other"}, {"stat": "median"},
                 {"requested_metric": "rental_contract_count"}, {"depends_on": True},
                 {"budget_aed": 700000}, {"result_positions": [2]}, {"quote": "unrelated"},
                 {"evidence_sources": ["documents"]}, {"requested_action": "sales_list"},
                 {"metric": "unit_availability"}, {"constraints": [{"field": "area", "operation": "remove"}]}):
        different = {**plan, "actions": [source, {**support, **edit}]}
        assert _coalesce_recommendation_evidence(question, different) is different


def test_investment_strengths_match_observed_cohorts_and_preserve_order():
    from app.answers.recommend import _investment_highlights, format_ranked_picks, rank_projects

    def project(name, price, sales, date, rate):
        return dict(name=name, key=name, price=price, price_kind="recent_sale", sales_count=sales,
                    sale_evidence_scoped=True, bedroom_min=2, bedroom_max=2, last_sold_on=date,
                    recommendation_sale_evidence=dict(statistic="median", window_months=12, bedrooms=2, count=sales),
                    gross_yield_pct=rate, median_rent_aed=60000, rent_contracts=45)

    rows = [project("Fir", 750000, 7, "2026-09-15", 8), project("Elm", 1000000, 12, "2026-09-01", 6)]
    ranked = rank_projects(rows, goal="invest", budget_aed=1200000, attach_sales=False)
    order = [r["name"] for r in ranked["ranked"]]
    text = format_ranked_picks(ranked, intro="Investment options", goal="invest", budget_aed=1200000, beds=2)
    assert f"**First in the overall shortlist:** {order[0]}" in text
    assert "Fir** — most recent recorded sale and lowest median purchase price" in text
    assert "Elm** — most recorded sales" in text
    assert text.count("45 lease records") == 2 and "15 Sep 2026" in text
    assert order == [r["name"] for r in ranked["ranked"]]
    ranked["ranked"][0]["sales_count"] = ranked["ranked"][1]["sales_count"]
    assert all("most recorded sales" not in labels for labels in _investment_highlights(ranked["ranked"]))
    rows[0]["recommendation_sale_evidence"]["window_months"] = 6
    assert _investment_highlights(ranked["ranked"]) == []


def test_recommendation_pick_retains_the_fresh_purchase_scope():
    question = "Find ready studios below AED 900,000. Which would you pick?"
    search = {
        "requested_action": "search", "route": "delegate", "subject": "area",
        "place": "Dubai", "beds": 0, "ready": True, "budget_aed": 900_000,
        "quote": "Find ready studios below AED 900,000.",
    }
    pick = {
        "requested_action": "recommend", "route": "delegate", "subject": "shown_projects",
        "quote": "Which would you pick?", "depends_on": 1,
    }
    plan = {"requested_action": "recommend", "actions": [search, pick], "purpose": "investment"}
    assert not plan_contract_issues(question, plan, {"search", "recommend"}, {"delegate"})
    merged = coalesce_linked_recommendation(plan, requested_actions(question, plan))
    assert merged["requested_action"] == "recommend"
    assert merged["beds"] == 0 and merged["budget_aed"] == 900_000 and merged["ready"]
    assert merged["purpose"] == "investment"
    pick["beds"] = 2
    assert coalesce_linked_recommendation(plan, requested_actions(question, plan)) is None


def test_shortlist_reasons_preserve_order_and_compare_only_matching_evidence():
    from copy import deepcopy
    from app.answers.recommend import features, _shortlist_reasons

    def item(name, price, rent, rate):
        return features(dict(name=name, price=price, price_kind="recent_sale", sale_evidence_scoped=True,
                             bedroom_min=0, bedroom_max=0, median_rent_aed=rent, rent_contracts=16,
                             gross_yield_pct=rate, recommendation_sale_evidence={
                                 "statistic": "median", "bedrooms": 0, "window_months": 12}))

    shown = [item("Lake", 800000, 56000, 7), item("Park", 700000, 52500, 7.5),
             item("Hill", 1000000, 65000, 6.5)]
    saved = deepcopy(shown)
    reasons = _shortlist_reasons(shown, "invest", 1200000)
    assert "middle" in reasons[0] and "gross yield matters most" in reasons[1]
    assert "less gross rent" in reasons[2]
    for goal in ("family", "budget", "afford"):
        reasons = _shortlist_reasons(shown, goal, 1200000)
        assert all(reasons) and "yield" not in str(reasons)
        assert ("school commute" in reasons[2]) == (goal == "family")
    assert shown == saved
    assert _shortlist_reasons(shown, "invest", 900000) == []
    assert _shortlist_reasons(shown[:1], "invest", 1200000) == []
    assert not any(_shortlist_reasons([shown[0], shown[0]], "invest", 1200000))
    shown[1]["row"]["rent_contracts"] = None
    assert "yield" not in str(_shortlist_reasons(shown, "invest", 1200000))
    for field, value in [("bedrooms", 1), ("window_months", 24), ("statistic", "mean")]:
        mismatch = deepcopy(saved)
        mismatch[1]["row"]["recommendation_sale_evidence"][field] = value
        assert _shortlist_reasons(mismatch, "invest", 1200000) == []


def test_pending_recommendation_skips_individual_records_rescue(monkeypatch):
    calls = []

    async def unrelated_records(*args, **kwargs):
        calls.append(args)
        return None

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr("app.retrieval.dld_query.answer", unrelated_records)
    memory = SimpleNamespace(llm_client=object(), last_understanding={"requested_action": "recommend"})
    result = asyncio.run(run._dld_query_rescue(
        "Pick an apartment", memory, {"conversation_memory": memory}, "en", {"verdict": "FAIL"}, None,
    ))
    assert result is None
    assert calls == []


def test_rental_followup_binds_only_the_current_recommendation():
    memory = SimpleNamespace(
        get_dialogue_state=lambda: {"action": "recommend", "beds": 0, "place": "Dubai Sports City"},
        active_candidates=[{"name": "Project A", "id": "A", "entity_type": "project"}],
    )
    plan = {"requested_action": "project_comparison", "requested_metric": "rental_contract_count",
            "place": "Dubai Sports City", "subject": "area", "task_relation": "continue"}
    assert run._recommendation_rental_followup(memory, plan, "Which of those had more leases?")
    assert not run._recommendation_rental_followup(memory, {**plan, "task_relation": "new"}, "Show area rents")
    area = {"kind": "area", "name": "Business Bay", "role": "target"}
    assert not run._recommendation_rental_followup(
        memory, {**plan, "entities": [area]}, "Now check Business Bay",
    )


def test_recommendation_receipt_keeps_sale_and_lease_cohorts_separate():
    project = {
        "name": "Project A", "id": "A", "price": 800_000, "rent_contracts": 30, "median_rent_aed": 48_000,
        "last_sold_on": "2026-11-01", "recommendation_sale_evidence": {
            "statistic": "median", "window_months": 12, "count": 16, "bedrooms": 0,
        },
    }
    with capture_evidence() as receipts:
        assert record_project_recommendation_evidence([project], {"bedrooms": 0, "ready_only": True})
    evidence = receipts[0]["data"]["projects"][0]
    assert evidence["project_key"] == "A"
    assert evidence["sales"] == {
        "statistic": "median", "window_months": 12, "count": 16, "bedrooms": 0,
        "median_aed": 800_000, "latest_recorded_sale": "2026-11-01",
    }
    assert evidence["registered_leases"]["window_months"] == 24
    assert evidence["registered_leases"]["count"] == 30


def test_recommendation_repair_preserves_numeric_direction():
    def receipt(name, amount, bedrooms):
        return {"project": name, "sales": {
            "median_aed": amount, "statistic": "median", "window_months": 12, "bedrooms": bedrooms,
        }}

    projects = [receipt("Harbour House", 1_500_000, 2), receipt("Lake Towers", 1_200_000, 2),
                receipt("Bay House", 1_000_000, 1)]
    prepared = {"response_judge_evidence": {"retrieval_receipts": [{
        "source": "recommendation_project_cohorts", "data": {"projects": projects},
    }]}}
    assert reconcile_recommendation_comparisons(
        prepared, "Harbour House is next, with a lower median than Lake Towers.",
    ) == "Harbour House is next, with a higher median than Lake Towers."
    for text in ("Harbour House does not have a lower median than Lake Towers.",
                 "Harbour House has a lower median than Bay House."):
        assert reconcile_recommendation_comparisons(prepared, text) == text
    projects.pop()
    projects[0]["sales"]["count"], projects[1]["sales"]["count"] = 8, 12
    assert reconcile_recommendation_comparisons(
        prepared, "**Price and records:** Harbour House has the most recorded sales.",
    ) == "**Price and records:** Harbour House has 8 recorded sales."


def test_family_shortlist_explains_all_sizes_without_relabeling_rent_counts():
    rows = [{"name": name, "size": size, "rent_count": rents} for name, size, rents in (
        ("Oak Court", 1600, 22), ("Garden House", 1300, 28), ("Lake Point", 1200, 10),
    )]
    ranking = {"ranked": rows, "winner": rows[0], "can_rank": True,
               "used_factors": ["more space", "active rental market"],
               "recommendation": {"name": "Oak Court", "why": ["more space", "active rental market"]}}
    answer = format_explain_on_screen(ranking, goal="family")
    assert answer.startswith("**Acot Recommend:** Oak Court")
    assert "**Lake Point:** 1,200 sq ft" in answer
    assert "active rental market" not in answer and "contracts" not in answer


def test_supported_shortlist_survives_a_failed_rewrite(monkeypatch):
    from app.answers import response_validation as validation

    checks = dict.fromkeys(("relevance", "semantic_correctness", "logical_consistency", "facts", "faithfulness",
                           "context", "entities_and_constraints", "metric", "numbers", "hallucinations"), "pass")
    candidate = "Oak Court is on the verified shortlist."
    prepared = {"recommendation_evidence": True}

    async def failed_rewrite(*args, trail, **kwargs):
        trail.update(first={"stage": "response_generation", "verdict": "PARTIAL", "checks": checks},
                     second={"stage": "response_generation", "verdict": "FAIL"},
                     repaired=(prepared, "Unsupported rewrite", {}))
        return prepared, None, {}, {"verdict": "FAIL"}

    monkeypatch.setattr(run, "_grade_and_correct_once", failed_rewrite)
    monkeypatch.setattr(validation, "keep_with_caveat", lambda review, turn, answer, question: answer == candidate)
    args = ("What is your shortlist?", {}, {}, prepared, candidate, {}, "en")
    result = asyncio.run(run._grade_and_correct(*args, streaming=True))
    assert result[1] == candidate + validation.KEEP_CAVEAT
    assert result[3]["verdict"] == "KEPT_WITH_CAVEAT"
    checks["facts"] = "fail"
    assert asyncio.run(run._grade_and_correct(*args, streaming=True))[1] is None
