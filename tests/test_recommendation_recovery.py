import asyncio
from types import SimpleNamespace

import run
from app.answers.intent_turns import record_project_recommendation_evidence
from app.answers.recommend import format_explain_on_screen
from app.answers.response_validation import reconcile_recommendation_comparisons
from app.answers.semantic_contract import plan_contract_issues
from app.answers.turn_resolve import coalesce_linked_recommendation, requested_actions
from app.retrieval.evidence_capture import capture_evidence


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
