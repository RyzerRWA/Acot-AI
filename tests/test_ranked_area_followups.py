import asyncio

import pytest

import run
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog
from app.retrieval.evidence_capture import capture_evidence


@pytest.mark.parametrize("beds", [0, 2, 4])
@pytest.mark.parametrize("exclusive", [True, False])
def test_completed_cap_is_applied_to_matched_group_medians(monkeypatch, beds, exclusive):
    calls = []
    monkeypatch.setattr(propai_catalog, "fetch", lambda sql, params: calls.append((sql, params)) or [])
    propai_catalog.area_ranking("best_yield", beds, 3, ready_cap=(1750000, exclusive))
    (sql, params), = calls
    op = "<" if exclusive else "<="
    assert sql.index("join leases") < sql.index(f"and price {op} %s") < sql.index("group by place having")
    assert "sale_price <" not in sql
    assert params == (beds, beds, 1750000, 3)


def test_ranking_replaces_active_browse_and_resolves_area_positions(monkeypatch):
    memory = ConversationMemory()
    memory.active_candidates = [{"name": "Old", "key": "x"}]
    memory.set_dialogue_state({"action": "search", "place": "Old district"})
    memory.turns = [{"intent_attempt": {"action": "guidance", "purchase_budget": 1700000}}]
    calls = []
    rows = [dict(place=name, price=800000, rent=65000, yield_pct=rate)
            for name, rate in (("North", 8.1), ("East", 7.9), ("West", 7.5))]
    monkeypatch.setattr(propai_catalog, "area_ranking", lambda kind, **kw: calls.append(kw) or rows)
    base = dict(requested_action="area_rank", requested_metric="gross_yield", subject="area")
    for plan, text in [(dict(base, ready=True, record_limit=3), "Top areas within our budget"),
                       (dict(base, beds=0, task_relation="continue"), "Only studios this time")]:
        bound = run._keep_yield_cap(plan, memory, text)
        turn = asyncio.run(run._execute_plan_action(text, {"conversation_memory": memory}, bound))
        assert "1,700,000" in turn["fast_answer"]
    assert calls[-1] == {"limit": 3, "beds": 0, "ready_cap": (1700000, False)}
    assert not memory.active_candidates
    assert memory.get_dialogue_state()["action"] == "area_rank"
    assert run._keep_yield_cap(base, memory, "Rank all areas") == base
    comparison = dict(requested_action="area_comparison", subject="area", result_positions=[1, 3])
    choice = run._bind_ranked_areas(comparison, memory, "Compare those areas")
    answer = run._ranked_area_comparison("Compare", memory, choice)["fast_answer"]
    assert "North" in answer and "West" in answer and "East" not in answer
    repeated = dict(choice, constraints=[{"field": "bedrooms", "operation": "set", "value": "0"},
                                         {"field": "budget_aed", "operation": "lte", "value": "1700000"}])
    assert run._ranked_area_comparison("Compare", memory, repeated)["fast_answer"] == answer
    repeated["constraints"][0]["value"] = "1"
    assert run._ranked_area_comparison("Compare", memory, repeated) is None
    assert run._ranked_area_comparison("Different period", memory, dict(choice, months=6)) is None
    show = run._bind_ranked_areas(dict(requested_action="search", task_relation="switch"), memory, "Projects there")
    assert show["place"] == "North" and show["budget_aed"] == 1700000 and show["beds"] == 0
    implicit = run._bind_ranked_areas(dict(requested_action="search", task_relation="new", place="North"),
                                      memory, "Find homes in your pick")
    assert implicit["beds"] == 0 and implicit["budget_aed"] == 1700000
    other = dict(requested_action="search", task_relation="new", place="West")
    assert run._bind_ranked_areas(other, memory, "A fresh search") is other
    projects = dict(comparison, subject="shown_projects")
    assert run._bind_ranked_areas(projects, memory, "Compare these buildings") is projects
    assert run._bind_ranked_areas(dict(comparison, result_positions=[4]), memory, "Fourth")["_invalid_area_positions"]


def test_current_search_leases_use_exact_ids_and_leave_missing_values_open(monkeypatch):
    memory = ConversationMemory()
    memory.active_candidates = [{"name": "Previous", "key": "old"}]
    memory.set_dialogue_state({"action": "search", "beds": 3, "search_property_type": "townhouse"})
    rows = [{"name": "One", "key": "k1"}, {"name": "Two", "key": "k2"}]
    turn = run._fast_answer("Show", "Sale evidence", projects=rows)
    turn["structured_summary"]["search_page"] = {"more": False}
    calls = []
    def leases(keys, **scope):
        calls.append((keys, scope))
        return {"k2": {"median": 123456, "count": 12}}
    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    plan = dict(requested_action="search", evidence_sources=["catalog", "sales", "leases"], year=2025)
    with capture_evidence() as receipts:
        asyncio.run(run._attach_search_leases("Show", plan, turn, memory))
    assert calls == [(["k1", "k2"], dict(property_type="townhouse", bedrooms=3,
                                        date_from="2025-01-01", date_to="2026-01-01"))]
    assert receipts[-1]["data"]["rows"][1]["key"] == "k2"
    assert "| One | No matching records" in turn["fast_answer"]
    assert "| Two | AED 123,456 | 12 |" in turn["fast_answer"]
    assert turn["fast_answer"].startswith("Sale evidence") and turn["structured_summary"]["projects"] == rows


@pytest.mark.parametrize("fact_check,expected", [("pass", True), ("fail", False)])
def test_failed_repair_keeps_only_independently_safe_evidence(monkeypatch, fact_check, expected):
    from app.answers import response_validation as validation

    prepared = run._fast_answer("Compare", "Registered rents differ.")
    prepared.update(comparison_has_internal_evidence=True, response_judge_evidence={
        "retrieval_receipts": [{"source": "project_search_leases", "data": {"rows": [{"contracts": 4}]}}]})
    checks = {k: "pass" for k in validation.CHECKS}
    checks.update(facts=fact_check, completeness="fail")
    first = dict(verdict="PARTIAL", stage="response_generation", checks=checks)
    async def failed_repair(*args, trail, **kwargs):
        trail.update(first=first, second=dict(first, verdict="FAIL", checks={"facts": "fail"}),
                     repaired=({}, "Unsupported replacement", {}))
        return {}, None, {}, {"verdict": "FAIL"}
    monkeypatch.setattr(run, "_grade_and_correct_once", failed_repair)
    _, answer, _, status = asyncio.run(run._grade_and_correct("Compare", {}, {}, prepared, prepared["fast_answer"],
                                                             {}, "en", streaming=True))
    assert (status["verdict"] == "KEPT_WITH_CAVEAT") == expected
    assert (answer or "").startswith(prepared["fast_answer"]) == expected


def test_summary_distinguishes_budget_from_later_calculation_and_search_results():
    from app.answers.conversation_recall import render_recall

    memory = ConversationMemory()
    memory.turns = [{"intent_attempt": {
        "budget_statement": "I can invest AED 1.7m", "purchase_budget": 1700000,
        "compared_areas": ["East", "West"],
        "shortlist": dict(projects=["Sun", "Moon"], area="East", beds=0, ready=True, home_type="apartment")}},
        {"user_question": "Suppose I bought for AED 900,000", "intent_attempt": {"action": "calculate"}}]
    answer = render_recall(memory, {"recall_fields": ["budget", "history"], "deliverables": [{"kind": "scenario"}]})
    assert "1,700,000" in answer and "900,000" not in answer
    assert all(v in answer for v in ["Sun", "Moon", "studio", "East", "West", "vacancy"])


def test_summary_carries_the_source_rows_into_review():
    from app.answers.conversation_recall import render_recall

    rows = [{"project": "Park", "key": "NW_1", "contracts": 8,
             "median_annual_rent": 66000, "median_sale_12mo": 900000}]
    memory = ConversationMemory()
    memory.turns = [{"intent_attempt": {"shortlist": {
        "projects": ["Park"], "market_rows": rows, "home_type": "villa", "ready": True,
        "beds": 3, "area": "West", "rent_period": ["2025-01-01", "2025-12-31"]}}}]
    with capture_evidence() as receipts:
        answer = render_recall(memory, {"recall_fields": ["budget", "history"]})
    assert all(value in answer for value in ["66,000", "900,000", "8 contracts", "2025-12-31"])
    assert receipts[0]["source"] == "recalled_project_search"
    assert receipts[0]["data"]["rows"] == rows


def test_repeat_check_preserves_newly_verified_bedroom_scope(monkeypatch):
    memory = ConversationMemory()
    memory.turns = [{"user_question": "Rank areas for completed apartments", "answer": "Verified areas " * 50}]
    memory.set_dialogue_state({"action": "area_rank", "budget_aed": 2000000, "ready_only": True,
                               "last_result": {"communities": ["A", "B"], "metric": "gross_yield"}})
    calls = []
    async def prepare(*args, **kwargs):
        calls.append(memory.get_dialogue_state()["action"])
        memory.set_dialogue_state({**memory.get_dialogue_state(), "beds": 0})
        return {"use_fast": True, "fast_answer": "Verified areas " * 50 + "studio",
                "_ranked_areas": [{"place": "A"}, {"place": "B"}]}
    monkeypatch.setattr(run, "_prepare_chat_turn_once", prepare)
    result = asyncio.run(run._prepare_chat_turn("Now compare only studio apartments", {"conversation_memory": memory}, "en"))
    assert calls == ["area_rank"] and result["_ranked_areas"]
    assert memory.get_dialogue_state()["beds"] == 0
    plan = dict(requested_action="area_comparison", result_positions=[1, 2], subject="area",
                entities=[{"kind": "area", "name": "number two"}])
    assert run._bind_ranked_areas(plan, memory, "Compare one to number two")["_rank_selection"] == ["A", "B"]


@pytest.mark.parametrize("streaming", [False, True])
def test_writer_and_judge_receive_same_verified_market_rows(monkeypatch, streaming):
    from app.answers.response_validation import evaluation_payload
    from app.retrieval.evidence_capture import record_evidence

    market = {"scope": {"bedrooms": 2, "date_from": "2025-01-01", "date_to_exclusive": "2026-01-01"},
              "rows": [{"key": "CURRENT", "median": 82000, "contracts": 14}]}
    calls = []

    class Writer:
        async def generate_answer(self, **inputs):
            calls.append(inputs)
            return "Registered median annual rent was AED 82,000."

        async def stream_answer(self, **inputs):
            yield await self.generate_answer(**inputs)

    async def prepare(*args, **kwargs):
        record_evidence("project_search_leases", market)
        record_evidence("propai_rents", {"sample": [{"private_label": "Raw query sample"}]})
        return {**run._fast_answer("Rent?", ""), "use_fast": False, "context": "Market passage",
                "rag_chain": Writer()}

    monkeypatch.setattr(run, "_prepare_acot_turn", prepare)
    prepared, answer = asyncio.run(run._judged_candidate(
        "Rent?", {"_judge_staged": True}, "en", streaming=streaming))
    payload = evaluation_payload("Rent?", {}, prepared, answer, "en")
    assert calls[0]["market_evidence"] == [{"source": "project_search_leases", "data": market}]
    assert payload["evidence"]["market_evidence_given_to_writer"] == calls[0]["market_evidence"]
    assert calls[0]["context"] == "Market passage"


def test_retry_keeps_only_receipts_from_selected_attempt(monkeypatch):
    from app.retrieval.evidence_capture import record_evidence

    memory = ConversationMemory()
    memory.turns.append({"user_question": "Original search", "answer": "Prior evidence " * 20})
    attempts = iter(("DISCARDED", "ACCEPTED"))

    async def prepare(*args, **kwargs):
        key = next(attempts)
        record_evidence("project_search_scope", {"key": key})
        answer = "Prior evidence " * 20 if key == "DISCARDED" else "New search"
        return run._fast_answer("Search", answer)

    monkeypatch.setattr(run, "_prepare_acot_turn", prepare)
    working = {"conversation_memory": memory, "_judge_staged": True}
    prepared, answer = asyncio.run(run._judged_candidate("Find a different set of properties", working, "en"))
    assert answer == "New search"
    assert prepared["response_judge_evidence"]["retrieval_receipts"] == [
        {"source": "project_search_scope", "data": {"key": "ACCEPTED"}}]


def test_recall_supplies_grounded_quotes_older_than_judges_recent_turns():
    from app.answers.conversation_recall import render_recall

    memory = ConversationMemory()
    memory.turns = [{"user_question": "I prefer completed two-bedroom apartments."},
                    *({"user_question": "Other information"} for _ in range(7))]
    plan = {"recall_fields": ["preferences"], "recall_evidence": [
        {"field": "preferences", "turn": 1, "quote": "I prefer completed two-bedroom apartments"},
        {"field": "preferences", "turn": 2, "quote": "I prefer off-plan studios"},
    ]}
    with capture_evidence() as receipts:
        answer = render_recall(memory, plan)
    assert "I prefer completed two-bedroom apartments" in answer
    assert receipts == [{"source": "recalled_buyer_quotes", "data": {"quotes": [
        {"field": "preferences", "quote": "I prefer completed two-bedroom apartments"}]}}]


@pytest.mark.parametrize("lookup_fails", [False, True])
def test_search_preserves_sale_evidence_when_some_lease_rows_are_unavailable(monkeypatch, lookup_fails):
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "beds": 2, "search_property_type": "apartment"})
    rows = [{"name": "Verified", "key": "vp", "price_kind": "recent_sale", "price": 900000},
            {"name": "Unlinked", "price_kind": "recent_sale", "price": 850000}]
    turn = run._fast_answer("Show", "Confirmed sale prices.", projects=rows)
    turn["structured_summary"]["search_page"] = {"more": False}

    def leases(keys, **scope):
        assert keys == ["vp"]
        if lookup_fails:
            raise RuntimeError("test database unavailable")
        return {}

    monkeypatch.setattr(propai_catalog, "project_lease_comparison", leases)
    plan = {"requested_action": "search", "evidence_sources": ["sales", "leases"]}
    asyncio.run(run._attach_search_leases("Show", plan, turn, memory))
    primary, unresolved = turn["project_search_leases"]["rows"]
    assert unresolved["lease_status"] == "unresolved_project" and unresolved["contracts"] is None
    assert primary["lease_status"] == ("lookup_failed" if lookup_fails else "no_records")
    assert primary["contracts"] == (None if lookup_fails else 0)
    assert turn["fast_answer"].startswith("Confirmed sale prices.")
    assert turn["structured_summary"]["projects"] == rows
