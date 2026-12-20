import asyncio
from datetime import date
import json
from types import SimpleNamespace

import pytest

import run
from app.answers import response_validation as validation, turn_resolve
from app.memory.conversation_memory import ConversationMemory
from app.retrieval.evidence_capture import capture_evidence, record_evidence, record_property_rows


def _grade(verdict="PASS", stage=None, **checks):
    return {"verdict": verdict, "stage": stage, "reason": "Review reason", "missing": [],
            "checks": {key: checks.get(key, "pass") for key in (*validation.CHECKS, *validation.QUALITY_CHECKS)}}


def _prepared(question, answer):
    prepared = run._fast_answer(question, answer)
    prepared["advice_kind"] = "recall"  # No data-through lookup in this test.
    return prepared


def _components(model=None):
    return {"conversation_memory": ConversationMemory(model)}


@pytest.mark.parametrize("second", ["PASS", "FAIL"])
def test_disputed_there_uses_latest_verified_sales_scope_without_requery(monkeypatch, second):
    from app.retrieval import propai_catalog as catalog

    first = _grade("FAIL", "conversation_context", context="fail")
    first["reason"] = "The earlier community was JVC."
    model = Model(first, _grade(second, "conversation_context", context="fail" if second == "FAIL" else "pass"))
    components = _components(model)
    memory = components["conversation_memory"]
    for area in ("JVC", "Damac Hills", "Dubai Marina", "JVC", "Arjan", "Meydan"):
        memory.set_dialogue_state({"action": "search", "place": area})
        memory.update(user_question=f"Browse projects in {area}", answer=area, retrieval_result={"_catalog_page": True})
    calls = []
    sale = {"project": "Example Heights", "date": "2026-11-23", "price": 930000}
    monkeypatch.setattr(catalog, "latest_sales", lambda **kw: calls.append(kw["place"]) or {"sales": [sale]})
    monkeypatch.setattr("app.answers.query_rewrite.extract_place", lambda text: None)

    async def prepare(question, working, language):
        trial = working["conversation_memory"]
        trial.set_dialogue_state({"action": "sales_list", "place": "Meydan", "catalog_place_level": "master"})
        turn = run._execute_sales_from_state(question, trial)
        turn["response_judge_router"] = {"requested_action": "sales_list", "subject": "area"}
        return turn

    async def unexpected_replan(*args, **kwargs):
        pytest.fail("A prior community must not replace an independently verified reference")

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", unexpected_replan)
    question = "Give me recent sales there."
    _, answer, _, status = asyncio.run(run._review_and_repair(question, components, memory, "en"))
    assert calls == ["Meydan"] and len(model.review_calls) == 2
    before, after = model.review_calls
    assert before["conversation"]["recent_turns_order"] == "newest_first"
    assert before["conversation"]["recent_turns"][0]["turns_ago"] == 1
    assert after["conversation"]["resolved_area_reference"]["area"] == "Meydan"
    assert before["candidate"] == after["candidate"] and before["evidence"] == after["evidence"]
    assert before["question"] == after["question"] == question
    if second == "PASS":
        assert "Meydan" in answer and "AED 930,000" in answer
    else:
        assert answer is None and status["verdict"] == "FAIL"


def test_sales_scope_dispute_does_not_lock_an_explicit_edit_or_wrong_query():
    memory = ConversationMemory()
    memory.set_dialogue_state({"action": "search", "place": "Meydan"})
    memory.update(user_question="Projects in Meydan", retrieval_result={"_catalog_page": True})
    receipt = {"place": "Meydan", "displayed_count": 1}
    turn = {"structured_summary": {"transactions": [{"price": 1100000}]},
            "response_judge_evidence": {"retrieval_receipts": [
                {"source": "recorded_sales_page_scope", "data": receipt}]}}
    assert validation.confirmed_sales_reference("What sold in JVC?", memory, turn) is None
    receipt["place"] = "JVC"
    assert validation.confirmed_sales_reference("What sold there recently?", memory, turn) is None


def test_computed_winners_for_an_edit_can_change_for_one_measure_only():
    from app.answers.finance_calc import comparison_result

    def comparison(metric, unit, expressions):
        return {"metric": metric, "unit": unit, "prefer": "higher", "options": [
            {"label": label, "current": current, "previous": previous}
            for label, (current, previous) in zip(("Flat A", "Flat B"), expressions)
        ]}

    text = "Flat A cost AED 800,000, rent AED 54,000, charges AED 11,000. Flat B cost AED 850,000, rent AED 60,000, charges AED 15,000. Change B charges to AED 19,000."
    plan = {"comparisons": [
        comparison("Net income", "AED", (("54000-11000", "54000-11000"), ("60000-19000", "60000-15000"))),
        comparison("Net yield", "%", (("(54000-11000)/800000*100", "(54000-11000)/800000*100"),
                                        ("(60000-19000)/850000*100", "(60000-15000)/850000*100"))),
    ]}
    answer = comparison_result(json.dumps(plan), text)
    assert "Net income** — Flat A leads (previously Flat B)" in answer
    assert "Net yield** — Flat A leads (unchanged)" in answer
    assert "AED 41,000" in answer and "5.38%" in answer
    assert "\n" not in comparison_result(json.dumps(plan), text, one_sentence=True)
    plan["comparisons"][0]["options"][1]["current"] = "60000-26000"
    assert comparison_result(json.dumps(plan), text) is None


def test_single_sentence_constraint_and_bilingual_number_equivalence():
    from app.answers.chat_language import _numbers
    from app.answers.market_evidence import evidence_limitation
    from app.answers.public_language import wants_one_sentence

    assert wants_one_sentence("इन शर्तों को एक वाक्य में बताइए।")
    assert wants_one_sentence("one sentence pls")
    assert not wants_one_sentence("give me the current price for a one-bedroom home")
    assert _numbers("AED १६ लाख और 2 bedrooms") == _numbers("AED 1.6m and two bedrooms")
    assert _numbers("AED 1.6m") != _numbers("AED 1.5m")
    answer = evidence_limitation("unit_availability", timing="this evening", one_sentence=True)
    assert "Recorded sales" in answer and answer.count(".") == 1


class Model:
    def __init__(self, *grades, repair="Verified answer."):
        self.grades = iter(grades)
        self.repair = repair
        self.review_calls = []
        self.repair_calls = []

    async def generate_structured(self, prompt, schema):
        self.review_calls.append(json.loads(prompt.split("Return only the requested JSON.\n", 1)[1]))
        return json.dumps(next(self.grades))

    async def generate(self, prompt):
        self.repair_calls.append(prompt)
        return self.repair


@pytest.mark.parametrize("verdict", ["PASS", "VALID_LIMITATION"])
def test_accepts_supported_verdicts(verdict):
    model = Model(_grade(verdict, facts="unverified" if verdict == "VALID_LIMITATION" else "pass"))
    payload = validation.evaluation_payload("Question", {}, {}, "Candidate", "en")
    result = asyncio.run(validation.review(payload, model.generate_structured))
    assert result["verdict"] == verdict


@pytest.mark.parametrize("bad_value", [{"facts": []}, {"facts": "fail"}])
def test_malformed_and_internally_inconsistent_grades_cannot_pass(bad_value):
    model = Model(_grade(**bad_value))
    payload = validation.evaluation_payload("Question", {}, {}, "Candidate", "en")
    grade = asyncio.run(validation.review(payload, model.generate_structured))
    assert grade is None if isinstance(bad_value["facts"], list) else grade["verdict"] == "FAIL"


def test_deterministic_checks_overrule_a_false_acceptance():
    summary = {"transactions": [
        {"price": 700_000, "date": "2026-11-04", "bedrooms": 2},
        {"price": 501_000, "date": "2026-10-01", "bedrooms": 0},
    ]}
    route = {"requested_action": "sales_list", "beds": 0, "month": 10, "year": 2026, "record_limit": 1,
             "constraints": [{"field": "budget_aed", "operation": "lt", "value": "AED 700,000"}]}
    payload = validation.evaluation_payload(
        "One studio sale below AED 700,000 in October 2026", {},
        {"structured_summary": summary, "response_judge_router": route}, "Latest sale records", "en",
    )
    assert len(payload["deterministic"]["conflicts"]) == 4
    model = Model(_grade("PASS"))
    result = asyncio.run(validation.review(payload, model.generate_structured))
    assert result["verdict"] == "FAIL" and result["stage"] == "data_retrieval"


@pytest.mark.parametrize("bad", [
    "The off-plan home needs AED 240,000 in net rent during the wait.",
    "The ready home needs AED 120,000 per month and AED 10,000 per year.",
    "AED 120,000 per year, assuming rent starts at handover.",
    "The break-even rent cannot be determined from these figures.",
])
def test_handover_role_errors_override_false_pass_and_cannot_be_kept(bad):
    evidence = {"financial_scenario": {"kind": "handover_break_even", "scenario_results": {
        "annual_net_rent_threshold_aed": "120000", "monthly_net_rent_threshold_aed": "10000"}}}
    good = "The ready home needs AED 10,000 per month or AED 120,000 per year until handover."
    prepared = {"response_judge_evidence": evidence, "response_judge_router": {"requested_action": "calculate"}}
    assert not validation.deterministic_conflicts(prepared, good)
    payload = validation.evaluation_payload("What net rent covers the premium?", {}, prepared, bad, "en")
    verdict = asyncio.run(validation.review(payload, Model(_grade()).generate_structured))
    assert verdict["verdict"] == "FAIL" and verdict["stage"] == "calculation"
    assert not validation.keep_with_caveat(verdict, prepared, bad, payload["question"])


def test_cashflow_sign_and_previous_scenario_are_distinct():
    evidence = {"financial_scenario": {"kind": "purchase_cash_scenario", "scenario_results": {
        "monthly_cash_flow_aed": "-320"}}}
    prepared = {"response_judge_evidence": evidence}
    assert validation.deterministic_conflicts(prepared, "Your monthly surplus is AED 320.")
    assert not validation.deterministic_conflicts(prepared, "Your monthly shortfall is AED 320.")
    assert not validation.deterministic_conflicts({}, "Your monthly surplus is AED 320.")


def test_compared_rents_are_bound_to_their_project_and_corrected_without_retrieval():
    receipt = {"source": "scoped_project_market_comparison", "data": {
        "scope": {"projects": [{"name": "Bay House"}, {"name": "East Pier"}]},
        "lease_value_statistic": "median registered annual rent",
        "figures": [{"median": 93000, "count": 13}, {"median": 97000, "count": 18}]}}
    prepared = {"response_judge_evidence": {"retrieval_receipts": [receipt]}}
    table = "| Project | Median annual rent | Registered contracts |\n|---|---|---|\n"
    valid = table + "| East Pier | **AED 97,000** | 18 |\n| Bay House | AED 93,000 | 13 |"
    assert not validation.deterministic_conflicts(prepared, valid)
    for bad in (valid.replace("97,000", "93,000"), valid.replace("13", "18")):
        payload = validation.evaluation_payload("Compare rents.", {}, prepared, bad, "en")
        verdict = asyncio.run(validation.review(payload, Model(_grade()).generate_structured))
        assert verdict["verdict"] == "FAIL" and verdict["stage"] == "response_generation"
    missing = valid.replace("AED 97,000", "Unavailable")
    assert validation.deterministic_conflicts(prepared, missing)
    receipt["data"]["figures"][1]["median"] = None
    assert not validation.deterministic_conflicts(prepared, missing)


def test_page_cursor_is_only_relabelled_for_a_verified_restart():
    prior = {"state": {"action": "search", "exclude_names": ["Lake House"], "areas_remove": ["Hill"]}}
    page = {"mode": "first_page_after_filter_change", "excluded_project_keys": []}
    receipt = {"source": "project_search_scope", "data": {"pagination": page}}
    prepared = {"structured_summary": {"search_page": {"more": False}},
                "response_judge_evidence": {"retrieval_receipts": [receipt]}}
    def state():
        return validation.evaluation_payload("Increase my budget", prior, prepared, "Results", "en")["conversation"]["state"]
    assert state() == {"action": "search", "previous_page_names": ["Lake House"], "areas_remove": ["Hill"]}
    assert prior["state"]["exclude_names"] == ["Lake House"]
    page["excluded_project_keys"] = ["explicit-id"]
    assert state() == prior["state"]
    page.update(mode="next_page", excluded_project_keys=[])
    assert state() == prior["state"]


def test_community_and_recommendation_comparison_conflicts():
    receipt = {"source": "area_market_comparison", "data": {
        "sales_rows": [{"area": "West", "median_sale_price": 1900000, "sales_count": 90}]}}
    prepared = {"response_judge_evidence": {"retrieval_receipts": [receipt]}}
    answer = "| Community | Median sale price |\n|---|---|\n| West | AED 1,900,000 |"
    assert not validation.deterministic_conflicts(prepared, answer)
    assert validation.deterministic_conflicts(prepared, answer.replace("1,900,000", "1,800,000"))
    projects = [{"project": name, "sales": {"median_aed": value, "count": count, "statistic": "median",
                                           "window_months": 12, "bedrooms": 1}}
                for name, value, count in [("East Pier", 1150000, 20), ("Bay House", 990000, 32)]]
    receipt.update(source="recommendation_project_cohorts", data={"projects": projects, "scope": {"budget_aed": 1400000}})
    checks = validation.evaluation_payload("Which is closer?", {}, prepared, "East Pier.", "en")["deterministic"]
    assert [x["budget_minus_median_aed"] for x in checks["recorded_price_gaps"]] == ["250000", "410000"]
    assert validation.deterministic_conflicts(prepared, "East Pier has a lower median than Bay House.")
    assert not validation.deterministic_conflicts(prepared, "East Pier has a higher median than Bay House.")
    projects[0]["sales"]["bedrooms"] = 2
    assert not validation.deterministic_conflicts(prepared, "East Pier has a lower median than Bay House.")


def test_catalog_scoped_price_and_studio_filters_and_registered_leases():
    filters = {"max_price": 690000, "strict_budget": True, "bedrooms": 0}
    shown = {"price": 690000, "bedroom_min": 0, "bedroom_max": 2}
    receipt = {"source": "project_search_scope", "data": {"filters": filters, "shown_projects": [shown]}}
    route = {"requested_action": "search", "beds": 0}
    prepared = {"structured_summary": {"search_page": {"bedrooms": 0}}, "response_judge_router": route,
                "response_judge_evidence": {"retrieval_receipts": [receipt]}}
    assert not validation.deterministic_conflicts(prepared, "Matches.")
    filters["exclusive_max_price"] = True
    shown["bedroom_min"] = 1
    assert len(validation.deterministic_conflicts(prepared, "Matches.")) == 2
    route["requested_action"] = "registered_rents"
    receipt.update(source="registered_rent_cohort", data=[{"beds": 1}])
    assert validation.deterministic_conflicts(prepared, "Studio.")
    receipt["data"][0]["beds"] = 0
    assert not validation.deterministic_conflicts(prepared, "Studio.")


def test_delegated_handover_corrects_once_with_verified_answer(monkeypatch):
    good = "The ready apartment needs AED 125,000 per year in net rent during the wait."
    bad = "The off-plan apartment needs AED 125,000 in annual rent during the wait."
    plan = dict(route="delegate", requested_action="calculate", calculation="handover_break_even",
                information_source="none", evidence_sources=["user_inputs"])
    assert run._input_only_calculation(plan)
    assert not run._input_only_calculation(dict(plan, evidence_sources=["leases"]))
    scenario = {"kind": "handover_break_even", "scenario_results": {"duration_months": "24"}}
    async def prepare(question, working, language):
        turn = _prepared(question, bad)
        turn.update(response_judge_router=plan, verified_calculation=True, _strategy_update=scenario,
                    response_judge_evidence={"verified_calculation": good})
        return turn
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    model = Model(_grade(), _grade())
    components = _components(model)
    _, answer, _, status = asyncio.run(run._review_and_repair(
        "What net rent is needed?", components, components["conversation_memory"], "en"))
    assert status["initial"] == "FAIL" and status["verdict"] == "PASS"
    assert answer == good and not model.repair_calls
    assert [p["candidate"] for p in model.review_calls] == [bad, good]
    assert all(p["evidence"]["verified_handler_evidence"]["financial_scenario"] == scenario for p in model.review_calls)


def test_deterministic_calculation_checks_match_translated_numbers():
    prepared = {"response_judge_evidence": {"verified_calculation": "Net income AED 45,000. Yield 5.36%."}}
    assert not validation.deterministic_conflicts(prepared, "AED ४५,००० और ५.३६%")
    assert validation.deterministic_conflicts(prepared, "AED ४५,००० और ६.३६%")


def test_receipts_are_request_scoped_and_strip_sensitive_fields():
    def collect():
        record_property_rows("select * from public.propai_projects", [
            {"name": "Tower D", "email": "private@example.org", "broker_id": 42},
        ])
        record_property_rows("select * from public.propai_sales")
        record_property_rows("select * from public.propai_brokers", [{"name": "Private broker"}])

    async def scenario():
        with capture_evidence() as outer:
            await asyncio.to_thread(collect)
            with capture_evidence() as inner:
                record_evidence("document", {"url": "https://files.example.org/plan.pdf?secret=33"})
            assert len(inner) == 1 and len(outer) == 2
        payload = validation.evaluation_payload("Question", {}, {
            "response_judge_evidence": {"retrieval_receipts": outer},
            "documents": [inner[0]["data"]],
        }, "Candidate", "en")
        evidence = json.dumps(payload["evidence"])
        assert "Tower D" in evidence and "plan.pdf" in evidence and payload["evidence"]["lookup_error"]
        assert all(secret not in evidence for secret in ("private@example.org", "broker_id", "secret=33", "Private broker"))

    asyncio.run(scenario())


def test_disabled_keeps_existing_answer_without_judge(monkeypatch):
    monkeypatch.delenv("ACOT_RESPONSE_JUDGE_ENABLED", raising=False)
    async def prepare(question, *_args):
        return _prepared(question, "Original pipeline answer.")

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    model = Model()
    result = asyncio.run(run.ask_acot("Original question", _components(model)))
    assert result["answer"] == "Original pipeline answer."
    assert not model.review_calls


def test_no_sse_or_voice_content_before_review_and_only_approved_text_after(monkeypatch):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "1")

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        sent = []
        model = Model(_grade("FAIL", "response_generation"), _grade())
        grade = model.generate_structured

        async def delay_first(prompt, schema):
            if not model.review_calls:
                started.set()
                await release.wait()
            return await grade(prompt, schema)

        model.generate_structured = delay_first
        components = _components(model)
        memory = components["conversation_memory"]
        memory.turns.append({"user_question": "I chose a mortgage", "answer": "Recorded preference."})

        async def prepare(question, working, _language):
            assert working["conversation_memory"] is not memory
            record_evidence("source", {"annual_rent": 42_000})
            prepared = _prepared(question, "Rejected answer")
            prepared.update(response_judge_router={"requested_action": "registered_rents"},
                            documents=[{"title": "Verified plan"}])
            return prepared

        monkeypatch.setattr(run, "_prepare_chat_turn", prepare)

        async def collect():
            async for item in run.stream_acot("What did this rent for?", components, mode="voice"):
                if item[0] != "progress":  # live steps carry no answer text
                    sent.append(item)

        task = asyncio.create_task(collect())
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not sent
        release.set()
        await task
        assert [event for event, _ in sent][0] == "meta"
        assert [event for event, _ in sent][-2:] == ["speech_done", "done"]
        assert "Rejected answer" not in json.dumps(sent)
        assert sent[-1][1]["answer"] == "Verified answer."
        assert "".join(data["text"] for event, data in sent if event == "delta").strip() == sent[-1][1]["answer"]
        assert sum(event == "speech" for event, _ in sent) == 1
        payload = model.review_calls[0]
        assert payload["question"] == "What did this rent for?"
        assert payload["conversation"]["recent_turns"][0]["user_question"] == "I chose a mortgage"
        assert payload["router"]["requested_action"] == "registered_rents"
        assert payload["evidence"]["documents"] == [{"title": "Verified plan"}]
        assert "42000" in json.dumps(payload["evidence"]["verified_handler_evidence"])
        assert len(model.review_calls) == 2 and len(model.repair_calls) == 1
        assert memory.turns[-1]["answer"] == "Verified answer."

    asyncio.run(scenario())


# FAIL with the area/filters check failed -> dead end; FAIL on wording only -> evidence-backed answer kept with a caveat.
@pytest.mark.parametrize("second_verdict,second_checks", [("PASS", {}), ("FAIL", {"entities_and_constraints": "fail"}), ("FAIL", {})])
def test_retrieval_retry_uses_existing_router_and_discards_first_attempt(monkeypatch, second_verdict, second_checks):
    model = Model(_grade("FAIL", "data_retrieval"), _grade(second_verdict, "data_retrieval", **second_checks))
    components = _components(model)
    memory = components["conversation_memory"]
    memory.set_dialogue_state({"place": "Town Square"})
    route_attempts = []

    async def reroute(question, trial, generate, *, review):
        assert trial.get_dialogue_state()["place"] == "Town Square"
        assert "data_retrieval" in review
        route_attempts.append(question)
        return {"place": "Remraam", "route": "area_sales"}

    async def prepare(question, working, _language, *, repair_decision=None):
        place = "Remraam" if repair_decision else "Wrong area"
        working["conversation_memory"].set_dialogue_state({"place": place})
        record_evidence("sale", {"place": place})
        return _prepared(question, f"{place} answer")

    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", reroute)
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    prepared, result = asyncio.run(run._validated_chat_turn("Show sales in Remraam.", components, "en"))
    assert route_attempts == ["Show sales in Remraam."]
    assert len(model.review_calls) == 2 and not model.repair_calls
    assert prepared["response_judge_status"]["repair_attempted"]
    assert "Wrong area" not in result["answer"]
    assert "Wrong area" not in json.dumps(model.review_calls[1])
    if second_verdict == "PASS":
        assert result["answer"] == "Remraam answer"
        assert memory.get_dialogue_state()["place"] == "Remraam"
    elif not second_checks:
        assert result["answer"].startswith("Remraam answer") and "could not be fully confirmed" in result["answer"]
        assert prepared["response_judge_status"]["verdict"] == "KEPT_WITH_CAVEAT"
        assert memory.get_dialogue_state()["place"] == "Remraam"
    else:
        assert "verify the requested records" in result["answer"]
        assert memory.get_dialogue_state()["place"] == "Town Square"
        assert not result["data"]["transactions"]
        assert not result.get("followups")


def test_rejected_claim_never_reaches_voice_stream_or_memory(monkeypatch):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "1")
    monkeypatch.setenv("ACOT_DLD_QUERY", "0")
    rejected = _grade("FAIL", "response_generation", facts="fail", faithfulness="fail", hallucinations="fail")
    model = Model(rejected, rejected, repair="The project includes a private marina.")
    components = _components(model)
    memory = components["conversation_memory"]
    memory.set_dialogue_state({"place": "Prior area"})

    async def prepare(question, working, language):
        working["conversation_memory"].set_dialogue_state({"place": "New area"})
        record_evidence("catalog", {"amenities": ["gym"]})
        return run._fast_answer(question, "Residents have a private beach.")

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)

    async def collect():
        return [item async for item in run.stream_acot("What facilities are included?", components, mode="voice")]

    events = asyncio.run(collect())
    assert len(model.review_calls) == 2 and len(model.repair_calls) == 1
    assert events[-1][0] == "done"
    assert "private beach" not in json.dumps(events) and "private marina" not in json.dumps(events)
    assert validation.KEEP_CAVEAT not in events[-1][1]["answer"]
    assert memory.get_dialogue_state()["place"] == "Prior area"
    assert "private marina" not in json.dumps(memory.turns, default=str)


def test_unavailable_judge_never_delivers_candidate(monkeypatch):
    async def prepare(question, *_args):
        return _prepared(question, "Unchecked output.")

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    components = _components(SimpleNamespace(generate=lambda: None))
    staged, response = asyncio.run(run._validated_chat_turn("Question", components, "en"))
    assert staged["response_judge_status"]["verdict"] == "UNAVAILABLE"
    assert "verify an answer" in response["answer"]
    assert "Unchecked output" not in json.dumps(response)


def test_expired_review_falls_back_without_waiting_for_the_judge(monkeypatch):
    async def prepare(question, *_args):
        return _prepared(question, "Unchecked output.")

    async def never_returns(*_args):
        await asyncio.Event().wait()

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(validation, "timeout_seconds", lambda: 0.01)
    monkeypatch.setattr(run, "_dld_query_rescue", _unexpected_recovery)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    model = Model()
    model.generate_structured = never_returns
    prepared, response = asyncio.run(asyncio.wait_for(
        run._validated_chat_turn("Question", _components(model), "en"), timeout=2,
    ))
    assert prepared["response_judge_status"]["verdict"] == "UNAVAILABLE"
    assert prepared["response_judge_status"]["reason"] == "review_timeout"
    assert "verify an answer" in response["answer"]
    assert "Unchecked output" not in json.dumps(response)


async def _unexpected_recovery(*args, **kwargs):
    pytest.fail("A missing judge verdict is not a request for new evidence")


@pytest.mark.parametrize("after_repair", [False, True])
def test_review_outage_stops_recovery_even_after_a_repair(monkeypatch, after_repair):
    async def prepare(question, *_args):
        return _prepared(question, "Unchecked output.")

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", _unexpected_recovery)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    grades = [_grade("FAIL", "response_generation")] if after_repair else []
    model = Model(*grades, None, repair="Unchecked repair.")
    staged, response = asyncio.run(run._validated_chat_turn("Question", _components(model), "en"))
    assert staged["response_judge_status"]["verdict"] == "UNAVAILABLE"
    assert len(model.review_calls) == 1 + int(after_repair)
    assert len(model.repair_calls) == int(after_repair)
    assert "Unchecked" not in json.dumps(response)


def test_verified_limitation_survives_judge_timeout_without_new_lookups(monkeypatch):
    text = "The route time has not been verified."

    async def prepare(question, *_args):
        record_evidence("commute_verification", {"live_route_verified": False})
        return {**run._fast_answer(question, text), "advice_kind": "commute_verification"}

    async def never_returns(*_args):
        await asyncio.Event().wait()

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", _unexpected_recovery)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    monkeypatch.setattr(validation, "timeout_seconds", lambda: 0.01)
    model = Model()
    model.generate_structured = never_returns
    staged, response = asyncio.run(run._validated_chat_turn("Check my commute", _components(model), "en", streaming=True))
    assert staged["response_judge_status"]["verdict"] == "VALID_LIMITATION"
    assert response["answer"] == text


@pytest.mark.parametrize("stalled_stage", ["records", "public"])
def test_recovery_deadline_keeps_verified_answer_and_stops_stalled_lookup(monkeypatch, stalled_stage):
    text = "The project is listed. Opening hours are unconfirmed."
    attempts = []

    async def prepare(question, *_args):
        return run._fast_answer(question, text)

    async def records(*_args):
        attempts.append("records")
        if stalled_stage == "records":
            await asyncio.Event().wait()

    async def public(*_args):
        attempts.append("public")
        await asyncio.Event().wait()

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", records)
    monkeypatch.setattr(run, "_public_search_turn", public)
    monkeypatch.setattr(validation, "timeout_seconds", lambda: 0.1)
    model = Model(_grade("VALID_LIMITATION"))
    staged, response = asyncio.run(asyncio.wait_for(
        run._validated_chat_turn("What are the opening hours?", _components(model), "en", streaming=True), timeout=2,
    ))
    assert attempts == (["records"] if stalled_stage == "records" else ["records", "public"])
    assert staged["response_judge_status"]["verdict"] == "VALID_LIMITATION"
    assert "_review_deadline" not in staged["response_judge_status"]
    assert response["answer"] == text


def test_secondary_review_unavailable_retains_original_without_public_lookup(monkeypatch):
    from app.retrieval import dld_query

    text = "Rent could not be confirmed."

    async def prepare(question, *_args):
        return run._fast_answer(question, text)

    async def records(*args):
        return "Unreviewed rent."

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(dld_query, "answer", records)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    model = Model(_grade("VALID_LIMITATION"), None)
    staged, response = asyncio.run(run._validated_chat_turn("How much is rent?", _components(model), "en", streaming=True))
    assert len(model.review_calls) == 2
    assert staged["response_judge_status"]["verdict"] == "VALID_LIMITATION"
    assert response["answer"] == text


def test_genuine_gap_can_still_use_reviewed_public_evidence(monkeypatch):
    from app.retrieval import dld_query, web_context

    calls = []
    text = "The operator lists weekday opening hours."

    async def prepare(question, *_args):
        return run._fast_answer(question, "Opening hours are unconfirmed.")

    async def records(*args):
        calls.append("records")
        return None

    def public(question, known=None):
        calls.append(("public", known))
        return {"text": text, "sources": [["Operator", "https://example.org/hours"]]}

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(dld_query, "answer", records)
    monkeypatch.setattr(web_context, "public_answer", public)
    combined = "Public sources: the operator lists weekday opening hours."
    model = Model(_grade("VALID_LIMITATION"), _grade("PASS"), repair=combined)
    staged, response = asyncio.run(run._validated_chat_turn("What are the opening hours?", _components(model), "en", streaming=True))
    assert calls == ["records", ("public", "Opening hours are unconfirmed.")]
    assert text in model.repair_calls[0] and "Opening hours are unconfirmed." in model.repair_calls[0]
    assert len(model.review_calls) == 2
    assert model.review_calls[1]["candidate"] == combined
    assert staged["response_judge_status"]["resolution"] == "public_web_search"
    assert response["answer"] == combined


@pytest.mark.parametrize(("source", "searched"), [("public", True), ("registered_records", False), ("user", False)])
def test_approved_answer_fills_only_public_gaps_in_one_reply(monkeypatch, source, searched):
    from app.retrieval import web_context

    original = "Example Heights had 42 sales averaging AED 1,250,000. Its amenities are not in our records."
    merged = "Example Heights had 42 sales averaging AED 1,250,000. Public sources list a pool and a gym."
    lookups = []

    async def prepare(question, *_args):
        return _prepared(question, original)

    def public(question, known=None):
        lookups.append((question, known))
        return {"text": "The developer lists a pool and a gym.", "sources": [["Developer", "https://example.org/x"]]}

    first = {**_grade("PASS"), "unanswered": [{"part": "Example Heights amenities", "source": source}]}
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setenv("ACOT_DLD_QUERY", "0")
    monkeypatch.setattr(web_context, "public_answer", public)
    model = Model(first, _grade("PASS"), repair=merged)
    staged, response = asyncio.run(run._validated_chat_turn("Sales and amenities?", _components(model), "en", streaming=True))
    if not searched:
        assert lookups == [] and response["answer"] == original
        return
    assert lookups == [("Sales and amenities?\nAnswer only these parts: Example Heights amenities", original)]
    assert model.review_calls[1]["candidate"] == response["answer"] == merged
    assert staged["response_judge_status"]["resolution"] == "public_web_search"


def test_public_gap_is_still_filled_when_the_recovery_deadline_cut_the_first_search(monkeypatch):
    original = "No ready villas matched in our records."
    supplied = "No ready villas matched in our records. Advertised listings start at AED 1.1M (asking prices)."
    attempts = []

    async def prepare(question, *_args):
        return run._fast_answer(question, original)

    async def records(*_args):
        return None

    async def public(question, memory, working, language, status, answer, internal=None):
        attempts.append(status.get("public_gaps"))
        if len(attempts) == 1:
            await asyncio.Event().wait()
        return run._fast_answer(question, supplied), supplied, {**status, "resolution": "public_web_search"}

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", records)
    monkeypatch.setattr(run, "_public_search_turn", public)
    monkeypatch.setattr(validation, "timeout_seconds", lambda: 0.1)
    gap = {**_grade("VALID_LIMITATION"), "unanswered": [{"part": "Ready villa listings", "source": "public"}]}
    staged, response = asyncio.run(asyncio.wait_for(
        run._validated_chat_turn("Ready villas?", _components(Model(gap)), "en", streaming=True), timeout=2))
    assert attempts == [["Ready villa listings"], ["Ready villa listings"]]
    assert response["answer"] == supplied


@pytest.mark.parametrize("failed", ["completeness", "facts"])
def test_correct_but_incomplete_answer_is_completed_from_public_sources(monkeypatch, failed):
    from app.retrieval import web_context

    combined = "Example Heights 2-bedroom homes sold for a median AED 1,700,000. Public sources list two schools nearby."
    lookups = []

    async def prepare(question, *_args):
        return _prepared(question, "Example Heights 2-bedroom homes sold for a median AED 1,700,000.")

    def public(question, known=None):
        lookups.append(question)
        return {"text": "Two schools are nearby.", "sources": [["Guide", "https://example.org/schools"]]}

    partial = {**_grade("PARTIAL", "response_generation", **{failed: "fail"}),
               "unanswered": [{"part": "Family-friendly features near Example Heights", "source": "public"}]}
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", _unexpected_recovery if failed == "completeness" else _no_records)
    monkeypatch.setattr(web_context, "public_answer", public)
    model = Model(partial, partial, _grade("PASS"), repair=combined)
    staged, response = asyncio.run(run._validated_chat_turn("Family 2BR?", _components(model), "en", streaming=True))
    if failed == "facts":  # a wrong answer is never kept as Part A of a combined reply
        assert not any("Answer only these parts" in question for question in lookups)
        return
    assert lookups == ["Family 2BR?\nAnswer only these parts: Family-friendly features near Example Heights"]
    assert response["answer"] == combined
    assert staged["response_judge_status"]["resolution"] == "public_web_search"
    assert "partial_supplement" not in staged["response_judge_status"]


async def _no_records(*_args, **_kwargs):
    return None


def test_merge_that_drops_our_figures_keeps_labelled_sections():
    class Writer:
        async def generate(self, prompt):
            return "The project has a pool."

    internal = "Example Heights had 42 sales."
    text = asyncio.run(run._merge_public_answer("q", internal, "The developer lists a pool.", "en", Writer()))
    assert text == f"{internal}\n\n**From public sources**\nThe developer lists a pool."


def test_malformed_gap_list_never_voids_a_grade():
    grade = {**_grade("PASS"), "unanswered": [{"part": "Amenities", "source": "public"}, {"part": " "}, "x",
                                              {"part": "Sales", "source": "registered_records"}]}
    result = asyncio.run(validation.review(validation.evaluation_payload("Q", {}, {}, "C", "en"),
                                           Model(grade).generate_structured))
    assert result["verdict"] == "PASS"
    assert validation.public_gaps(result) == ["Amenities"]
    assert validation.public_gaps({**result, "verdict": "FAIL"}) == []


@pytest.mark.parametrize("verdict", ["PARTIAL", "FAIL", "VALID_LIMITATION"])
def test_public_candidate_must_pass_before_replacing_reviewed_limitation(monkeypatch, verdict):
    from app.retrieval import web_context

    original = "The gym is listed. Opening hours are unverified."

    async def prepare(question, *_args):
        return run._fast_answer(question, original)

    monkeypatch.setenv("ACOT_DLD_QUERY", "0")
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(web_context, "public_answer", lambda *_: {
        "text": "Only a partial public description.", "sources": [["Operator", "https://example.org/gym"]],
    })
    grade = _grade(verdict, None if verdict == "VALID_LIMITATION" else "response_generation")
    model = Model(_grade("VALID_LIMITATION"), grade)
    staged, response = asyncio.run(run._validated_chat_turn("What are the gym hours?", _components(model), "en", streaming=True))
    assert len(model.review_calls) == 2
    assert response["answer"] == original
    assert staged["response_judge_status"]["verdict"] == "VALID_LIMITATION"


@pytest.mark.parametrize("source", ["public", "records"])
def test_incomplete_recovery_cannot_replace_failed_candidate_or_commit_state(monkeypatch, source):
    from app.retrieval import dld_query, web_context

    calls = []
    partial = "Sales are available but rents were omitted."

    async def prepare(question, working, *_args):
        working["conversation_memory"].set_dialogue_state({"action": "search", "place": "New area"})
        return run._fast_answer(question, "Unsupported claim.")

    async def records(*_args):
        calls.append("records")
        if source == "records":
            record_evidence("dld_query", {"rows_returned": 1})
            return partial

    def public(_question, _known=None):
        calls.append("public")
        return {"text": partial, "sources": [["Source", "https://example.org/market"]]}

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(dld_query, "answer", records)
    monkeypatch.setattr(web_context, "public_answer", public)
    rejected = _grade("FAIL", "response_generation", facts="fail")
    model = Model(rejected, rejected, _grade("PARTIAL", "response_generation", completeness="fail"))
    components = _components(model)
    memory = components["conversation_memory"]
    memory.set_dialogue_state({"action": "search", "place": "Prior area"})
    staged, response = asyncio.run(run._validated_chat_turn("Compare these figures.", components, "en", streaming=True))
    assert calls == (["records"] if source == "records" else ["records", "public"])
    assert len(model.review_calls) == 3
    assert staged["advice_kind"] == "validation_limitation"
    assert partial not in response["answer"]
    assert memory.get_dialogue_state()["place"] == "Prior area"


@pytest.mark.parametrize("plan", [
    {"requested_action": "sales_list"},
    {"requested_action": "registered_rents"},
    {"route": "area_sales"},
    {"route": "registered_rents"},
    {"requested_metric": "registered_annual_rent"},
    {"requested_metric": "registered_rent"},
    {"requested_action": "data_freshness", "requested_metric": "latest_sale_record"},
    {"requested_action": "area_rank", "kind": "best_yield"},
    {"requested_action": "project_comparison", "requested_metric": "gross_yield"},
    {"requested_action": "area_comparison", "requested_metric": "recorded_sale_median"},
    {"actions": [{"requested_action": "project_detail"}, {"metric": "lease_count"}]},
    {"requested_metric": "latest_sale_date"},
    {"actions": [{"requested_action": "project_detail"}, {"evidence_sources": ["leases"]}]},
    {"requested_metrics": ["median_sale_price", "rental_contract_count"]},
])
def test_registered_scope_can_retry_internal_records_but_never_use_asking_prices(monkeypatch, plan):
    from app.retrieval import dld_query

    original = "I could not verify matching transactions."
    attempts = []

    async def prepare(question, *_args):
        return {**run._fast_answer(question, original), "response_judge_router": plan}

    async def records(*_args):
        attempts.append("records")

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(dld_query, "answer", records)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    model = Model(_grade("VALID_LIMITATION"))
    _, response = asyncio.run(run._validated_chat_turn("Check those figures.", _components(model), "en", streaming=True))
    assert attempts == ["records"]
    assert len(model.review_calls) == 1 and model.review_calls[0]["candidate"] == original
    assert response["answer"] == "Our records do not confirm matching transactions."


def test_customer_wording_reaches_judged_text_voice_and_memory(monkeypatch):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "1")
    model = Model(_grade("VALID_LIMITATION"))
    components = _components(model)
    original = "Annual rent was AED 87,000. I can’t determine net yield without annual costs."
    expected = "Annual rent was AED 87,000. To determine net yield, I need annual costs."

    async def prepare(question, working, language):
        return {**_prepared(question, original), "response_judge_router": _cash_plan()}

    async def collect():
        return [event async for event in run.stream_acot("What is my net yield?", components, mode="voice")]

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    events = asyncio.run(collect())
    assert len(model.review_calls) == 1 and model.review_calls[0]["candidate"] == original
    assert not model.repair_calls
    assert "".join(d["text"] for name, d in events if name == "delta") == expected
    assert "".join(d["text"] for name, d in events if name == "speech") == expected
    assert dict(events)["done"]["answer"] == expected
    assert components["conversation_memory"].turns[-1]["answer"] == expected


@pytest.mark.parametrize("decision", ["timeout", "malformed", "out_of_scope"])
def test_stream_distinguishes_failed_records_check_from_public_gap(monkeypatch, decision):
    from app.retrieval import dld_query, web_context

    original = "Opening hours are unconfirmed."
    public = "The operator confirms weekday opening hours."
    calls = []

    class RecordsModel(Model):
        async def generate_structured(self, prompt, schema):
            if schema != dld_query.spec_schema():
                return await super().generate_structured(prompt, schema)
            calls.append("records")
            if decision == "timeout":
                raise TimeoutError("Simulated records timeout")
            return "{}" if decision == "malformed" else json.dumps({"answerable": False})

    async def prepare(question, *_args):
        return run._fast_answer(question, original)

    def lookup(_question, _known=None):
        calls.append("public")
        return {"text": public, "sources": [["Operator", "https://example.org/hours"]]}

    async def stream():
        return [event async for event in run.stream_acot("When does the gym open?", _components(model))]

    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "1")
    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(web_context, "public_answer", lookup)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    merged = "Public sources: the operator confirms weekday opening hours."
    model = RecordsModel(_grade("VALID_LIMITATION"), _grade("PASS"), repair=merged)
    events = asyncio.run(stream())
    gap = decision == "out_of_scope"
    assert calls == (["records", "public"] if gap else ["records"])
    assert len(model.review_calls) == (2 if gap else 1)
    assert events[-1][0] == "done"
    delivered = "".join(event["text"] for kind, event in events if kind == "delta")
    assert delivered == events[-1][1]["answer"] == (merged if gap else original)


@pytest.mark.parametrize("plan", [
    {"requested_metric": "annual_rent", "evidence_sources": ["listings"]},
    {"requested_metric": "sale_price", "evidence_sources": ["user_inputs"]},
    {"requested_action": "local_amenity", "information_source": "market"},
])
def test_non_register_requests_are_not_mistaken_for_transactions(plan):
    assert not run._requires_registered_records(plan)


@pytest.mark.parametrize("failure", ["initial", "records", "compound"])
def test_lookup_error_is_not_a_public_information_gap(monkeypatch, failure):
    from app.retrieval import dld_query

    original = "The lookup could not be completed."

    async def prepare(question, *_args):
        prepared = run._fast_answer(question, original)
        if failure == "initial":
            record_property_rows("SELECT * FROM propai_projects")
        if failure == "compound":
            prepared["compound_execution_failures"] = [{"kind": "lookup_failed"}]
        return prepared

    async def records(*_args):
        if failure == "records":
            record_property_rows("SELECT * FROM propai_sales")

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(dld_query, "answer", records)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    model = Model(_grade("VALID_LIMITATION"))
    _, response = asyncio.run(run._validated_chat_turn("What is known?", _components(model), "en", streaming=True))
    assert response["answer"] == original


def test_verified_compound_part_is_preserved_when_another_part_is_unavailable(monkeypatch):
    original = "Registered median rent was AED 72,000. Service charges are unconfirmed."

    async def prepare(question, *_args):
        return {**run._fast_answer(question, original), "requested_action_coverage": [
            {"request": "rent", "status": "verified"}, {"request": "charges", "status": "unavailable"},
        ]}

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", _unexpected_recovery)
    monkeypatch.setattr(run, "_public_search_turn", _unexpected_recovery)
    model = Model(_grade("VALID_LIMITATION"))
    _, response = asyncio.run(run._validated_chat_turn("Rent and charges?", _components(model), "en", streaming=True))
    assert response["answer"] == original and len(model.review_calls) == 1


def test_weak_explanation_does_not_veto_a_correct_answer():
    payload = validation.evaluation_payload("Price?", {}, {}, "AED 500,000.", "en")
    model = Model(_grade("PASS", clarity="fail", explanation="fail", usefulness="fail"))
    result = asyncio.run(validation.review(payload, model.generate_structured))
    assert result["verdict"] == "PASS"


def test_limitations_follow_the_requested_metric_without_claiming_no_records():
    prepared = {"response_judge_router": {"requested_metric": "time_on_market"}}
    answer = validation.limitation(prepared, "data_retrieval", "en")
    assert "same unit" in answer and "completed sale date" in answer


def test_area_browse_limitation_does_not_request_a_listing():
    prepared = {"question": "Show me properties in Business Bay",
                "response_judge_router": {"requested_action": "search", "place": "Business Bay"}}
    answer = validation.limitation(prepared, "response_generation", "en")
    assert "project results for **Business Bay**" in answer and "listing" not in answer
    prepared["response_judge_router"]["requested_metric"] = "unit_availability"
    assert "dated listing" in validation.limitation(prepared, "response_generation", "en")


def test_plain_area_browse_with_matching_receipt_needs_no_model_review(monkeypatch):
    question = "Show me properties in Business Bay"
    answer = "- **Bay One**\n- **Bay Two**"
    prepared = run._fast_answer(question, answer)
    prepared["structured_summary"].update(search_page={"more": False}, catalog_place="Business Bay", project_total=20,
                                          projects=[{"id": "1", "name": "Bay One"}, {"id": "2", "name": "Bay Two"}])
    prepared["response_judge_router"] = {"requested_action": "search", "subject": "area", "task_relation": "new"}
    proof = {"filters": {"communities": ["Business Bay"], "catalog_place_level": "master"}, "matches": 20,
             "live_availability_checked": False}
    prepared["response_judge_evidence"] = {"retrieval_receipts": [{"source": "project_search_scope", "data": proof}]}

    async def unexpected_review(*_):
        pytest.fail("Verified catalog pages should not make a review call")

    monkeypatch.setattr(validation, "review", unexpected_review)
    _, delivered, _, status = asyncio.run(run._grade_and_correct(question, {}, {}, prepared, answer, {}, "en", streaming=True))
    assert delivered == answer and status["resolution"] == "verified_catalog_page"
    assert not validation.is_verified_area_browse(question + " with vacant apartments", prepared, answer, "en")
    assert not validation.is_verified_area_browse(question, prepared, answer + " Invented claim.", "en")
    proof["filters"]["max_price"] = 1_000_000
    assert not validation.is_verified_area_browse(question, prepared, answer, "en")


def test_judge_receives_transaction_dates_for_all_catalog_cards_with_large_descriptions():
    projects = [{"id": str(i), "name": f"Project {i}", "price": 1_000_000, "price_kind": "recent_sale",
                 "last_sold_on": f"2026-11-{i:02d}", "description": "Long description " * 800,
                 "photos": [f"image-{photo}" for photo in range(20)]} for i in range(1, 16)]
    prepared = {"structured_summary": {"search_page": {"more": False}, "projects": projects},
                "retrieval_result": {"structured_data": {"projects": projects}}}
    payload = validation.evaluation_payload("Show projects in an area", {}, prepared, "Projects", "en")
    rows = payload["evidence"]["displayed_and_structured"]["projects"]
    assert len(rows) == 15 and rows[-1]["last_sold_on"] == "2026-11-15"
    assert "description" not in rows[0] and "photos" in projects[0]


def test_rejected_sql_template_is_preserved_only_with_matching_typed_evidence():
    prepared = {
        "question": "Compare the two areas for net income.",
        "advice_kind": "net_income_comparison",
        "fast_answer": "The matched gross rents are equal. Net income needs verified costs.",
        "use_fast": True,
        "response_judge_evidence": {"retrieval_receipts": [{
            "source": "net_income_comparison", "data": {
                "rows": [{"area": "Motor City"}, {"area": "Sports City"}],
                "rent_statistic": "median", "lease_scope": "same project and bedrooms",
                "net_income_verified": False,
            },
        }]},
    }
    answer = prepared["fast_answer"]
    payload = validation.evaluation_payload(prepared["question"], {}, prepared, answer, "en")
    rejected = _grade("PARTIAL", "response_generation", facts="fail")
    assert validation.verified_template_verdict(prepared, answer, payload, rejected) == "VALID_LIMITATION"
    assert validation.verified_template_verdict(prepared, answer + " Invented detail.", payload, rejected) is None
    assert validation.verified_template_verdict(prepared, answer, payload, _grade("FAIL", "intent_routing")) is None
    assert validation.verified_template_verdict(
        prepared, answer, payload, _grade("FAIL", "data_retrieval", entities_and_constraints="fail"),
    ) is None
    prepared["response_judge_evidence"]["retrieval_receipts"].clear()
    assert validation.verified_template_verdict(prepared, answer, payload, rejected) is None


def test_service_charge_proof_overrides_only_a_judges_arithmetic_disagreement():
    from app.answers.finance_calc import verify_buyer_calculation

    question = "My annual service charge cap is AED 16000 annually, for 1180 chargeable sq ft. Check my maximum."
    decision = {"calculation": "service_charge_cap", "operands": [
        {"field": "annual_cap", "value": 16000, "basis": "AED 16000 annually"},
        {"field": "area_sqft", "value": 1180, "basis": "1180 chargeable sq ft"},
    ]}
    with capture_evidence() as receipts:
        answer = verify_buyer_calculation(question, decision)
    prepared = {**run._fast_answer(question, answer), "advice_kind": "calc", "verified_calculation": True,
                "response_judge_evidence": {"retrieval_receipts": receipts}}
    payload = validation.evaluation_payload(question, {}, prepared, answer, "en")
    reject = _grade("FAIL", "calculation", numbers="fail")
    assert "13.55" in answer and "15,989" in answer
    assert validation.verified_template_verdict(prepared, answer, payload, reject) == "PASS"
    assert validation.verified_template_verdict(prepared, answer.replace("13.55", "13.56"), payload, reject) is None
    assert validation.verified_template_verdict(
        prepared, answer, payload, _grade("FAIL", "calculation", entities_and_constraints="fail"),
    ) is None


def _cash_plan():
    return dict(route="buyer_calculation", requested_action="calculate", calculation="purchase_cash_scenario",
                information_source="none", evidence_sources=["user_inputs"], task_relation="continue",
                operands=[{"field": "mortgage_years", "value": 20, "basis": "20 years"}])


@pytest.mark.parametrize("verdict", ["FAIL", "VALID_LIMITATION"])
def test_input_calculation_does_not_trigger_market_rescue(monkeypatch, verdict):
    calls = []
    model = Model(_grade(verdict, "response_generation", completeness="fail") if verdict == "FAIL"
                  else _grade(verdict), _grade("FAIL", "calculation", numbers="fail"), repair="Incorrect result.")
    components = _components(model)
    memory = components["conversation_memory"]
    memory.finance_scenario = {"kind": "purchase_cash_scenario", "strategy_inputs": {"available_cash": "450000"}}
    async def prepare(question, working, language):
        turn = _prepared(question, "Please confirm the mortgage amount.")
        turn["response_judge_router"] = _cash_plan()
        return turn
    async def lookup(*args, **kwargs):
        calls.append("lookup")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", lookup)
    monkeypatch.setattr(run, "_public_search_turn", lookup)
    staged, response = asyncio.run(run._validated_chat_turn("Use 20 years.", components, "en", streaming=True))
    assert calls == []
    assert len(model.review_calls) == (2 if verdict == "FAIL" else 1)
    assert "Incorrect result" not in response["answer"]
    if verdict == "FAIL":
        assert staged["advice_kind"] == "validation_limitation"
        assert memory.finance_scenario["strategy_inputs"] == {"available_cash": "450000"}
    else:
        assert "confirm the mortgage amount" in response["answer"]


@pytest.mark.parametrize("fields", [
    {"calculation": "portfolio_split"},
    {"evidence_sources": ["user_inputs", "leases"]},
    {"evidence_sources": ["documents"]},
    {"secondary_actions": ["sales_list"]},
    {"actions": [{"requested_action": "registered_rents"}]},
    {"information_source": "catalog"},
    {"project": "Example"},
    {"requested_action": "recommend"},
])
def test_market_dependent_plans_retain_existing_recovery(fields):
    assert not run._input_only_calculation({**_cash_plan(), **fields})


@pytest.mark.parametrize("relation", ["continue", "new"])
def test_rejected_portfolio_edit_retains_only_accepted_scenario(monkeypatch, relation):
    model = Model(_grade("FAIL", "response_generation", completeness="fail"),
                  _grade("FAIL", "calculation", numbers="fail"), repair="AED 999")
    components = _components(model)
    memory = components["conversation_memory"]
    prior = dict(kind="portfolio_split", strategy_inputs={"total_budget": "4000000", "unit_count": "2"})
    memory.finance_scenario = prior
    async def prepare(q, working, language):
        turn = _prepared(q, "Revised budget AED 3,800,000")
        plan = dict(route="buyer_calculation", requested_action="calculate", calculation="portfolio_split",
                    task_relation=relation, budget_op="decrease",
                    operands=[dict(field="total_budget", basis="AED 200k", value=200000)])
        turn.update(response_judge_router=plan, verified_calculation=True,
                    _strategy_update=dict(kind="portfolio_split", strategy_inputs={"total_budget": "3800000"}),
                    response_judge_evidence={"verified_calculation": turn["fast_answer"]})
        return turn
    async def no_rescue(*args, **kwargs):
        return None
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", no_rescue)
    monkeypatch.setattr(run, "_public_search_turn", no_rescue)
    _, response = asyncio.run(run._validated_chat_turn("Reduce by AED 200k", components, "en", streaming=True))
    assert len(model.review_calls) == 2 and "999" not in response["answer"]
    assert model.review_calls[0]["evidence"]["verified_handler_evidence"]["financial_scenario"]["kind"] == "portfolio_split"
    assert memory.finance_scenario == (prior if relation == "continue" else None)


def test_input_calculation_preserves_evidence_across_repair(monkeypatch):
    rejected = _grade("PARTIAL", "data_retrieval", completeness="fail")
    answer = "The monthly payment is AED 5,000."
    model = Model(rejected, _grade(), repair=answer + " This assumes a fixed rate.")
    components = _components(model)
    scenario = {"kind": "purchase_cash_scenario", "strategy_inputs": {"mortgage_years": "20"},
                "scenario_results": {"monthly_payment_aed": "5000"}}
    replans = []
    async def prepare(question, working, language):
        turn = _prepared(question, answer)
        turn.update(response_judge_router=_cash_plan(), verified_calculation=True, _strategy_update=scenario,
                    response_judge_evidence={"verified_calculation": answer})
        return turn
    async def drift(*args, **kwargs):
        replans.append(True)
        return {"requested_action": "sales_list"}
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", drift)
    _, response = asyncio.run(run._validated_chat_turn("Use 20 years.", components, "en", streaming=True))
    assert not replans and len(model.review_calls) == 2
    assert response["answer"] == model.repair
    for payload in model.review_calls:
        evidence = payload["evidence"]["verified_handler_evidence"]
        assert evidence["financial_scenario"] == scenario
        assert evidence["verified_calculation"] == answer


def test_input_calculation_stream_rejects_changed_payment_then_reuses_last_accepted_state(monkeypatch):
    question = "Change the term to 20 years"
    model = Model(_grade("PARTIAL", "response_generation", completeness="fail"),
                  _grade("FAIL", "calculation", numbers="fail"), _grade(),
                  repair="Your monthly payment is AED 999.")
    components = _components(model)
    memory = components["conversation_memory"]
    memory.finance_scenario = {"kind": "purchase_cash_scenario", "strategy_inputs": {
        "available_cash": "600000", "deposit_pct": "25", "reserve_aed": "100000",
        "mortgage_rate_pct": "4.5", "mortgage_years": "25"}}
    calls = []
    async def prepare(q, working, language):
        plan = _cash_plan()
        turn = await run._execute_plan_action(q, working, plan)
        turn.update(response_judge_router=plan, response_judge_evidence={"verified_calculation": turn["fast_answer"]})
        return turn
    async def lookup(*args, **kwargs):
        calls.append("lookup")
    async def stream():
        events = [item async for item in run.stream_acot(question, components, language="en")]
        assert events[-1][0] == "done"
        assert "".join(data["text"] for event, data in events if event == "delta") == events[-1][1]["answer"]
        return events[-1][1]["answer"]
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "1")
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_dld_query_rescue", lookup)
    monkeypatch.setattr(run, "_public_search_turn", lookup)
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)
    first = asyncio.run(stream())
    assert "999" not in first and "9,489.74" not in first
    assert memory.finance_scenario["strategy_inputs"]["mortgage_years"] == "25"
    assert "9,489.74" in asyncio.run(stream())
    assert memory.finance_scenario["strategy_inputs"]["mortgage_years"] == "20"
    assert not calls and len(model.review_calls) == 3


def test_input_calculation_repair_cannot_change_to_market_records(monkeypatch):
    model = Model(_grade("FAIL", "intent_routing", relevance="fail"), _grade())
    components = _components(model)
    async def prepare(question, working, language, *, repair_decision=None):
        if repair_decision:
            return dict(_prepared(question, "Sales list"), response_judge_router=repair_decision)
        return dict(_prepared(question, "Incorrect answer."), response_judge_router=_cash_plan())
    async def drift(*args, **kwargs):
        return {"requested_action": "sales_list", "route": "area_sales"}
    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", drift)
    _, answer, _, status = asyncio.run(run._review_and_repair(
        "Use 20 years.", components, components["conversation_memory"], "en"))
    assert answer is None and status["repair_attempted"] and len(model.review_calls) == 1


def test_catalog_repair_cannot_replace_requested_homes_with_transactions(monkeypatch):
    model = Model(_grade("FAIL", "intent_routing", relevance="fail"))
    components = _components(model)
    memory = components["conversation_memory"]
    question = "Find one-bedroom apartments within my revised maximum."

    async def prepare(question, working, language):
        turn = run._fast_answer(question, "Unverified")
        turn["response_judge_router"] = {"requested_action": "search", "evidence_sources": ["catalog", "sales"]}
        return turn

    async def drift(*args, **kwargs):
        return {"requested_action": "sales_list", "route": "area_sales"}

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(turn_resolve, "resolve_contextual_turn", drift)
    _, answer, _, status = asyncio.run(run._review_and_repair(question, components, memory, "en"))
    assert answer is None and status["repair_attempted"]
    assert len(model.review_calls) == 1


def test_transaction_rescue_cannot_replace_catalog_results(monkeypatch):
    from app.retrieval import dld_query

    model = Model(_grade("PASS"))
    components = _components(model)
    memory = components["conversation_memory"]
    memory.last_understanding = {"requested_action": "search"}
    called = []

    async def transaction_page(*args):
        called.append(True)
        record_evidence("dld_query", {"spec": {"table": "sales", "mode": "rows", "group_by": []}})
        return "Five recorded sales"

    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(dld_query, "answer", transaction_page)
    result = asyncio.run(run._dld_query_rescue("List homes", memory, components, "en", {}, None))
    assert called and result is None and not model.review_calls


def test_sales_repair_resolves_developer_qualified_project(monkeypatch):
    from app.retrieval import propai_catalog

    monkeypatch.setattr(propai_catalog, "project_mention_candidates", lambda _: [
        {"name": "Test Tower", "developer": "Second Developer LLC"},
    ])
    monkeypatch.setattr(run, "_execute_sales_from_state", lambda question, memory: memory.get_dialogue_state())
    decision = {"requested_action": "sales_list", "subject": "named_project", "project": "Test Tower by Second Developer",
                "record_limit": 2}
    state = run._execute_reviewed_sales("Two recent sales", ConversationMemory(None), decision)
    assert state["place"] == "Test Tower" and state["limit"] == 2


def test_reviewed_sales_uses_the_structured_limit_and_preserves_original_question(monkeypatch):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Remraam", "beds": 1})

    def execute(question, working):
        assert question == "Show five sales there."
        state = working.get_dialogue_state()
        assert state["action"] == "sales_list" and state["place"] == "Town Square"
        assert state["limit"] == 5 and state["beds"] == 0 and state["month"] == 10
        assert state["budget_aed"] == 800_000 and state["strict_budget"]
        return {"verified": True}

    monkeypatch.setattr(run, "_execute_sales_from_state", execute)
    decision = {"requested_action": "sales_list", "route": "area_sales", "subject": "area",
                "information_source": "market", "place": "Town Square", "record_limit": 5, "beds": 0,
                "month": 10, "year": 2026, "budget_aed": 800_000,
                "constraints": [{"field": "budget_aed", "operation": "lt", "value": "800000"}]}
    assert run._execute_reviewed_sales("Show five sales there.", memory, decision)["verified"]


def test_reviewed_leases_use_half_open_calendar_bounds_and_selected_count(monkeypatch):
    from app.answers import rental_evidence

    def list_rents(areas, minimum, maximum, **filters):
        assert areas == ["Motor City"] and minimum == maximum == 1
        assert filters["limit"] == 2
        assert filters["contract_from"] == date(2026, 12, 1)
        assert filters["contract_before"] == date(2027, 1, 1)
        return {"listings": [{"title": "Apartment", "contract_start": "2026-12-03", "annual_rent_aed": 65_000}]}

    monkeypatch.setattr(rental_evidence.propai_catalog, "list_rents", list_rents)
    reply = rental_evidence.rental_evidence_answer(
        "Give the contracts.", ConversationMemory(None), registered_rents=True,
        selection={"place": "Motor City", "beds": 1, "year": 2026, "month": 12, "limit": 2},
    )
    assert "December 2026" in reply and "65,000" in reply
