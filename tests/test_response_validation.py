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
            "checks": {key: checks.get(key, "pass") for key in validation.CHECKS}}


def _prepared(question, answer):
    prepared = run._fast_answer(question, answer)
    prepared["advice_kind"] = "recall"  # No data-through lookup in this test.
    return prepared


def _components(model=None):
    return {"conversation_memory": ConversationMemory(model)}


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


@pytest.mark.parametrize("second_verdict", ["PASS", "FAIL"])
def test_retrieval_retry_uses_existing_router_and_discards_first_attempt(monkeypatch, second_verdict):
    model = Model(_grade("FAIL", "data_retrieval"), _grade(second_verdict, "data_retrieval"))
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
    else:
        assert "verify an answer" in result["answer"]
        assert memory.get_dialogue_state()["place"] == "Town Square"
        assert not result["data"]["transactions"]
        assert not result.get("followups")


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
    model = Model()
    model.generate_structured = never_returns
    prepared, response = asyncio.run(run._validated_chat_turn("Question", _components(model), "en"))
    assert prepared["response_judge_status"]["verdict"] == "UNAVAILABLE"
    assert "verify an answer" in response["answer"]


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
