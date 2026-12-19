import asyncio
import json

from app.answers.requirement_coverage import coverage_note, explicit_requirements


def test_coverage_uses_only_latest_quoted_requirements_and_checks_separate_parts():
    question = "Compare service charges and school walking distance. Cite the building report."
    plan = {"deliverables": [
        {"kind": "comparison", "quote": "service charges"},
        {"kind": "constraint", "quote": "school walking distance"},
        {"kind": "source", "quote": "building report"},
        {"kind": "source", "quote": "an earlier user detail"},
    ]}
    requirements = explicit_requirements(question, plan)
    note = coverage_note(requirements, "Service charges for both buildings are unavailable.")
    assert "service charges" not in note
    assert "school walking distance" in note and "building report" in note
    assert "an earlier user detail" not in note


def test_explicit_evidence_limit_does_not_trigger_a_duplicate_coverage_notice():
    question = "Give the typical rent and the floor-plan page for this layout."
    note = coverage_note(explicit_requirements(question), "The floor-plan page and dimensions are unverified.")
    assert note == ""


def test_coverage_note_matches_sse_delta_and_final_payload(monkeypatch):
    import run

    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")  # direct stream with a stub and no judge

    async def prepare(question, components, language):
        reply = run._fast_answer(question, "The typical annual rent is AED 75,000.")
        reply["requirements"] = explicit_requirements(question)
        return reply

    monkeypatch.setattr(run, "_prepare_chat_turn", prepare)
    monkeypatch.setattr(run, "_followup_questions", lambda _: [])
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    async def receive():
        return [event async for event in run.stream_acot("Give typical rent and the floor-plan page.", {})]

    events = asyncio.run(receive())
    displayed = "".join(item["text"] for kind, item in events if kind == "delta")
    final = next(item for kind, item in events if kind == "done")
    direct = asyncio.run(run.ask_acot("Give typical rent and the floor-plan page.", {}))
    assert "Document detail pending" in displayed
    assert displayed == final["answer"] == direct["answer"]


def test_semantic_plan_extracts_explicit_deliverables_in_existing_call():
    from app.answers.turn_resolve import resolve_contextual_turn

    calls = []

    async def model(prompt):
        calls.append(prompt)
        return json.dumps({"route": "delegate", "deliverables": [{"kind": "scenario", "quote": "downside case"}]})

    question = "Compare the options and show a downside case."
    decision = asyncio.run(resolve_contextual_turn(question, None, model))
    assert decision["route"] == "delegate"
    assert explicit_requirements(question, decision) == (("scenario", "downside case"),)
    assert len(calls) == 1


def test_verified_finance_dispatch_can_calculate_crossover_without_a_model():
    from app.answers.finance_calc import verified_finance_answer

    question = ("Purchase price is AED 800k, acquisition fees AED 40k, NOI AED 42k. The interest-only loan of "
                "AED 400k costs 3%. Compare yields and give the crossover rate.")
    answer = verified_finance_answer(question, None)
    assert "all-cash yield is 5.00%" in answer
    assert "financed cash-on-cash yield is 6.82%" in answer
    assert "break-even borrowing rate is 5.00%" in answer


def test_stock_share_uses_explicit_same_snapshot_counts_and_rejects_proxy_count():
    from app.answers.market_evidence import stock_share

    assert "10.00%" in stock_share("There were 250 eligible apartments and 25 were empty. Could I use lease renewals instead?", {"share_kind": "vacant"})
    assert stock_share("There were 250 eligible apartments and 25 leases. What percent were empty?", {"share_kind": "vacant"}) is None


def test_concurrent_turns_use_separate_requirement_decisions(monkeypatch):
    import run

    async def inner(question, _components, *, original_question, coverage_context):
        coverage_context["decision"] = {"deliverables": [{"kind": "constraint", "quote": original_question}]}
        await asyncio.sleep(0)
        return run._fast_answer(question, "Availability remains unverified.")

    monkeypatch.setattr(run, "_prepare_acot_turn_inner", inner)

    async def prepare():
        same_session = {}
        return await asyncio.gather(run._prepare_acot_turn("Allow a balcony", same_session),
                                    run._prepare_acot_turn("Require a study", same_session))

    first, second = asyncio.run(prepare())
    assert first["requirements"] == (("constraint", "Allow a balcony"),)
    assert second["requirements"] == (("constraint", "Require a study"),)


def test_returned_record_evidence_can_contradict_repeated_filter_words():
    from app.answers.requirement_coverage import Status, requirement_statuses

    quote = "recorded sales in Al Furjan under AED 1.2m, two bedrooms in October 2026"
    prepared = {"requested_place": "Al Furjan", "structured_summary": {
        "catalog_place": "Al Furjan", "transactions": [{"price": 1_300_000, "bedrooms": 2, "date": "2026-11-01"}],
    }}
    result, = requirement_statuses((("constraint", quote),), quote, prepared)
    assert result.status == Status.CONFLICT and "price" in result.evidence
    prepared["structured_summary"]["transactions"][0]["price"] = 1_100_000
    result, = requirement_statuses((("constraint", quote),), quote, prepared)
    assert result.status == Status.CONFLICT and "month" in result.evidence
    prepared["structured_summary"]["transactions"][0]["date"] = "2026-10-12"
    prepared["structured_summary"]["catalog_place"] = "Business Bay"
    result, = requirement_statuses((("constraint", quote),), quote, prepared)
    assert result.status == Status.CONFLICT and "area" in result.evidence


def test_calendar_dates_and_budget_normalization_cover_paraphrasing():
    from app.answers.requirement_coverage import Status, requirement_statuses

    statuses = list(requirement_statuses((("comparison", "with contract dates"), ("constraint", "under AED 1.4m")),
                                        "Signed on 2026-11-20. Price cap AED 1,400,000."))
    assert [status.status for status in statuses] == [Status.ADDRESSED, Status.ADDRESSED]


def test_shown_cards_cover_paraphrased_comparison_and_pick_only_when_present():
    from app.answers.requirement_coverage import Status, requirement_statuses

    prepared = {"structured_summary": {"comparison": True},
                "shown_comparison": {"compared_count": 3, "has_recommendation": True}}
    requirements = (("comparison", "Put the options you first suggested side by side"),
                    ("comparison", "Show how they stack up"),
                    ("comparison", "tell me which you would pick"),
                    ("comparison", "compare them on net rental yield"))
    statuses = list(requirement_statuses(requirements, "A comparison table with a recommendation.", prepared))
    assert [item.status for item in statuses] == [Status.VERIFIED] * 3 + [Status.UNVERIFIED]
    prepared["shown_comparison"]["has_recommendation"] = False
    pick, = requirement_statuses(requirements[2:3], "A comparison table.", prepared)
    assert pick.status == Status.UNVERIFIED


def test_verified_selection_answers_elliptical_match_request_but_not_an_extra_metric():
    prepared = {"sale_selection": {"limit": 2}, "structured_summary": {"transactions": [
        {"transaction_id": "a"}, {"transaction_id": "b"},
    ]}}
    answered = (("comparison", "Which two records fit those filters"),)
    extra = (("comparison", "Which two records fit those filters and what are the annual service charges"),)
    assert not coverage_note(answered, "The matching records are shown below.", prepared)
    assert "service charges" in coverage_note(extra, "The matching records are shown below.", prepared)
    prepared["structured_summary"]["transactions"][1]["transaction_id"] = "a"
    assert "Still to verify" in coverage_note(answered, "The matching records are shown below.", prepared)


def test_explained_availability_limit_does_not_hide_a_separate_evidence_request():
    prepared = {"evidence_limitation_metric": "unit_availability"}
    requirements = (("source", "Can recorded sales establish whether a flat is available for a viewing"),
                    ("source", "link to the building report"))
    reply = "A past transaction cannot establish current vacancy. You would need dated confirmation for the unit and a viewing time."
    note = coverage_note(requirements, reply, prepared)
    assert "recorded sales" not in note and "building report" in note
    assert "recorded sales" in coverage_note(requirements, "The flat is ready.", prepared)


def test_input_checklist_needs_operating_inputs_and_cannot_cover_a_source_request():
    prepared = {"question": "What inputs do I need to estimate its net yield? Cite its last annual service charge."}
    requirements = (("clarification", "What inputs do I need to estimate its net yield"),
                    ("source", "cite its last annual service charge"))
    reply = "To estimate it, collect the purchase price, expected annual rent and annual operating costs."
    note = coverage_note(requirements, reply, prepared)
    assert "inputs do I need" not in note and "last annual service charge" in note
    assert "inputs do I need" in coverage_note(requirements, "To estimate it, collect the purchase price.", prepared)


def test_sales_comparison_acknowledges_both_measures_but_not_an_extra_metric():
    prepared = {"structured_summary": {"comparison": True},
                "shown_comparison": {"compared_count": 2, "recorded_sales_basis": True}}
    covered = (("comparison", "the median price actually paid and the number of transactions for each"),)
    extra = (("comparison", "median sale prices and total sales count and service charges"),)
    answer = "The table has recorded prices and transaction totals."
    assert not coverage_note(covered, answer, prepared)
    assert "service charges" in coverage_note(extra, answer, prepared)


def test_existing_contextual_dso_alias_matches_actual_master_without_widening(monkeypatch):
    from app.retrieval import propai_catalog as catalog

    def fetch(_query, params):
        assert params[0] == ["DUBAISILICONOASIS", "SILICONOASIS"]
        return [{"label": "SILICON OASIS", "level": "master"}]

    monkeypatch.setattr(catalog, "fetch", fetch)
    assert catalog.exact_catalog_area("Dubai Silicon Oasis") == ("Dubai Silicon Oasis", "master")
    assert "SILICON OASIS" in catalog._expanded(["Dubai Silicon Oasis"])
    assert "NADD HESSA" not in catalog._expanded(["Dubai Silicon Oasis"])


def test_registration_specific_master_does_not_expand_project_catalog(monkeypatch):
    from app.retrieval import propai_catalog as catalog

    master = "INTERNATIONAL MEDIA PRODUCTION ZONE"
    calls = []

    def fetch(query, params):
        calls.append((query, params))
        return []

    monkeypatch.setattr(catalog, "fetch", fetch)
    catalog.latest_sales(place="Dubai Production City", bedrooms=0)
    catalog.count_sales(place="Dubai Production City", bedrooms=0, months=12)
    assert len(calls) == 2
    assert all("upper(btrim(master_project_prop_ai)) = %s" in query and params[:2] == (master, 0)
               for query, params in calls)
    assert master not in catalog._expanded(["Dubai Production City"])
