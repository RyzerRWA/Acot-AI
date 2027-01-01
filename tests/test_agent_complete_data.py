"""Complete, correct data over speed: weak name matches ask first, failed lookups are tried again, and a lookup that
never finishes is named in the answer instead of being silently left out."""
import asyncio
from types import SimpleNamespace as NS

import app.agent.loop as loop
import app.agent.tools as tools
import app.retrieval.name_resolver as names


def _reply(content=None, calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


def _agent(monkeypatch, tool):
    rounds = {"n": 0}

    async def fake_chat(llm, messages, tools=True):
        rounds["n"] += 1
        if rounds["n"] == 1:
            return _reply(calls=[NS(id="c1", function=NS(name="records_query", arguments="{}"))])
        return _reply("**Median rent: AED 85,500.**")

    monkeypatch.setattr(loop, "_chat", fake_chat)
    monkeypatch.setattr(loop, "run_tool", tool)
    monkeypatch.setattr(loop, "unsupported_numbers", lambda answer, ctx: [])
    return asyncio.run(loop.run_agent("1-bed rent in Dubai Marina?", NS(turns=[], turn_total=0), object()))


def test_a_failed_lookup_is_tried_once_more_and_its_data_is_used(monkeypatch):
    tries = []

    async def flaky(name, args, ctx):
        tries.append(name)
        if len(tries) == 1:
            return {"ok": False, "error": "OperationalError: connection reset", "retryable": True}
        return {"ok": True, "median_rent_aed": 85500}

    done = _agent(monkeypatch, flaky)
    assert tries == ["records_query", "records_query"]
    assert loop.UNFINISHED_NOTE not in done["answer"]


def test_a_lookup_that_never_finishes_is_named_never_silently_dropped(monkeypatch):
    monkeypatch.setattr(loop, "TOOL_SECONDS", 0.05)

    async def stuck(name, args, ctx):
        await asyncio.sleep(1)

    done = _agent(monkeypatch, stuck)
    assert done["answer"].endswith(loop.UNFINISHED_NOTE)


def test_a_lookup_that_keeps_failing_is_named_in_the_answer(monkeypatch):
    async def broken(name, args, ctx):
        return {"ok": False, "error": "PoolTimeout: no connection", "retryable": True}

    assert _agent(monkeypatch, broken)["answer"].endswith(loop.UNFINISHED_NOTE)


def test_a_complete_answer_has_no_note(monkeypatch):
    async def fine(name, args, ctx):
        return {"ok": True, "median_rent_aed": 85500}

    assert loop.UNFINISHED_NOTE not in _agent(monkeypatch, fine)["answer"]


def test_only_near_certain_spellings_are_used_without_asking():
    assert names.is_sure({"spelling": 0.97})      # "Dubai Hils Estate" -> Dubai Hills Estate
    assert names.is_sure({"spelling": 0.88})      # "Palm Jumeria" -> Palm Jumeirah
    assert not names.is_sure({"spelling": 0.77})  # "Zzyzx Gardens" -> Zazen Gardens: a different place
    assert not names.is_sure(None)


def _resolver(monkeypatch, spelling):
    monkeypatch.setattr(names, "resolve", lambda name: {"asked": name, "name": "ZAZEN GARDENS", "level": "project",
                                                         "spelling": spelling, "vector": 0.6})


def test_records_query_asks_about_a_weak_name_and_runs_no_query(monkeypatch):
    import app.retrieval.dld_query as engine

    _resolver(monkeypatch, 0.77)
    monkeypatch.setattr(engine, "compile_spec", lambda *a, **k: (_ for _ in ()).throw(AssertionError("query ran")))
    out = asyncio.run(tools._records_query({"mode": "aggregate", "places": ["Zzyzx Gardens"]}, {}))
    assert out["empty"] and out["did_you_mean"] == [{"asked": "Zzyzx Gardens", "closest_in_records": "Zazen Gardens"}]


def test_records_query_uses_a_near_certain_name_and_says_so(monkeypatch):
    import app.retrieval.dld_query as engine
    import app.database.postgres as pg

    _resolver(monkeypatch, 0.95)
    seen = {}

    def compile_spec(spec, today):
        seen["places"] = spec["places"]
        return "select 1", ()

    monkeypatch.setattr(engine, "compile_spec", compile_spec)
    monkeypatch.setattr(engine, "describe", lambda spec, today: "scope")
    monkeypatch.setattr(engine, "_with_other_table", lambda spec, today, rows, sql: (rows, None))
    monkeypatch.setattr(pg, "fetch", lambda sql, params=(): [{"metric_1_median_amount": 1}])
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    out = asyncio.run(tools._records_query({"mode": "aggregate", "places": ["Zazen Gardns"]}, {}))
    assert seen["places"] == ["ZAZEN GARDENS"]
    assert out["name_matched"] == [{"asked": "Zazen Gardns", "stored": "ZAZEN GARDENS"}]


def test_search_projects_asks_about_a_weak_name(monkeypatch):
    _resolver(monkeypatch, 0.77)
    out = asyncio.run(tools._search_projects({"place": "Zzyzx Gardens"}, {}))
    assert out["did_you_mean"][0]["closest_in_records"] == "Zazen Gardens"


def test_the_query_engine_never_uses_a_weak_name_on_its_own(monkeypatch):
    from app.retrieval import dld_query as engine

    _resolver(monkeypatch, 0.77)
    used = []
    monkeypatch.setattr(engine, "_names_in_window", lambda *a: {"master_project_prop_ai": [], "area_name_prop_ai": []})
    monkeypatch.setattr(engine, "_community_values", lambda raw, known, table: used.append(raw) or None)
    monkeypatch.setattr(engine, "_district_values", lambda raw, known: None)
    table = next(iter(engine.TABLES.values()))
    try:
        engine._places_clause(["Zzyzx Gardens"], table, "2026-01-01", "2026-12-31")
    except Exception:
        pass
    assert used and used[0] == "Zzyzx Gardens"


def test_a_bedroom_question_counts_homes_never_offices_or_shops():
    studio = {"filters": [{"field": "bedrooms", "op": "eq", "value": "0"}]}
    assert tools._homes_only(studio)
    assert studio["filters"][-1] == {"field": "property_type", "op": "in", "value": tools.HOME_TYPES}
    by_bedrooms = {"filters": [], "group_by": ["bedrooms"]}
    assert tools._homes_only(by_bedrooms)


def test_a_rent_query_drops_status_and_still_runs(monkeypatch):
    import app.retrieval.dld_query as engine
    import app.database.postgres as pg

    seen = {}

    def compile_spec(spec, today):
        seen["table"] = spec["table"]
        seen["filters"] = list(spec.get("filters") or [])
        seen["group_by"] = list(spec.get("group_by") or [])
        return "select 1", ()

    monkeypatch.setattr(engine, "compile_spec", compile_spec)
    monkeypatch.setattr(engine, "describe", lambda spec, today: "scope")
    monkeypatch.setattr(engine, "_with_other_table", lambda spec, today, rows, sql: (rows, None))
    monkeypatch.setattr(pg, "fetch", lambda sql, params=(): [{"metric_1_median_annual_rent": 85000}])
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    out = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "rents", "places": [],
        "filters": [{"field": "status", "op": "eq", "value": "ready"}],
        "group_by": ["status"], "metrics": [{"fn": "median", "field": "annual_rent"}],
    }, {}))
    assert seen["filters"] == []
    assert seen["group_by"] == []
    assert out["ok"] is True
    assert "no ready/off-plan status" in out["note"]


def test_off_plan_rents_are_empty_not_a_failed_lookup():
    out = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "rents",
        "filters": [{"field": "status", "op": "eq", "value": "off-plan"}],
    }, {}))
    assert out["ok"] is True and out["empty"] is True
    assert "no registered rent" in out["note"]


def test_a_bad_query_spec_is_not_retried():
    bad = asyncio.run(tools.run_tool("records_query", {"table": "nope", "mode": "aggregate"}, {}))
    assert bad["ok"] is False and bad.get("retryable") is False


def test_a_named_property_type_or_no_bedrooms_is_left_as_asked():
    offices = {"filters": [{"field": "bedrooms", "op": "eq", "value": "0"},
                           {"field": "property_type", "op": "eq", "value": "Office"}]}
    assert not tools._homes_only(offices) and len(offices["filters"]) == 2
    whole_area = {"filters": [], "group_by": ["property_type"]}
    assert not tools._homes_only(whole_area) and whole_area["filters"] == []


def _records_mocks(monkeypatch, seen, rows):
    import app.retrieval.dld_query as engine
    import app.database.postgres as pg

    def compile_spec(spec, today):
        seen.append({"filters": list(spec.get("filters") or []), "group_by": list(spec.get("group_by") or []),
                     "table": spec.get("table")})
        return "select 1", ()

    monkeypatch.setattr(engine, "compile_spec", compile_spec)
    monkeypatch.setattr(engine, "describe", lambda spec, today: "scope")
    monkeypatch.setattr(engine, "_with_other_table", lambda spec, today, fetched, sql: (fetched, None))
    monkeypatch.setattr(pg, "fetch", lambda sql, params=(): rows.pop(0) if isinstance(rows, list) and rows and isinstance(rows[0], list) else rows)
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)


def test_a_studio_breakdown_counts_homes_and_keeps_shops_apart(monkeypatch):
    seen = []
    _records_mocks(monkeypatch, seen, [{"bedrooms": 0, "metric_1_count_none": 12}])
    studios = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "sales", "places": [],
        "filters": [{"field": "bedrooms", "op": "eq", "value": "0"}],
        "metrics": [{"fn": "count", "field": "none"}],
    }, {"question": "How many studios sold in International City?"}))
    assert {"field": "property_type", "op": "in", "value": tools.HOME_TYPES} in seen[0]["filters"]
    assert "shops" in (studios.get("note") or "").lower() or studios.get("homes_only")

    seen.clear()
    _records_mocks(monkeypatch, seen, [{"bedrooms": 0, "property_type": "Shop", "metric_1_count_none": 4}])
    mixed = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "sales", "places": [],
        "group_by": ["bedrooms"], "metrics": [{"fn": "count", "field": "none"}],
    }, {"question": "Compare studios, 1-beds and shops in International City"}))
    assert "property_type" in seen[0]["group_by"]
    assert not any(item.get("field") == "property_type" for item in seen[0]["filters"])
    assert "studio" in (mixed.get("note") or "").lower()


def test_new_and_renewal_rents_are_split_and_the_combined_median_is_kept(monkeypatch):
    seen = []
    grouped = [
        {"contract_type": "New", "metric_1_median_annual_rent": 70000, "metric_2_count_none": 40},
        {"contract_type": "Renew", "metric_1_median_annual_rent": 60000, "metric_2_count_none": 80},
    ]
    combined = [{"metric_1_median_annual_rent": 63000, "metric_2_count_none": 120}]
    _records_mocks(monkeypatch, seen, [grouped, combined])
    ctx = {"question": "France Cluster new versus renewal rents"}
    out = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "rents", "places": [],
        "metrics": [{"fn": "median", "field": "annual_rent"}, {"fn": "count", "field": "none"}],
    }, ctx))
    assert "contract_type" in seen[0]["group_by"]
    assert "contract_type" not in seen[1]["group_by"]
    assert ctx["contract_types_split"] is True
    assert out["all_contracts"][0]["metric_1_median_annual_rent"] == 63000
    assert out["new_vs_renewal"]["new_vs_renewal_pct"] == 16.67
    assert "not rent growth" in out["new_vs_renewal"]["meaning"]


def test_yield_rows_carry_the_per_sq_ft_basis(monkeypatch):
    import app.retrieval.dld_query as engine

    row = {"community": "FRANCE CLUSTER", "gross_yield_pct": 9.16, "rent_per_sqft": 63.0,
           "price_per_sqft": 688.0, "typical_price": 723000, "typical_annual_rent": 63000, "sales": 40, "rents": 50}
    monkeypatch.setattr(engine, "_yield_rows", lambda spec, today, floor=10: ([row], None))
    monkeypatch.setattr(engine, "describe", lambda spec, today: "scope")
    ctx = {"question": "France Cluster gross yield"}
    out = asyncio.run(tools._records_query({
        "mode": "yield", "table": "sales", "places": [], "group_by": ["community"],
    }, ctx))
    assert out["rows"][0]["yield_basis"] == "63.0 rent per sq ft / 688.0 price per sq ft"
    assert ctx["yield_rows"][0]["gross_yield_pct"] == 9.16
    assert "rent_per_sqft" in out["note"]


def test_project_details_keep_progress_date_and_both_handover_records(monkeypatch):
    import app.database.postgres as pg
    import app.retrieval.propai_catalog as catalog

    monkeypatch.setattr(catalog, "exact_project_candidates", lambda name: [{"key": "K1"}])
    monkeypatch.setattr(catalog, "agent_projects", lambda *a, **k: ([], None))
    monkeypatch.setattr(catalog, "project_payment_plans", lambda *a, **k: None)
    monkeypatch.setattr(pg, "fetch", lambda sql, params=(): [{
        "name": "Azizi Venice 14", "key": "K1", "master_project": "Azizi Venice", "area": "Dubai South",
        "developer": "Azizi", "status_group": "Under construction", "development_status": "Under construction",
        "offplan_status": "Off-Plan", "percent_completed": 30, "completion_date": "2026-12-31",
        "estimated_completion": "2027-09-30", "end_date": "2026-12-31",
        "last_inspection_date": "2026-06-22", "description": "",
    }])
    out = asyncio.run(tools._project_details({"name": "Azizi Venice 14"}, {}))
    project = out["projects"][0]
    assert project["progress_checked_on"] == "2026-06-22"
    assert project["planned_handover"] == "2026-12-31"
    assert project["estimated_handover"] == "2027-09-30"
    assert project["percent_completed"] == 30
    assert project["completed_on"] is None
    assert "30% as of 2026-06-22" in project["progress_note"]
    assert "different records" in project["handover_note"]


def test_a_bedroom_breakdown_keeps_unknown_rows_and_the_same_overall_total(monkeypatch):
    seen = []
    grouped = [
        {"bedrooms": 0, "metric_1_count_none": 40, "metric_2_avg_price": 338145},
        {"bedrooms": 1, "metric_1_count_none": 37, "metric_2_avg_price": 440092},
        {"bedrooms": None, "metric_1_count_none": 33, "metric_2_avg_price": 500000},
    ]
    overall = [{"metric_1_count_none": 110, "metric_2_avg_price": 433240}]
    _records_mocks(monkeypatch, seen, [grouped, overall])
    ctx = {"question": "France Cluster sales broken down by studio, one-bedroom and two-bedroom, plus overall figures"}
    out = asyncio.run(tools._records_query({
        "mode": "aggregate", "table": "sales", "places": [],
        "group_by": ["bedrooms"],
        "metrics": [{"fn": "count", "field": "none"}, {"fn": "avg", "field": "price"}],
    }, ctx))
    assert any(row.get("bedrooms") == "unknown" for row in out["rows"])
    assert out["overall"][0]["metric_1_count_none"] == 110
    assert out["bedroom_reconciliation"]["grouped_count"] == 110
    assert out["bedroom_reconciliation"]["counts_match"] is True
    assert {"field": "property_type", "op": "in", "value": tools.HOME_TYPES} in seen[0]["filters"]
    assert seen[1]["group_by"] == []


def test_the_user_sees_each_step_and_the_times_are_kept(monkeypatch):
    async def fine(name, args, ctx):
        return {"ok": True, "median_rent_aed": 85500}

    seen = []
    monkeypatch.setattr("app.core.progress._channel", NS(get=lambda: lambda step, detail: seen.append(detail)))
    done = _agent(monkeypatch, fine)
    assert seen == ["Checking registered sales and rents", "Writing your answer"]
    assert set(done["timing_ms"]) == {"agent_model", "agent_lookups", "agent_rewrite", "agent_cards"}
    # "agent" itself marks the old agent's answers (answer_writer), so it is never used as a name here
    assert "agent" not in done["timing_ms"]
