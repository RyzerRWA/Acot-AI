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


def test_a_named_property_type_or_no_bedrooms_is_left_as_asked():
    offices = {"filters": [{"field": "bedrooms", "op": "eq", "value": "0"},
                           {"field": "property_type", "op": "eq", "value": "Office"}]}
    assert not tools._homes_only(offices) and len(offices["filters"]) == 2
    whole_area = {"filters": [], "group_by": ["property_type"]}
    assert not tools._homes_only(whole_area) and whole_area["filters"] == []
