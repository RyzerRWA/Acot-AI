import asyncio
import json
from datetime import date
from types import SimpleNamespace

import pytest

from app.retrieval import dld_query

TODAY = date(2026, 12, 4)
NAMES = {  # DLD spellings as stored, per name column
    "master_project_prop_ai": ["JUMEIRAH VILLAGE CIRCLE", "JUMEIRAH VILLAGE TRIANGLE", "JUMERIAH BEACH RESIDENCE  - JBR",
                               "ARABIAN RANCHES", "ARABIAN RANCHES II", "SOBHA HARTLAND II"],
    "project_name_prop_ai": ["AZIZI VENICE", "AZIZI VENICE 15", "AZIZI VENICE 3", "AZIZI VENICE HEIGHTS PLAZA"],
    "building_name_prop_ai": ["AZIZI VENICE 15 - BUILDING B"],
    "area_name_prop_ai": ["AL BARSHA SOUTH FOURTH"],
}


@pytest.fixture(autouse=True)
def no_database(monkeypatch):
    monkeypatch.setattr(dld_query, "_names_in_window", lambda *a: NAMES)
    monkeypatch.setattr(dld_query, "_resolved", {"jvc": "Jumeirah Village Circle", "jvt": "Jumeirah Village Triangle",
                                                 "jbr": "Jumeirah Beach Residence"}.get)


def spec(**kw):
    base = {"answerable": True, "table": "sales", "places": [], "date_from": "2026-01-01", "date_to": "2026-12-05",
            "filters": [], "group_by": [], "metrics": [{"fn": "count", "field": "none"}], "mode": "aggregate",
            "order_by": "", "order_dir": "desc", "limit": 5}
    return {**base, **kw}


def place_values(place):
    _, params = dld_query.compile_spec(spec(places=[place]), TODAY)
    return [v for p in params if isinstance(p, list) for v in p]


def test_dld_project_followup_returns_verified_cards_with_unchanged_text(monkeypatch):
    import run
    from app.answers import response_validation
    from app.retrieval import propai_catalog
    from app.retrieval.evidence_capture import record_evidence

    text = "Oak Tower 14 (42 sales), Oak Tower 6 (21), and Oak Tower 7 (12)."
    rows = [{"project": f"OAK TOWER {number}"} for number in (14, 6, 7, 1)]
    requested_scope = spec(group_by=["project"], places=["Harbour District"])

    async def answer(*args):
        record_evidence("dld_query", {"spec": requested_scope, "rows": rows})
        return text

    async def review(*args):
        return {"verdict": "PASS"}

    def candidate(name, key, community):
        return {"name": name.title(), "catalog_key": key, "master_project": community}

    by_name = {
        "OAK TOWER 14": [candidate("Oak Tower 14", "wrong", "Harbour District II"),
                         candidate("Oak Tower 14", "first", "Harbour District (Marina)")],
        "OAK TOWER 6": [candidate("Oak Tower 6", "a", "Harbour District"),
                        candidate("Oak Tower 6", "b", "Harbour District")],
        "OAK TOWER 7": [candidate("Oak Tower 7", "second", "Harbour District")],
    }
    monkeypatch.setenv("ACOT_DLD_QUERY", "1")
    monkeypatch.setattr(dld_query, "answer", answer)
    monkeypatch.setattr(response_validation, "review", review)
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", by_name.__getitem__)
    memory = SimpleNamespace(
        last_understanding={"requested_action": "search"},
        llm_client=SimpleNamespace(generate_structured=lambda *a: None, generate=lambda *a: None),
    )
    prepared, delivered, _ = asyncio.run(run._dld_query_rescue(
        "Show me the projects", memory, {"conversation_memory": memory}, "en", {"verdict": "FAIL"}, None,
    ))
    assert delivered == text
    cards = prepared["structured_summary"]["projects"]
    assert [card["key"] for card in cards] == ["first", "second"]
    assert all(card.get("id") for card in cards)
    assert prepared["retrieval_result"]["structured_data"]["projects"] == cards
    requested_scope["group_by"] = ["community"]
    assert run._dld_project_list_cards([{"source": "dld_query", "data": {
        "spec": requested_scope, "rows": rows,
    }}], text, "search") == []


def test_ranked_area_project_list_uses_original_area_level_and_window(monkeypatch):
    import run
    from app.answers import turn_resolve
    from app.retrieval import propai_catalog

    def fetch(sql, parameters):
        assert "lower(area_name_prop_ai) = lower(%s)" in sql
        assert parameters == ["2025-12-11", "2026-12-11", "Harbour District"]
        return [{"project": "OAK TOWER", "metric_1_count_none": 42}]

    monkeypatch.setattr(turn_resolve, "market_today", lambda: date(2026, 12, 11))
    monkeypatch.setattr(dld_query, "fetch", fetch)
    monkeypatch.setattr(propai_catalog, "exact_project_candidates", lambda name: [{
        "name": "Oak Tower", "catalog_key": "oak", "area": "Harbour District",
    }])
    turn = run._ranked_area_project_list("Show me the projects", {
        "place": "Harbour District",
        "spec": spec(group_by=["dld_area"], date_from="2025-12-11", date_to="2026-12-11",
                     order_by="metric_1", order_dir="desc"),
    })
    assert "| OAK TOWER | 42 |" in turn["fast_answer"]
    assert "2025-12-11 to 2026-12-10" in turn["fast_answer"]
    assert [card["key"] for card in turn["structured_summary"]["projects"]] == ["oak"]


@pytest.mark.parametrize("question, edits, expected", [
    ("Which developments are in that area?", {"subject": "area"}, True),
    ("Which developments were responsible for those sales?", {
        "subject": "area", "entities": [{"kind": "area", "role": "reference", "name": "the leading community"}],
    }, True),
    ("Which developments are in Business Bay?", {
        "subject": "area", "entities": [{"kind": "area", "role": "reference", "name": "Business Bay"}],
    }, False),
    ("Can I see five projects there?", {"record_limit": 5, "place": "JLT"}, True),
    ("Show me the projects in JVC instead.", {"place": "Jumeirah Village Circle"}, False),
    ("Which of those are already completed?", {"ready": True}, False),
    ("Only the projects under AED 2 million.", {"budget_aed": 2_000_000}, False),
    ("Show projects from January.", {"month": 1}, False),
    ("Show me more projects.", {"result_mode": "advance"}, False),
    ("Show me the projects.", {"task_relation": "new"}, False),
])
def test_ranked_area_browse_uses_semantic_intent(question, edits, expected):
    import run

    decision = {"requested_action": "search", "task_relation": "switch", "standalone_question": question, **edits}
    assert run._uses_ranked_area_for_project_browse(decision, {"place": "Jumeirah Lakes Towers"}, question) is expected


def test_ranked_area_browse_accepts_copied_filters_only():
    import run

    ranked = {"place": "Business Bay", "spec": {
        "date_from": "2026-11-01", "date_to": "2026-12-01",
        "filters": [{"field": "property_type", "op": "eq", "value": "Apartment"}],
    }}
    question = "Which developments accounted for those sales?"
    decision = {"requested_action": "search", "task_relation": "continue", "home_type": "apartment",
                "month": 11, "year": 2026,
                "constraints": [{"field": "property_type", "operation": "set", "value": "apartment"}]}
    assert run._uses_ranked_area_for_project_browse(decision, ranked, question)
    assert not run._uses_ranked_area_for_project_browse({**decision, "month": 10}, ranked, question)
    assert not run._uses_ranked_area_for_project_browse({**decision, "month": None}, ranked, question)
    assert not run._uses_ranked_area_for_project_browse({**decision, "requested_action": "sales_list"}, ranked, question)


def test_ranked_area_project_count_is_not_a_count_of_individual_sales():
    import run

    plan = {"requested_action": "sales_list", "task_relation": "continue", "requested_metric": "recorded_sale_price"}
    ranked = {"place": "Business Bay"}
    browse = run._ranked_area_browse_decision(plan, ranked, "Which developments accounted for those sales? Give me five projects.")
    assert browse["requested_action"] == "search" and browse["record_limit"] == 5
    assert run._ranked_area_browse_decision(plan, ranked, "Show the latest five sales.") is plan
    assert run._ranked_area_browse_decision(plan, ranked, "Show three projects and give me ten individual sales.") is plan


def test_values_are_bound_parameters_never_sql():
    evil = "Yes'; drop table propai_sales; --"
    sql, params = dld_query.compile_spec(spec(places=["JVC"], filters=[{"field": "mortgage", "op": "eq", "value": evil}]), TODAY)
    assert "drop table" not in sql and evil in params and sql.count("%s") == len(params)


def test_places_match_dld_spellings():
    assert place_values("jvc") == ["JUMEIRAH VILLAGE CIRCLE"]
    assert place_values("JBR") == ["JUMERIAH BEACH RESIDENCE  - JBR"]  # typo and alias suffix in the register
    assert place_values("Sobha Hartland 2") == ["SOBHA HARTLAND II"]
    assert place_values("Arabian Ranches") == ["ARABIAN RANCHES"]  # II is a separate community


def test_numbered_phases_and_buildings_belong_to_the_project():
    values = place_values("Azizi Venice")
    assert {"AZIZI VENICE", "AZIZI VENICE 15", "AZIZI VENICE 3", "AZIZI VENICE 15 - BUILDING B"} <= set(values)
    assert "AZIZI VENICE HEIGHTS PLAZA" not in values


def test_unknown_place_matches_nothing():
    sql, _ = dld_query.compile_spec(spec(places=["Atlantis Moon"]), TODAY)
    assert "(false)" in sql


def test_compare_places_groups_by_requested_place():
    sql, params = dld_query.compile_spec(spec(places=["jvc", "jvt"], group_by=["place"],
                                              metrics=[{"fn": "median", "field": "price"}]), TODAY)
    assert "as place" in sql and "group by 1" in sql and sql.count("%s") == len(params)
    assert "jvc" in params and "jvt" in params  # labels for the two groups


def test_unknown_field_for_table_is_refused():
    with pytest.raises(ValueError):
        dld_query.compile_spec(spec(table="rents", filters=[{"field": "mortgage", "op": "eq", "value": "Yes"}]), TODAY)


def test_future_end_date_is_capped_at_today():
    _, params = dld_query.compile_spec(spec(date_to="2027-01-01"), TODAY)
    assert "2026-12-05" in params and "2027-01-01" not in params


def test_scope_is_plain_words():
    text = dld_query.describe(spec(filters=[{"field": "bedrooms", "op": "eq", "value": "0"}]), TODAY)
    assert "1 Jan 2026 to 4 Dec 2026" in text and "bedrooms is studio" in text


@pytest.mark.parametrize("table", ["sales", "rents"])
def test_community_alias_does_not_admit_suffix_projects_or_siblings(monkeypatch, table):
    names = {**NAMES, "project_name_prop_ai": ["OTHER JVC", "JUMEIRAH VILLAGE CIRCLE 2"],
             "building_name_prop_ai": ["A JVC"], "area_name_prop_ai": ["JUMEIRAH VILLAGE CIRCLE"],
             "master_project_prop_ai": ["JUMEIRAH VILLAGE CIRCLE", "JUMEIRAH VILLAGE CIRCLE 2"]}
    monkeypatch.setattr(dld_query, "_names_in_window", lambda *a: names)
    sql, args = dld_query.compile_spec(spec(table=table, places=["JVC", "Jumeirah Village Circle"]), TODAY)
    assert args == [["JUMEIRAH VILLAGE CIRCLE"], "2026-01-01", "2026-12-05"]
    assert "master_project_prop_ai = any" in sql and "area_name_prop_ai" not in sql
    names["master_project_prop_ai"] = []
    names["area_name_prop_ai"] = []
    assert place_values("JVC") == []


def test_district_retains_its_own_scope(monkeypatch):
    monkeypatch.setattr(dld_query, "_resolved", lambda _: "Jumeirah Village Circle")
    sql, args = dld_query.compile_spec(spec(places=["Al Barsha South Fourth"]), TODAY)
    assert "area_name_prop_ai = any" in sql and "master_project_prop_ai" not in sql
    assert args[0] == ["AL BARSHA SOUTH FOURTH"]


def test_abbreviation_requires_a_matching_full_community(monkeypatch):
    names = {**NAMES, "master_project_prop_ai": ["JUMEIRAH BEACH RESIDENCE - JBR", "UNRELATED - JBR"]}
    monkeypatch.setattr(dld_query, "_names_in_window", lambda *a: names)
    assert place_values("JBR") == place_values("Jumeirah Beach Residence") == ["JUMEIRAH BEACH RESIDENCE - JBR"]


def test_market_signals_accept_verified_compound_label(monkeypatch):
    from app.answers import area_comparison
    from app.retrieval import propai_catalog

    label = "Jumeirah Beach Residence - JBR"
    monkeypatch.setattr(propai_catalog, "exact_sales_area", lambda p: (label, "master") if p.upper() == label.upper() else None)
    monkeypatch.setattr(area_comparison, "market_signals", lambda scope: scope)
    assert area_comparison.community_market_signals("jbr") == (label, "master")


@pytest.mark.parametrize("op,value,expected", [
    ("eq", "JvC", ["JUMEIRAH VILLAGE CIRCLE"]),
    ("in", "JVC, JVT", ["JUMEIRAH VILLAGE CIRCLE", "JUMEIRAH VILLAGE TRIANGLE"]),
    ("ne", "JVT", ["JUMEIRAH VILLAGE TRIANGLE"]),
])
def test_explicit_community_filter_resolves_aliases(op, value, expected):
    sql, args = dld_query.compile_spec(spec(filters=[dict(field="community", op=op, value=value)]), TODAY)
    assert args[-1] == expected and ("<> all" in sql) == (op == "ne")


@pytest.mark.parametrize("period", ["month", "quarter", "year"])
@pytest.mark.parametrize("place_first", [True, False])
def test_chronological_comparisons_preserve_both_places(period, place_first):
    groups = ["place", period] if place_first else [period, "place"]
    request = spec(places=["jvc", "jvt"], group_by=groups)
    sql, args = dld_query.compile_spec(request, TODAY)
    assert ("order by 2, 1" if place_first else "order by 1, 2") in sql
    assert sql.count("%s") == len(args) and int(sql.split(" limit ")[-1]) >= 26
    for change in [dict(order_by="metric_1"), dict(mode="rows"), dict(places=["jvc"])]:
        assert dld_query.compile_spec({**request, **change}, TODAY)[0].endswith("limit 5")


def test_both_writer_and_review_receive_complete_timeline(monkeypatch):
    from app.retrieval.evidence_capture import capture_evidence

    request = spec(places=["jvc", "jvt"], group_by=["place", "month"], date_from="2025-12-04")
    rows = [dict(place=name, month=f"{2025 + (i + 11) // 12}-{(i + 11) % 12 + 1:02d}-01",
                 metric_1_count_none=100 + i) for i in range(13) for name in request["places"]]
    monkeypatch.setattr(dld_query, "fetch", lambda *args: rows)

    async def structured(*args):
        return json.dumps(request)

    async def writer(prompt, **kwargs):
        assert len(json.loads(prompt.rsplit("): ", 1)[1])) == 26
        return "Recorded apartment sales."

    with capture_evidence() as receipts:
        text = asyncio.run(dld_query.answer("Compare monthly sales", structured, writer, TODAY))
    assert len(receipts[-1]["data"]["rows"]) == 26
    from app.answers.response_validation import evaluation_payload

    prepared = {"response_judge_evidence": {"retrieval_receipts": receipts}}
    review = evaluation_payload("Compare monthly sales", {}, prepared, text, "en")
    data = review["evidence"]["verified_handler_evidence"]["retrieval_receipts"][0]["data"]
    assert data["period_columns"] == ["place", "count"]
    assert data["period_values"]["2026-12-01"] == [["jvc", 112], ["jvt", 112]]
    brief = asyncio.run(dld_query.answer("Compare monthly sales in one sentence", structured, writer, TODAY))
    assert brief == "Recorded apartment sales."
    async def verbose_writer(*args, **kwargs):
        return "Recorded sales.\n\n| Month | Sales |\n|---|---:|\n| Dec 2025 | 100 |\n\nPartial month."

    deduplicated = asyncio.run(dld_query.answer("Compare monthly sales", structured, verbose_writer, TODAY))
    assert deduplicated.count("| Month |") == 1 and "Partial month." in deduplicated
    assert "| Dec 2026 | 112 | 112 |" in deduplicated
    assert "| Dec 2025 | 100 | 100 |" in text and "| Dec 2026 | 112 | 112 |" in text
    rows[:] = rows * 5
    assert "shorter period" in asyncio.run(dld_query.answer("Compare monthly sales", structured, writer, TODAY))


def test_missing_period_value_is_not_a_zero():
    rows = [dict(place="A", month="2026-01-01", median_price=234567.5),
            dict(place="B", month="2026-02-01", median_price=345678)]
    text = dld_query._timeline_table(rows, "month", "place")
    assert "median price (AED)" in text and "| Jan 2026 | 234,567.5 | — |" in text
    assert "| Feb 2026 | — | 345,678 |" in text


def test_community_rankings_use_figures_and_page_keys_from_the_same_view(monkeypatch):
    from app.listings import tools

    def fetch(sql, params):
        assert "public.propai_master_stats" in sql and "mode()" not in sql
        return [dict(area="Harbour Point", k="HARBOUR POINT", sales_12m=201, median_price=800000,
                     median_rent=45000, rent_contracts=104, median_ppsf=1234)]

    monkeypatch.setattr(tools, "fetch", fetch)
    for rank in (tools.top_areas_by_sales, tools.top_areas_by_cheapest, tools.top_areas_by_rent):
        row, = rank(1)
        assert (row["area"], row["official_area"], row["sales_12m"]) == ("Harbour Point", "HARBOUR POINT", 201)


@pytest.mark.parametrize("level,column", [("master", "master_project_prop_ai"), ("area", "area_name_prop_ai")])
def test_market_summary_uses_the_same_level_for_sales_and_rents(monkeypatch, level, column):
    from app.answers import area_comparison
    from app.retrieval import propai_catalog

    def fetch(sql, params):
        assert sql.count(f"upper({column})") == 2 and params == ("Harbour Point", "Harbour Point")
        return [{"sales": 102, "current_year": 2026}]

    monkeypatch.setattr(propai_catalog, "exact_sales_area", lambda _: ("Harbour Point", level))
    monkeypatch.setattr(area_comparison, "fetch", fetch)
    assert area_comparison.community_market_signals("HP")["sales_12m"] == 102
    monkeypatch.setattr(propai_catalog, "exact_sales_area", lambda _: None)
    assert area_comparison.community_market_signals("unknown") is None
