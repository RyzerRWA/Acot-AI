import asyncio

import pytest

import run
from app.retrieval import propai_catalog
from app.retrieval.evidence_capture import capture_evidence


@pytest.mark.parametrize("beds", [None, 0, 3])
def test_uncapped_area_ranking_matches_project_and_bedroom_before_thresholds(monkeypatch, beds):
    queries = []
    monkeypatch.setattr(propai_catalog, "fetch", lambda sql, params: queries.append((sql, params)) or [])
    assert propai_catalog.area_ranking("best_yield", beds, limit=4) == []
    (sql, params), = queries
    assert params == ((beds, beds, 4) if beds is not None else (4,))
    assert "join leases using (place, location_key_project, bedrooms)" in sql
    assert "development_status = 'Existing'" in sql
    assert "contract_months between 11 and 13 and units_in_contract = 1" in sql
    assert sql.count("having count(*) >= 3") == 2
    assert "having sum(sales) >= 100 and sum(rents) >= 200" in sql
    assert "percentile_cont(0.5) within group (order by 100.0 * rent_psf / price_psf)" in sql
    assert "development_status = 'Existing'" in sql
    assert "0.75" in sql


@pytest.mark.parametrize("metric, kind, constraints, expected_beds", [
    ("gross_yield", None, [], None),
    (None, "best_yield", [], None),
    ("gross_yield", "best_yield", [{"field": "bedrooms", "operation": "set", "value": "2"}], 2),
])
def test_planned_yield_ranking_uses_sales_and_rent_evidence(monkeypatch, metric, kind, constraints, expected_beds):
    rows = [{"place": "Area A", "price": 800000, "rent": 64000, "yield_pct": 8.0, "sales": 120, "rents": 250}]
    calls = []

    def rank(kind, *, beds, limit):
        calls.append((kind, beds, limit))
        return rows

    monkeypatch.setattr(propai_catalog, "area_ranking", rank)
    decision = {"requested_action": "area_rank", "requested_metric": metric, "kind": kind,
                "place": "Dubai", "constraints": constraints, "record_limit": 5}
    with capture_evidence() as evidence:
        turn = asyncio.run(run._execute_plan_action("Rank the areas", {"conversation_memory": None}, decision))

    assert calls == [("best_yield", expected_beds, 5)]
    assert "**8.0%**" in turn["fast_answer"]
    assert "different homes" in turn["fast_answer"]
    assert evidence[0]["data"]["rows"] == rows
    assert evidence[0]["data"]["scope"]["bedrooms"] == expected_beds


@pytest.mark.parametrize("decision_patch, limited", [
    ({"months": 6}, True),
    ({"place": "Area A"}, True),
    ({"home_type": "villa"}, True),
    ({"constraints": [{"field": "budget_aed", "operation": "lte", "value": "1000000"}]}, True),
    ({"requested_metric": "rental_contract_count"}, False),
    ({"requested_metric": "net_yield"}, False),
])
def test_default_gross_yield_ranking_does_not_substitute_scope_or_metric(monkeypatch, decision_patch, limited):
    def unexpected(*args, **kwargs):
        pytest.fail("The default gross yield ranker cannot answer this request")

    monkeypatch.setattr(propai_catalog, "area_ranking", unexpected)
    decision = {"requested_action": "area_rank", "requested_metric": "gross_yield", **decision_patch}
    turn = asyncio.run(run._execute_plan_action("Rank the areas", {"conversation_memory": None}, decision))
    if limited:
        assert "requested filters" in turn["fast_answer"]
    else:
        assert turn is None


@pytest.mark.parametrize("op,expected", [("lt", ["A"]), ("lte", ["B", "A"])])
def test_budgeted_yield_uses_matched_affordable_bedroom_groups(monkeypatch, op, expected):
    from app.retrieval import dld_query

    # A's costly larger homes and the missing-bedroom group must not enter its return.
    cells = [("A", 0, 600000, 42000), ("A", 2, 1200000, 168000),
             ("B", 1, 1000000, 90000), ("C", None, 500000, 80000),
             ("D", 1, 1000000.4, 110000), ("", 2, 500000, 50000)]
    queries = []

    def fetch(sql, params):
        queries.append((sql, params))
        return [{"community": place, "bedrooms": beds, "property_type": "Apartment",
                 "typical_price": price, "typical_annual_rent": rent, "sales": 25, "rents": 25,
                 "projects": 3, "price_per_sqft": 1000,
                 "rent_per_sqft": 70 if place == "A" else 90,
                 "gross_yield_pct": 7.0 if place == "A" else 9.0}
                for place, beds, price, rent in cells]

    monkeypatch.setattr(dld_query, "fetch", fetch)
    decision = {"requested_action": "area_rank", "requested_metric": "gross_yield",
                "budget_aed": 1000000, "record_limit": 3,
                "constraints": [{"field": "budget_aed", "operation": op, "value": "1000000"}]}
    with capture_evidence() as receipts:
        turn = asyncio.run(run._execute_plan_action("Rank by apartment yield", {"conversation_memory": None}, decision))
    assert len(queries) == 1
    assert "apartment" in str(queries[0][1]).lower()
    assert "1000000" not in str(queries[0][1])
    data = receipts[0]["data"]
    assert [row["community"] for row in data["rows"]] == expected
    assert data["rows"][-1]["sales"] == 25
    assert "7.00%" in turn["fast_answer"] and "AED 600,000" in turn["fast_answer"]
    assert data["scope"]["limit"] == 3


@pytest.mark.parametrize("entity", ["studio", "studio apartment", "flat"])
def test_studio_yield_preserves_strict_wording_and_both_filters(monkeypatch, entity):
    from app.retrieval import dld_query

    queries = []
    monkeypatch.setattr(dld_query, "fetch", lambda sql, params: queries.append((sql, params)) or [])
    decision = {"requested_action": "area_rank", "kind": "best_yield", "beds": 0,
                "entities": [{"kind": "property_type", "name": entity, "role": "target"}],
                "budget_aed": 850000, "home_type": "apartment"}
    with capture_evidence() as receipts:
        turn = asyncio.run(run._execute_plan_action(
            "Rank studios under AED 850,000 by yield", {"conversation_memory": None}, decision))
    assert len(queries) == 1
    sql, values = queries[0]
    assert "apartment" in str(values).lower() and "0" in str(values)
    assert "bedrooms" in sql
    scope = receipts[0]["data"]["scope"]
    assert scope["median_sale_price_aed"] == {"operator": "lt", "value": 850000}
    assert "filters" not in scope and scope["bedrooms"] == 0
    assert 850000 not in values and "850000" not in str(values)
    assert "enough matching records" in turn["fast_answer"]
    assert "studio" in turn["fast_answer"]


@pytest.mark.parametrize("ready", [False, True])
def test_supported_readiness_does_not_prevent_studio_ranking(monkeypatch, ready):
    calls = []
    monkeypatch.setattr(propai_catalog, "area_ranking",
                        lambda kind, **kw: calls.append((kind, kw)) or [])
    plan = {"requested_action": "area_rank", "requested_metric": "gross_yield",
            "ready": ready, "constraints": [
                {"field": "ready", "operation": "set", "value": str(ready).lower()},
                {"field": "bedrooms", "operation": "set", "value": "0"}]}
    asyncio.run(run._execute_plan_action("Same ranking for studios", {"conversation_memory": None}, plan))
    assert calls == [("best_yield", {"beds": 0, "limit": 8})]


@pytest.mark.parametrize("changes", [
    {"ready": True, "budget_aed": 900000},
    {"ready": False, "offplan_only": True},
    {"ready": True, "constraints": [{"field": "ready", "value": "false", "operation": "set"}]},
])
def test_unsupported_readiness_never_silently_drops_filters(monkeypatch, changes):
    monkeypatch.setattr(run, "_area_rank_turn", lambda *a: pytest.fail("unexpected ranking"))
    plan = {"requested_action": "area_rank", "requested_metric": "gross_yield", **changes}
    result = asyncio.run(run._execute_plan_action("Rank by yield", {"conversation_memory": None}, plan))
    assert "requested filters" in result["fast_answer"]


def test_yield_explanation_uses_displayed_evidence_without_calculating_new_rates():
    first = {"place": "North", "price": 800000, "rent": 61000, "yield_pct": 8.12}
    other = {"place": "South", "price": 690000, "rent": 50000, "yield_pct": 7.5}
    assert not run._yield_tradeoff([first], capped=False)
    assert "**South** had a lower typical purchase price (AED 690,000)" in run._yield_tradeoff(
        [first, other], capped=False)
    assert "same displayed gross yield" in run._yield_tradeoff(
        [first, dict(other, yield_pct=8.12)], capped=False)
    capped = [{"community": "East", "typical_price": 600000, "typical_annual_rent": 48000, "gross_yield_pct": 8},
              {"community": "West", "typical_price": 950000, "typical_annual_rent": 66500, "gross_yield_pct": 7}]
    assert "**West** had a higher typical annual rent (AED 66,500)" in run._yield_tradeoff(capped, capped=True)


@pytest.mark.parametrize("op", ["keep", "lte", "lt"])
def test_yield_budget_keeps_strict_operator_only_on_same_task(op):
    from app.memory.conversation_memory import ConversationMemory
    memory = ConversationMemory(None)
    memory.turns.append({"intent_attempt": {"action": "area_rank", "yield_cap": {"amount": 900000, "operator": "lt", "limit": 4}}})
    plan = {"requested_action": "area_rank", "task_relation": "continue", "requested_metric": "gross_yield",
            "budget_aed": 900000, "constraints": [{"field": "budget_aed", "value": "900000", "operation": op}]}
    bound = run._keep_yield_cap(plan, memory, "What about studios instead?")
    assert bound["constraints"][0]["operation"] == "lt"
    assert bound["record_limit"] == 4
    assert run._keep_yield_cap(dict(plan, record_limit=2), memory, "Just two")["record_limit"] == 2
    assert plan["constraints"][0]["operation"] == op
    assert run._keep_yield_cap(plan, memory, "Now up to AED 900,000") is plan
    for change in ({"task_relation": "new"}, {"budget_aed": 850000}, {"requested_metric": "net_yield"},
                   {"requested_action": "search"}, {"constraints": [{"field": "budget_aed", "operation": "clear"}]}):
        edited = dict(plan, **change)
        assert run._keep_yield_cap(edited, memory, "What about studios instead?") is edited
    memory.turns.append({"intent_attempt": {"action": "search"}})
    assert run._keep_yield_cap(plan, memory, "Keep the filters") is plan


@pytest.mark.parametrize("metric", [None, "investment_performance", "gross_yield"])
def test_conceptual_metric_is_not_an_order_to_search_sales(metric):
    comp = {"_resolved_action": "general"}
    plan = dict(requested_action="general", information_source="none", requested_metric=metric)
    assert run._writer_owns_explanation(comp, plan)
    for source in ["none", "market"]:
        assert run._writer_owns_explanation(comp, dict(plan, information_source=source,
                                                       evidence_sources=["guidance"]))
    for update in ({"stat": "lowest"}, {"evidence_sources": ["sales"]},
                   {"evidence_sources": ["guidance", "sales"]},
                   {"requested_action": "sales_list"}, {"secondary_actions": ["sales_stat"]}):
        assert not run._writer_owns_explanation(comp, {**plan, **update})
    assert not run._writer_owns_explanation({"_resolved_action": "sales_stat"}, plan)


def test_general_income_explanation_does_not_require_a_pair_of_areas(monkeypatch):
    from app.answers import area_comparison

    monkeypatch.setattr(run, "parse_area_comparison", lambda q: None)
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [])
    plan = dict(requested_action="general", requested_metric="net_income", evidence_sources=["guidance"])
    q = "How does vacancy affect the income I keep?"
    assert asyncio.run(run._two_area_analysis_turn(q, None, {}, decision=plan)) is None
    comparison = dict(plan, requested_action="area_comparison", comparison=True)
    result = asyncio.run(run._two_area_analysis_turn("Compare net income", None, {}, decision=comparison))
    assert "communities" in result["fast_answer"]


@pytest.mark.parametrize("action", ["area_comparison", "guidance"])
def test_dependent_explanation_reuses_only_same_yield_scope(action):
    source = {"requested_action": "area_rank", "subject": "area", "requested_metric": "gross_yield",
              "beds": 4, "budget_aed": 3250000}
    rank = dict(source, record_limit=4)
    comparison = {"requested_action": action, "depends_on": 1, "subject": "area",
                  "requested_metric": "gross_yield", "result_positions": [1, 2],
                  "deliverables": [{"kind": "comparison", "quote": "compare the leading pair"}]}
    combined = run._coalesce_yield_explanation(dict(source, actions=[rank, comparison]))
    assert combined["record_limit"] == 4 and combined["beds"] == 4
    assert combined["deliverables"] == comparison["deliverables"]
    assert not combined["actions"]
    for change in ({"requested_metric": "net_yield"}, {"beds": 0}, {"budget_aed": 3000000},
                   {"result_positions": [2, 3]}, {"depends_on": None}, {"months": 6},
                   {"entities": [{"kind": "project", "name": "Example"}]}):
        assert run._coalesce_yield_explanation(dict(source, actions=[rank, {**comparison, **change}])) is None


def test_area_search_lead_preserves_page_scope_and_uses_one_community_per_project():
    plan = {"requested_action": "search", "subject": "area"}
    summary = {"search_page": {"more": False}, "show_applied_price": True, "catalog_place": "Dubai",
               "projects": [{"community": area, "sub_community": "Parent", "price_kind": "recent_sale"}
                            for area in ("North", "South", "North")]}
    lead = run._area_search_lead(plan, summary)
    assert "North, South" in lead and lead.count("North") == 1 and "Parent" not in lead
    assert "availability need separate confirmation" in lead
    assert not run._area_search_lead({**plan, "subject": "project"}, summary)
    assert not run._area_search_lead(plan, {**summary, "budget_miss": True})
    assert not run._area_search_lead(plan, {**summary, "search_page": {"more": True}})
    assert not run._area_search_lead(plan, {**summary, "catalog_place": "South"})
    assert not run._area_search_lead(plan, {**summary, "projects": [{"price_kind": "starting_price", "community": "North"}]})
