import asyncio
import json
from types import SimpleNamespace

import pytest

from app.answers.turn_resolve import contextual_market_resolution, resolve_contextual_turn, state_updates_from_resolution
from evals.router_understanding import compare, load_cases, ROOT


def test_router_suite_contains_distinct_complete_cases_and_multiple_languages():
    cases = load_cases(ROOT / "evals/router_understanding_dev.jsonl")
    assert len(cases) >= 300
    assert len({(case["question"], json.dumps(case["context"], sort_keys=True)) for case in cases}) == len(cases)
    assert all(isinstance(case["context"], dict) and set(case["expected"]) >= {
        "actions", "intents", "entity_groups", "constraints", "metric", "sources", "relations", "state_changes", "clarify",
    } for case in cases)
    assert {"hindi", "hinglish", "task_switch", "missing", "failed_search"} <= {
        tag for case in cases for tag in case["tags"]
    }


def test_route_schema_keeps_sale_count_separate_from_listing_and_inherited_budget():
    class Model:
        async def generate_structured(self, prompt, schema):
            assert "requested_action" in schema["properties"]
            assert "market" in prompt
            return json.dumps({
                "route": "area_sales", "requested_action": "sales_count", "information_source": "market",
                "evidence_sources": ["sales"], "task_relation": "switch", "place": "Al Furjan", "beds": 0, "months": 6,
            })

        async def generate(self, _prompt):
            pytest.fail("The structured router must make one classification.")

    memory = SimpleNamespace(get_dialogue_state=lambda: {"action": "search", "place": "Majan", "budget_aed": 1_400_000})
    question = "How many studio sales did Al Furjan have in the last six months? Drop my old search."
    plan = asyncio.run(resolve_contextual_turn(question, memory, Model().generate))
    assert plan["route"] == "delegate"
    market = contextual_market_resolution(question, memory, plan)
    assert market["action"] == "sales_count" and market["beds"] == 0 and market["place"] == "Al Furjan"
    assert market.get("budget_aed") is None
    assert state_updates_from_resolution(market)["sales_window"] == {"months": 6}


def test_evaluation_distinguishes_action_and_source_errors_from_metric():
    case = next(case for case in load_cases(ROOT / "evals/router_understanding_dev.jsonl") if "sale_count" in case["tags"])
    decision = {"route": "area_sales", "requested_action": "sales_list", "task_relation": "new",
                "requested_metric": "sales_count", "evidence_sources": ["leases"], "clarify_ask": None}
    checks = compare(case, decision)
    assert checks["metric"] and checks["relation"] and checks["clarification"]
    assert not any(checks[k] for k in ("intent", "action", "source", "entities", "constraints"))


def test_authoritative_count_cannot_be_overridden_by_previous_browse(monkeypatch):
    import run
    from app.memory.conversation_memory import ConversationMemory
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Liwan", "beds": 2, "budget_aed": 700_000})
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))

    def count(**filters):
        assert filters == {"place": "Majan", "bedrooms": 0, "year": None, "month": None, "months": 6}
        return {"count": 33}

    def never(*_args, **_kwargs):
        pytest.fail("An interpreted sales count must not consult the former browsing path.")

    monkeypatch.setattr(propai_catalog, "count_sales", count)
    monkeypatch.setattr(run, "_catalog_area_turn", never)
    monkeypatch.setattr("app.answers.turn_resolve.resolve_turn", never)
    decision = {"route": "delegate", "requested_action": "sales_count", "information_source": "market",
                "task_relation": "switch", "place": "Majan", "beds": 0, "months": 6}
    result = asyncio.run(run._route_market_turn("I want a six-month total for Majan studios sold.",
                                               {"conversation_memory": memory, "rag_chain": None}, {}, 0,
                                               decision=decision))
    assert "**33**" in result["fast_answer"]
    assert memory.get_dialogue_state()["action"] == "sales_count"


def test_sale_stat_reader_exposes_mean_and_calendar_separately(monkeypatch):
    from datetime import date
    from app.retrieval import propai_catalog

    def fetch(sql, params):
        assert "avg(sale_price)" in sql and "percentile_cont(0.5)" in sql
        assert params[-2:] == (date(2025, 12, 1), date(2026, 1, 1))
        return [{"n": 3, "low": 100_000, "high": 900_000, "median": 200_000, "mean": 400_000}]

    monkeypatch.setattr(propai_catalog, "fetch", fetch)
    result = propai_catalog.sale_window_stats(year=2025, month=12, include_mean=True)
    assert result["median"] == 200_000 and result["mean"] == 400_000
