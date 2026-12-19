import asyncio

import pytest

import run
from app.answers.developer_inventory import answer_developer_inventory
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


QUESTION = "Show me Emaar-only 2-beds under 2m, separate developer projects from resale inventory and date each source."


def test_new_inventory_request_beats_previous_sales_and_project_cards(monkeypatch):
    memory = ConversationMemory(None)
    memory.active_candidates = [{"name": "KHK 24", "entity_type": "project"}]
    memory.last_sale_projects = [{"name": "Modelux Tower 1"}]
    memory.set_dialogue_state({"action": "sales_list", "place": "International City Phase 3"})
    components = dict.fromkeys(("hybrid_retriever", "context_builder", "investment_analyzer", "rag_chain"))
    components["conversation_memory"] = memory
    monkeypatch.setattr(catalog, "developers_in_question", lambda _: ["EMAAR"])
    monkeypatch.setattr("app.listings.tools.latest_sale_date", lambda: None)

    def evidence(developers, beds, budget, **filters):
        assert (developers, beds, budget) == (["EMAAR"], 2, 2_000_000)
        assert filters == {"place": None, "inclusive": False, "home_type": None}
        return [
            {"name": "Golf Hills", "community": "Dubai South", "price": 1_510_000, "date": "2026-11-27", "kind": "developer"},
            {"name": "Collective 2.0", "community": "Dubai Hills Estate", "price": 1_650_000, "date": "2026-11-23", "kind": "recorded"},
        ]

    monkeypatch.setattr(catalog, "developer_inventory_evidence", evidence)
    result = asyncio.run(run.ask_acot(QUESTION, components))
    answer = result["answer"]
    assert "KHK 24" not in answer and "Modelux Tower" not in answer
    assert "Golf Hills** · Dubai South · from AED 1,510,000 · layout price captured 2026-11-27" in answer
    assert "Confirm today’s unit availability" in answer
    assert "### Active resale inventory" in answer and "Active listings matching these filters still need confirmation" in answer
    assert "Recent completed resales" in answer and "sale recorded 2026-11-23" in answer
    assert answer.index("### Active resale inventory") < answer.index("Collective 2.0")
    assert not result["data"]["projects"]


def test_inventory_route_uses_asked_area_and_inclusive_budget(monkeypatch):
    monkeypatch.setattr(catalog, "developers_in_question", lambda _: ["DAMAC"])
    monkeypatch.setattr(catalog, "exact_catalog_area", lambda name: (name, "master"))
    calls = []
    monkeypatch.setattr(catalog, "developer_inventory_evidence", lambda *a, **k: calls.append((a, k)) or [])
    answer = answer_developer_inventory(
        "Show me Damac-only 3-bed apartments up to AED 2,500,000 in Business Bay, split primary and secondary listings."
    )
    assert calls == [((["DAMAC"], 3, 2_500_000), {
        "place": ("Business Bay", "master"), "inclusive": True, "home_type": "apartment",
    })]
    assert "Matching layout prices still need a dated price sheet" in answer
    assert "Active listings matching these filters still need confirmation" in answer


@pytest.mark.parametrize(("inclusive", "comparison"), [(False, "<"), (True, "<=")])
def test_developer_and_resale_readers_apply_identical_filters(monkeypatch, inclusive, comparison):
    calls = []
    monkeypatch.setattr(catalog, "fetch", lambda sql, params: calls.append((sql, params)) or [])
    catalog.developer_inventory_evidence(
        ["EMAAR"], 2, 2_000_000, inclusive=inclusive, place=("Business Bay", "master"), home_type="apartment",
    )
    sql, params = calls[0]
    assert f"layout.price {comparison} %s" in sql
    assert f"s.sale_price {comparison} %s" in sql
    assert "s.last_sale_date < s.instance_date" in sql
    assert "nullif(btrim(developer), '') is not null" in sql
    assert "s.location_key_project = p.location_key" in sql
    assert "d.fetched_at::date as date" in sql and "s.instance_date as date" in sql
    assert params == (["EMAAR"], "BUSINESS BAY", 2, 2_000_000, "apartment", "apartment",
                      ["EMAAR"], 2, 2_000_000, "apartment", "flat")


def test_ordinary_project_browse_keeps_its_existing_route():
    assert answer_developer_inventory("Show me Emaar-only 2-beds under 2m") is None


def test_inventory_grouping_is_not_a_location(monkeypatch):
    from app.retrieval.evidence_capture import capture_evidence

    monkeypatch.setattr(catalog, "developers_in_question", lambda _: ["IMAN"])
    monkeypatch.setattr(catalog, "developer_inventory_evidence", lambda *args, **kwargs: [])
    with capture_evidence() as receipts:
        answer = answer_developer_inventory(
            "Only Iman one-bed homes below AED 1.8m. Put developer stock and resales in separate groups and date the evidence."
        )
    assert "Active resale inventory" in answer
    assert receipts[-1]["data"]["place"] is None
    assert receipts[-1]["data"]["active_listings_checked"] is False
    assert receipts[-1]["data"]["developers"] == ["IMAN"]


def test_inventory_budget_edit_preserves_evidence_and_filters_results(monkeypatch):
    memory = ConversationMemory(None)
    monkeypatch.setattr(catalog, "developers_in_question", lambda text: ["EMAAR"] if "emaar" in text.lower() else [])
    calls = []

    def evidence(developers, beds, budget, **filters):
        calls.append((developers, beds, budget, filters["inclusive"]))
        return [
            {"name": "Too expensive", "price": 1_600_000, "date": "2026-11-20", "kind": "developer"},
            {"name": "At ceiling", "price": 1_500_000, "date": "2026-11-24", "kind": "recorded"},
            {"name": "Within budget", "price": 1_400_000, "date": "2026-11-25", "kind": "recorded"},
        ]

    monkeypatch.setattr(catalog, "developer_inventory_evidence", evidence)
    initial = "Only Emaar. Find two-bedroom homes below AED 1.75m. Separate current developer offers from active resale listings and date each kind."
    first = answer_developer_inventory(initial, memory)
    revised = answer_developer_inventory("Lower my maximum to AED 1.5m. Keep Emaar and the bedrooms.", memory)
    assert "Too expensive" in first
    assert "Too expensive" not in revised and "At ceiling" not in revised
    assert "Within budget" in revised and "### Active resale inventory" in revised
    assert calls == [(["EMAAR"], 2, 1_750_000, False), (["EMAAR"], 2, 1_500_000, False)]
