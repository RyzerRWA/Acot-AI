"""Keep market references aligned with the latest accepted catalog page."""
import asyncio
import time

import pytest

import run
from app.answers import area_comparison
from app.answers.query_rewrite import rewrite_market_scope
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog as catalog


def test_next_page_uses_full_active_cursor_without_excluding_previous_filter_results(monkeypatch):
    memory = ConversationMemory()
    names = [f"Building {i}" for i in range(230)]
    pages = [[{"name": name} for name in names[i:i + 10]] for i in range(0, len(names), 10)]
    saved = memory.set_dialogue_state({
        "action": "search", "place": "Example", "beds": 1, "budget_aed": 1300000,
        "exclude_names": names,
    })
    assert len(saved["exclude_names"]) < len(names)
    memory.project_browse = {
        "scope": saved, "pages": [[{"name": "Prior search"}], *pages], "cursor_start": 1,
    }
    memory.active_candidates = [{"name": "Prior search"}]
    monkeypatch.setattr(catalog, "developers_in_question", lambda q: [])
    calls = []

    def browse(filters, **kwargs):
        calls.append((filters, kwargs["skip_names"]))
        return [], len(names), None

    monkeypatch.setattr(catalog, "browse_projects_near_budget", browse)
    turn = run._execute_search_from_state("Any more?", memory, more=True)
    assert calls == [({"communities": ["Example"], "bedrooms": 1, "max_price": 1300000}, names)]
    assert "no more matching projects" in turn["fast_answer"]


def page(monkeypatch, memory, area, keys, *, more=False, targets=()):
    rows = [run._verified_project_card({
        "name": f"Building {key}", "catalog_key": key, "master_project": area,
    }) for key in keys]
    if not more:
        memory.set_dialogue_state({
            "action": "search", "place": " or ".join(a for a, _ in targets) or area,
            "catalog_areas": targets, "beds": 2, "budget_aed": 2_100_000,
        })
    monkeypatch.setattr(catalog, "developers_in_question", lambda q: [])
    monkeypatch.setattr(catalog, "browse_projects_near_budget", lambda *a, **kw: (rows, len(rows), None))
    question = "Show more" if more else f"Show projects in {area}"
    turn = run._execute_search_from_state(question, memory, more=more)
    turn["conversation_memory"] = memory
    run._finalize_acot_turn(turn, turn["fast_answer"], time.perf_counter(), defer_freshness=True)
    return rows


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_new_search_replaces_old_focus_for_any_page_size(monkeypatch, count):
    memory = ConversationMemory()
    page(monkeypatch, memory, "Business Bay", ["old"])
    memory.active_entities.update(developer="Previous developer", sub_community="Previous district")
    rows = page(monkeypatch, memory, "Motor City", list("abcd")[:count])
    focus = memory.turns[-1]["active_entities"]
    assert focus["community"] == "Motor City"
    assert focus["project"] == ("Building a" if count == 1 else None)
    assert not focus["developer"] and not focus["sub_community"]
    assert [r["id"] for r in memory.active_candidates] == [r["id"] for r in rows]
    assert rewrite_market_scope("What sold there recently?", memory) == "What sold in Motor City recently?"
    assert rewrite_market_scope("What sold in JVC recently?", memory) == "What sold in JVC recently?"


def test_detail_preserves_shortlist_and_more_preserves_pages(monkeypatch):
    memory = ConversationMemory()
    rows = page(monkeypatch, memory, "Meydan", ["a", "b"])
    memory.update(user_question="Tell me about the second one", retrieval_result={
        "question_type": "search", "structured_data": {"projects": [rows[1]]},
    })
    assert memory.active_entities["project"] == "Building b"
    assert [p["key"] for p in memory.active_candidates] == ["a", "b"]
    page(monkeypatch, memory, "Meydan", ["c", "d"], more=True)
    page(monkeypatch, memory, "Meydan", [], more=True)
    assert not memory.active_entities["project"]
    assert [p["key"] for p in memory.active_candidates] == ["c", "d"]
    assert [[r["key"] for r in group] for group in memory.project_browse["pages"]] == [["a", "b"], ["c", "d"]]
    state = memory.get_dialogue_state()
    assert state["beds"] == 2 and state["budget_aed"] == 2_100_000
    assert rewrite_market_scope("What actually sold there lately?", memory) == "What actually sold in Meydan lately?"


@pytest.mark.parametrize("keys", [[], ["a"], ["a", "b"]])
def test_multi_area_scope_is_not_one_market_even_when_page_is_concentrated(monkeypatch, keys):
    memory = ConversationMemory()
    page(monkeypatch, memory, "Business Bay", ["old"])
    targets = [("Mudon", "master"), ("Town Square", "master")]
    page(monkeypatch, memory, "Mudon", keys, targets=targets)
    assert not memory.active_entities["community"]
    assert [tuple(a) for a in memory.get_dialogue_state()["catalog_areas"]] == targets
    question = "What sold there recently?"
    assert rewrite_market_scope(question, memory) == question
    monkeypatch.setattr(area_comparison, "areas_in", lambda q: [])
    monkeypatch.setattr(run, "_outside_dubai_market_reply", lambda q: None)
    monkeypatch.setattr(catalog, "latest_sales", lambda **kw: pytest.fail("ambiguous sales lookup"))
    decision = {"route": "delegate", "requested_action": "sales_list", "information_source": "market",
                "subject": "area", "task_relation": "switch"}
    turn = asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, decision))
    assert "Which of these communities" in turn["fast_answer"]


def test_explicit_project_focus_after_multi_area_search(monkeypatch):
    memory = ConversationMemory()
    rows = page(monkeypatch, memory, "Mudon", ["a", "b"],
                targets=[("Mudon", "master"), ("Town Square", "master")])
    memory.update(user_question="Tell me about the first project", retrieval_result={
        "question_type": "search", "structured_data": {"projects": rows[:1]},
    })
    assert memory.active_entities["project"] == "Building a"
    assert rewrite_market_scope("What sold there recently?", memory) == "What sold in Mudon recently?"
