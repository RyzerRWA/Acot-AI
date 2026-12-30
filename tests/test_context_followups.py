"""Follow-ups must keep the active shortlist, displayed results and requested task."""
import asyncio

import run
from app.answers import intent_turns, recommend
from app.memory.conversation_memory import ConversationMemory
from app.retrieval.evidence_capture import capture_evidence


def execute(memory, question, action, **fields):
    decision = {"requested_action": action, "route": "delegate", **fields}
    return asyncio.run(run._execute_plan_action(question, {"conversation_memory": memory}, decision))


def _project(name, key, price):
    return {
        "name": name, "key": key, "id": key, "entity_type": "project",
        "price": price, "price_kind": "recent_sale", "sale_evidence_scoped": True,
        "bedroom_min": 2, "bedroom_max": 2, "sales_count": 12, "rent_count": 5872,
        "rent_contracts": 50, "median_rent_aed": 90000, "last_sold_on": "2026-11-01",
    }


def test_shown_project_shortlist_keeps_recommendation_task(monkeypatch):
    memory = ConversationMemory(None)
    rows = [_project(name, key, price) for name, key, price in (
        ("Azizi Riviera 14", "one", 499800),
        ("Bond", "two", 505262),
        ("Axis Residences 6", "three", 626000),
        ("Oasiz 1 by Danube", "four", 668745),
    )]
    memory.active_candidates = rows
    memory.set_dialogue_state({
        "action": "search", "beds": 2, "budget_aed": 1_800_000,
        "search_property_type": "apartment", "goal": "family",
    })
    memory.turns = [{"user_question": "Family two-bedroom apartment within AED 1.8M",
                     "answer": "Ten matching projects"}]

    monkeypatch.setattr(intent_turns, "eligible_shown_projects", lambda question, shown, scope: shown)
    rank = recommend.rank_projects

    def rank_without_database(projects, **options):
        return rank(projects, **{**options, "attach_sales": False})

    monkeypatch.setattr(recommend, "rank_projects", rank_without_database)
    reply = execute(
        memory, "Based on our discussion, shortlist the three best properties for my requirements.",
        "recommend", subject="shown_projects", task_relation="continue", result_mode="reuse",
        kind="shortlist", record_limit=3, beds=2, budget_aed=1_800_000, purpose="family_home",
        evidence_sources=["catalog", "sales", "leases"],
    )
    names = [row["name"] for row in reply["structured_summary"]["projects"]]
    assert reply.get("retrieval_result", {}).get("_project_market_comparison") is None
    assert "recorded-market comparison" not in reply["fast_answer"].casefold()
    assert len(names) == 3
    assert set(names) <= {row["name"] for row in rows}
    assert "AED" in reply["fast_answer"]
    assert "5,872" not in reply["fast_answer"]
    assert "5872" not in reply["fast_answer"]
    assert "rental contracts" not in reply["fast_answer"].casefold()


def test_investment_pick_still_uses_saved_yield_comparison(monkeypatch):
    from app.retrieval import propai_catalog

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "ready_only": True, "beds": 0,
                               "search_property_type": "apartment", "budget_aed": 900000})
    memory.active_candidates = [
        {"name": name, "verified_sale_key": key, "key": key, "entity_type": "project"}
        for name, key in (("Delta Court", "first"), ("Delta Gardens", "second"))
    ]
    monkeypatch.setattr(propai_catalog, "latest_sales",
                        lambda **kwargs: {"count": 5, "value": 800000, "last_sale": "2026-04-08", "sales": []})
    monkeypatch.setattr(propai_catalog, "project_lease_comparison",
                        lambda keys, **kw: {key: {"count": 8, "median": 64000} for key in keys})
    monkeypatch.setattr(run, "_matched_yield_evidence",
                        lambda where, params, *a, **kw: {"yield": 8.0 if params == ["second"] else 7.0})
    first_q = "Compare both projects using rent, sale price and yield."
    first = execute(memory, first_q, "project_comparison", subject="shown_projects", result_mode="reuse",
                    task_relation="switch", requested_metric="gross_yield", evidence_sources=["sales", "leases"])
    memory.update(user_question=first_q, answer=first["fast_answer"], retrieval_result=first["retrieval_result"])
    pick = execute(memory, "Which of the two would you pick for rental investment?", "recommend",
                   subject="shown_projects", purpose="investment", result_mode="reuse",
                   task_relation="switch", evidence_sources=["sales"])
    assert pick["retrieval_result"]["_project_market_comparison"]["yield_leader"] == "Delta Gardens"


def test_viewing_followup_names_the_displayed_community():
    memory = ConversationMemory(None)
    memory.set_dialogue_state({
        "action": "recommend", "kind": "community_shortlist", "budget_aed": 1_000_000,
        "last_result": {"communities": [
            "International City Phase 2", "International City Phase 1", "Down Town Jabal Ali",
        ]},
    })
    question = "Can I arrange a viewing for the second property?"
    plan = {
        "requested_action": "market_evidence", "route": "market_evidence",
        "metric": "unit_availability", "subject": "area", "task_relation": "continue",
        "result_mode": "reuse", "result_positions": [2],
        "place": "International City Phase 1",
        "entities": [{"kind": "area", "name": "International City Phase 1", "role": "target"}],
    }
    with capture_evidence() as receipts:
        reply = run._evidence_metric_turn(question, memory, plan)
    assert "International City Phase 1" in reply["fast_answer"]
    assert "community" in reply["fast_answer"].casefold()
    assert "second" in reply["fast_answer"].casefold()
    assert "International City Phase 2" not in reply["fast_answer"]
    receipt = next(row["data"] for row in receipts if row["source"] == "viewing_evidence_coverage")
    assert receipt["area"] == "International City Phase 1"
    assert receipt["displayed_position"] == 2
    assert receipt["displayed_result_type"] == "community"
    assert memory.get_dialogue_state()["last_result"]["communities"][1] == "International City Phase 1"


def test_shown_project_shortlist_does_not_treat_page_cursor_as_exclusions():
    from app.answers.response_validation import evaluation_payload

    prior = {"state": {"action": "search", "place": "Business Bay",
                       "exclude_names": ["Ontario Tower", "Damac Vera Residences"]}}
    prepared = {
        "shown_comparison": {"compared_count": 2},
        "response_judge_router": {"requested_action": "recommend", "subject": "shown_projects",
                                  "result_mode": "reuse"},
        "structured_summary": {"projects": [{"name": "Ontario Tower"}, {"name": "Damac Vera Residences"}]},
    }
    payload = evaluation_payload(
        "Based on our discussion, shortlist the three best properties for my requirements.",
        prior, prepared, "Ontario Tower and Damac Vera Residences", "en")
    assert payload["conversation"]["state"]["previous_page_names"] == ["Ontario Tower", "Damac Vera Residences"]
    assert "exclude_names" not in payload["conversation"]["state"]
    assert prior["state"]["exclude_names"] == ["Ontario Tower", "Damac Vera Residences"]


def test_viewing_followup_does_not_reuse_an_unrelated_area():
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Motor City", "beds": 2})
    reply = run._evidence_metric_turn(
        "Can I arrange a viewing for the second property?", memory,
        {"metric": "unit_availability", "task_relation": "continue", "subject": "shown_projects",
         "result_positions": [2]},
    )
    assert "Motor City" not in reply["fast_answer"]
