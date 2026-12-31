"""Broker rules: brokers and agents are the same. A broker recommendation shows Five Star agents (every record has a
BRN); a question that only mentions an agent while asking about a price, yield or fee is answered normally; and
the records hold profile data only, so an answer never implies an agent covers a building or area."""
from types import SimpleNamespace

import pytest

import run
from app.answers.explain_contract import build_agents_narrative
from app.answers.turn_resolve import _apply_agents_override

ROWS = [{"id": "1", "brn": "1", "name": "Amal Khan", "agency_name": "Horizon Realty", "card_rank": "Five Stars"}]


@pytest.mark.parametrize("question", [
    "Show me the best agents in JVC",
    "recommend a broker for Dubai Marina",
    "who is a good broker",
    "top 5 star brokers",
    "find broker BRN 12345",
    "I need a realtor in Business Bay",
    "best agents in JVC for villas under AED 3M",
    "recommend a trusted broker, my budget is AED 2M",
    "show me agents",
    "can an agent help me buy in Dubai Hills",
])
def test_asking_for_a_broker_goes_to_the_broker_list(question):
    assert run._is_broker_question(question)


@pytest.mark.parametrize("question", [
    "An agent is offering me a three-bedroom apartment in Creek Beach Surf for AED 3.3M. Is that a fair price?",
    "my agent says this villa will give 8% yield, is that true?",
    "the broker quoted AED 2M for a 2-bed in JVC, is it good value?",
    "what is the agent commission in Dubai",
    "how much does a broker charge in Dubai?",
    "the agent told me prices will rise 10% next year, is that right?",
])
def test_a_price_yield_or_fee_question_that_names_an_agent_is_answered_normally(question):
    assert not run._is_broker_question(question)
    planned = {"action": "general", "place": None}
    assert _apply_agents_override(planned, question) == planned


def test_the_planner_override_still_sends_broker_requests_to_agents():
    assert _apply_agents_override({"action": "search"}, "Show me the best agents in JVC")["action"] == "agents"


def _capture(monkeypatch):
    captured = {}

    def fake_list(**kwargs):
        captured.update(kwargs)
        return ROWS

    monkeypatch.setattr("app.retrieval.propai_catalog.list_brokers", fake_list)
    return captured


def test_a_follow_up_broker_recommendation_uses_the_five_star_band(monkeypatch):
    captured = _capture(monkeypatch)
    # A partly filled project on screen used to drop the follow-up to the 3-4 star band.
    memory = SimpleNamespace(active_candidates=[{"name": "Canal Crown", "entity_type": "project",
                                                 "community": "Business Bay"}])
    assert run._broker_turn("agents for these projects", memory) is not None
    assert captured.get("band") == "top"


@pytest.mark.parametrize("question", ["recommend a broker", "I need a realtor", "who is a good broker"])
def test_recommendation_wording_uses_the_five_star_band(monkeypatch, question):
    captured = _capture(monkeypatch)
    assert run._broker_turn(question, None) is not None
    assert captured.get("band") == "top"


def test_a_named_broker_lookup_searches_the_whole_list(monkeypatch):
    captured = _capture(monkeypatch)
    assert run._broker_turn("find broker BRN 12345", None) is not None
    assert captured.get("brn") == "12345" and captured.get("band") is None


def test_place_answers_do_not_claim_area_coverage():
    text = build_agents_narrative(place="Jumeirah Village Circle", count=5)
    assert "ask each about their Jumeirah Village Circle experience" in text
    assert "do not show which buildings or areas an agent covers" in text
    assert "for that community" not in text
    assert "do not show which buildings" not in build_agents_narrative(place=None, count=5)


@pytest.mark.parametrize("question, brn", [
    ("find broker BRN 12345", "12345"), ("list brokers with BRN 45678", "45678"),
    ("BRN no. 1234567", "1234567"), ("brn number: 98765", "98765"),
])
def test_a_stated_brn_is_searched_as_a_brn(question, brn):
    assert run._broker_lookup(question, None) == (None, brn)


@pytest.mark.parametrize("question", ["I need a realtor", "top 5 star brokers", "recommend a trusted broker"])
def test_request_words_are_not_read_as_a_broker_name(question):
    assert run._broker_lookup(question, None) == (None, None)


def test_a_broker_name_is_still_searched_by_name():
    assert run._broker_lookup("find broker Amal Khan", None) == ("Amal Khan", None)


@pytest.mark.parametrize("question", ["Recommend a good broker for Dubai Marina", "agents for Dubai Marina",
                                      "show me brokers", "I need a realtor in Business Bay"])
def test_agent_answers_never_use_the_word_broker(monkeypatch, question):
    _capture(monkeypatch)
    turn = run._broker_turn(question, None)
    assert turn is not None and "broker" not in turn["fast_answer"].lower()


def test_a_five_star_list_says_five_star_and_other_lists_do_not():
    assert "all with a Five Star card rank" in build_agents_narrative(place="Dubai Marina", count=5, five_star=True)
    assert "Five Star" not in build_agents_narrative(place="Dubai Marina", count=1, five_star=False)


def test_the_judge_is_told_that_agent_cards_carry_the_names():
    from app.answers.response_validation import evaluation_payload

    shown = {"use_fast": True, "structured_summary": {"brokers": ROWS}, "response_judge_evidence": {}}
    payload = evaluation_payload("agents for Dubai Marina", "", shown, "Here are 1 licensed agents.", "en")
    assert "Agent cards display" in str(payload["evidence"])
    other = evaluation_payload("q", "", {"structured_summary": {}, "response_judge_evidence": {}}, "a", "en")
    assert "Agent cards display" not in str(other["evidence"])


def test_fallback_never_lists_agent_cards_as_projects():
    import inspect
    from app.graph import graph
    assert 'card.get("kind") == "broker"' in inspect.getsource(graph)
