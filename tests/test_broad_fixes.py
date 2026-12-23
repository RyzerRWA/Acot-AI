"""General fixes found by the broad end-to-end test (any area, any wording)."""
import pytest

from app.answers import semantic_contract as sc
from app.retrieval import dld_query as q


TABLE = {"from": "x", "fields": {"community": "c"}}
MASTERS = ["INTERNATIONAL CITY PHASE 1", "INTERNATIONAL CITY PHASE 2", "ARABIAN RANCHES", "ARABIAN RANCHES III",
           "DUBAI MARINA"]


@pytest.fixture(autouse=True)
def _catalog(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    monkeypatch.setattr(catalog, "_static_dubai_names", lambda: {})
    monkeypatch.setattr(catalog, "canonical_area_name", lambda raw, aliases=None: raw)
    monkeypatch.setattr(catalog, "_expanded", lambda names: names)


def test_a_community_without_a_phase_covers_its_numbered_phases():
    assert q._community_values("International City", MASTERS, TABLE) == MASTERS[:2]


def test_a_named_phase_or_roman_community_is_never_widened():
    assert q._community_values("International City Phase 2", MASTERS, TABLE) == ["INTERNATIONAL CITY PHASE 2"]
    assert q._community_values("Arabian Ranches", MASTERS, TABLE) == ["ARABIAN RANCHES"]
    assert q._community_values("Dubai Marina", MASTERS, TABLE) == ["DUBAI MARINA"]


@pytest.mark.parametrize("text, expected", [("AED 15 per sq ft service charge on 750 sq ft", 11250),
                                            ("AED 20/sqft for 1,000 sq ft", 20000),
                                            ("15 per sq ft", None), ("AED 15 per sq ft on 70 sqm", None),
                                            ("AED 15 per sq ft on 700 sq ft or 900 sq ft", None)])
def test_rate_times_area_only_when_one_rate_and_one_area_share_a_unit(text, expected):
    assert sc._per_area_product(text) == expected


def test_net_yield_with_rate_per_area_and_yearly_rent_is_calculated():
    question = ("If I buy an apartment for AED 1.2M and rent it for AED 85,000 a year with AED 15 per sq ft "
                "service charge on 750 sq ft, what is my net yield?")
    plan = {"route": "buyer_calculation", "requested_action": "calculate", "information_source": "none",
            "evidence_sources": ["user_inputs"], "scope": "fresh", "subject": "unspecified",
            "calculation": "typed_noi", "requested_metric": "net_yield", "task_relation": "new", "operands": [
        {"field": "purchase_price", "basis": "AED 1.2M", "value": 1200000},
        {"field": "annual_rent", "basis": "AED 85,000 a year", "value": 85000},
        {"field": "annual_operating_costs", "basis": "AED 15 per sq ft service charge on 750 sq ft", "value": 11250}]}
    plan["standalone_question"] = question
    result = sc.typed_calculation(question, plan)
    assert result.issue is None and "6.15%" in result.answer and "73,750" in result.answer


def test_an_invented_amount_is_still_refused():
    question = "If I buy for AED 1.2M and rent it for AED 85,000 a year with AED 15 per sq ft on 750 sq ft, net yield?"
    plan = {"route": "buyer_calculation", "requested_action": "calculate", "information_source": "none",
            "evidence_sources": ["user_inputs"], "scope": "fresh", "subject": "unspecified",
            "calculation": "typed_noi", "requested_metric": "net_yield", "task_relation": "new", "operands": [
        {"field": "purchase_price", "basis": "AED 1.2M", "value": 1200000},
        {"field": "annual_rent", "basis": "AED 85,000 a year", "value": 95000},
        {"field": "annual_operating_costs", "basis": "AED 15 per sq ft on 750 sq ft", "value": 12000}]}
    plan["standalone_question"] = question
    result = sc.typed_calculation(question, plan)
    assert result is None or result.issue


def test_small_talk_without_a_known_reply_goes_to_the_general_writer():
    import run
    assert run._classify_small_talk("Tell me a joke") is None
    assert run._classify_small_talk("hi") is not None


@pytest.mark.parametrize("text, expected", [("off-plan projects in JVT handing over in 2027", {"min": 2027, "max": 2027}),
                                            ("projects completing in 2026", {"min": 2026, "max": 2026}),
                                            ("remove the ones handing over after 2027", {"max": 2027}),
                                            ("handover before 2028", {"max": 2027}),
                                            ("projects built in 2019", None)])
def test_a_handover_year_is_read_as_a_handover_filter(text, expected):
    import run
    assert run._handover_bound(text) == expected


def test_a_handover_year_is_not_called_a_sales_period():
    from app.answers.advice_turn import scope_note
    said = "Median recorded sale (last 12 months)"
    assert scope_note("Show me off-plan projects in JVT handing over in 2027", said) is None
    assert scope_note("What was the median price in JVT in 2025?", said)


def test_area_market_yield_metric_ids_are_valid_but_unknown_ids_are_not():
    from app.answers.semantic_contract import _invalid_metric_ids
    assert not _invalid_metric_ids({"requested_action": "area_market", "requested_metrics": ["gross_rental_yield"]})
    assert _invalid_metric_ids({"requested_action": "area_market", "requested_metrics": ["made_up_metric"]})
    assert _invalid_metric_ids({"requested_action": "project_comparison", "requested_metrics": ["gross_rental_yield"]})


def test_a_digit_or_roman_numeral_names_the_same_registry_place(monkeypatch):
    from app.retrieval import propai_catalog as catalog
    seen = {}

    def fetch(sql, params=()):
        seen["keys"] = params[0]
        return [{"label": "SOBHA HARTLAND II", "level": "master"}] if "SOBHAHARTLANDII" in params[0] else []

    monkeypatch.setattr(catalog, "fetch", fetch)
    monkeypatch.setattr(catalog, "_static_dubai_names", lambda: {})
    monkeypatch.setattr(catalog, "canonical_area_name", lambda raw, aliases=None: raw)
    assert catalog.exact_catalog_area("Sobha Hartland 2") == ("Sobha Hartland II", "master")
    assert catalog.exact_catalog_area("Sobha Hartland II") == ("Sobha Hartland II", "master")
    assert catalog.exact_catalog_area("Sobha Hartland") is None


class _Memory:
    def __init__(self, turns):
        self.turns = turns

    def context(self):
        return {"recent_turns": self.turns}


AGENTS = [{"name": "Ana Lee", "brn": "11111", "agency_name": "Alpha Realty", "card_rank": "Five Star"},
          {"name": "Omar Q", "brn": "22222", "agency_name": "Beta Homes", "card_rank": "Five Star"}]


def test_shown_agent_cards_are_kept_for_the_next_turn():
    import run
    reply = run._broker_reply("Find agents in Palm Jumeirah", "Here are 2 agents.", AGENTS)
    assert reply["retrieval_result"]["_displayed_agents"][1]["brn"] == "22222"


@pytest.mark.parametrize("question, names", [("What is their BRN?", ["Ana Lee", "Omar Q"]),
                                             ("Which agency is the second one with?", ["Omar Q"])])
def test_a_follow_up_about_shown_agents_is_answered_from_the_cards(question, names):
    import run
    reply = run._shown_agents_followup(question, _Memory([{"answer": "x", "displayed_agents": AGENTS}]))
    for name in names:
        assert name in reply["fast_answer"]
    assert ("11111" in reply["fast_answer"]) == ("Ana Lee" in names)
    assert "broker" not in reply["fast_answer"].lower()


@pytest.mark.parametrize("question", ["What is their BRN?", "Find agents in Dubai Marina", "Show me more agents"])
def test_no_cards_or_a_new_search_is_not_a_shown_agent_follow_up(question):
    import run
    memory = _Memory([{"answer": "x", "displayed_agents": AGENTS}])
    if question == "What is their BRN?":
        memory = _Memory([{"answer": "x"}])
    assert run._shown_agents_followup(question, memory) is None


def test_a_follow_up_target_counts_only_when_the_conversation_named_it():
    import run
    memory = _Memory([{"user_question": "Tell me about Sobha Hartland 2", "answer": "Sobha Hartland 2 sales"}])
    assert run._named_in_recent_turns(memory, "Sobha Hartland 2")
    assert not run._named_in_recent_turns(memory, "Emaar Beachfront")


def test_there_points_at_the_communities_of_the_previous_answer(monkeypatch):
    import run
    from app.answers import area_comparison
    from app.retrieval import propai_catalog
    monkeypatch.setattr(area_comparison, "areas_in", lambda text: ["JVC", "Dubai Marina"] if "JVC" in text else [])
    monkeypatch.setattr(propai_catalog, "exact_catalog_area", lambda name: (name, "master"))
    memory = _Memory([{"answer": "JVC and Dubai Marina suit your budget."}])
    assert run._areas_from_previous_answer("Show me villas there", memory) == [("JVC", "master"), ("Dubai Marina", "master")]
    assert run._areas_from_previous_answer("Show me villas", memory) == []


def test_payment_plans_for_shown_projects_come_from_each_project_record(monkeypatch):
    import run
    from app.retrieval import propai_catalog
    plans = {"K1": {"payment_plans": [{"payment_plan": "60/40", "down_payment": 0.2, "pre_handover": 0.6,
                                       "on_handover": 0.4, "post_handover": 0}]}, "K2": {"payment_plans": []}}
    monkeypatch.setattr(propai_catalog, "project_payment_plans", lambda project_key=None, name=None: plans.get(project_key))
    turn = run._shown_payment_plans_turn("What is the payment plan?", [{"name": "Alpha", "key": "K1"}, {"name": "Beta", "key": "K2"}])
    answer = turn["fast_answer"]
    assert "**Alpha**: **60/40**, 20% down payment, 60% before handover, 40% on handover." in answer
    assert "**Beta**: no payment plan on record." in answer and "after handover" not in answer


def test_net_yield_with_rate_and_area_given_as_two_operands_is_calculated():
    question = ("If I buy an apartment for AED 1.2M and rent it for AED 85,000 a year with AED 15 per sq ft "
                "service charge on 750 sq ft, what is my net yield?")
    plan = {"route": "buyer_calculation", "requested_action": "calculate", "information_source": "none",
            "evidence_sources": ["user_inputs"], "scope": "fresh", "subject": "unspecified", "standalone_question": question,
            "calculation": "typed_noi", "requested_metric": "net_yield", "task_relation": "new", "operands": [
                {"field": "purchase_price", "basis": "AED 1.2M", "value": 1200000},
                {"field": "annual_rent", "basis": "AED 85,000 a year", "value": 85000},
                {"field": "service_charge_rate", "basis": "AED 15 per sq ft", "value": 15},
                {"field": "area_sqft", "basis": "750 sq ft", "value": 750}]}
    result = sc.typed_calculation(question, plan)
    assert result.issue is None and "6.15%" in result.answer
