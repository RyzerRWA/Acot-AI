"""Follow-ups the planner already resolved are answered, not turned back into a question (any detail, any place)."""
import run


class _Memory:
    def __init__(self, turns):
        self._turns = turns

    def context(self):
        return {"recent_turns": self._turns}


TURNS = [{"user": "Compare Sobha Hartland and Damac Hills 2", "assistant": "Sobha Hartland vs DAMAC Hills 2 ..."}]


def test_comparison_targets_named_earlier_in_the_conversation_are_kept():
    decision = {"entities": [{"kind": "area", "name": "Sobha Hartland", "role": "target"},
                             {"kind": "area", "name": "Damac Hills 2", "role": "target"}]}
    assert run._planner_targets_in_conversation(_Memory(TURNS), decision, "area") == ["Sobha Hartland", "Damac Hills 2"]


def test_targets_the_conversation_never_named_are_not_invented():
    decision = {"entities": [{"kind": "area", "name": "Palm Jumeirah", "role": "target"},
                             {"kind": "area", "name": "Sobha Hartland", "role": "reference"},
                             {"kind": "project", "name": "Damac Hills 2", "role": "target"}]}
    assert run._planner_targets_in_conversation(_Memory(TURNS), decision, "area") == []


def test_a_broken_memory_gives_no_targets():
    class Broken:
        def context(self):
            raise RuntimeError

    assert run._planner_targets_in_conversation(Broken(), {"entities": [{"kind": "area", "name": "x", "role": "target"}]}, "area") == []


def test_card_fields_still_use_the_saved_cards():
    assert {"developer", "price", "handover", "bedrooms", "amenities", "status", "size"} == set(run._SHOWN_CARD_ATTRIBUTES)


def test_comparison_follow_up_adds_names_only_when_continuing():
    decision = {"task_relation": "continue",
                "entities": [{"kind": "area", "name": "Sobha Hartland", "role": "target"},
                             {"kind": "area", "name": "Damac Hills 2", "role": "target"}]}
    assert run._with_conversation_targets([], _Memory(TURNS), decision, str) == ["Sobha Hartland", "Damac Hills 2"]
    assert run._with_conversation_targets(["Sobha Hartland"], _Memory(TURNS), decision, str) == ["Sobha Hartland", "Damac Hills 2"]
    assert run._with_conversation_targets([], _Memory(TURNS), {**decision, "task_relation": "new"}, str) == []
    assert run._with_conversation_targets(["A", "B"], _Memory(TURNS), decision, str) == ["A", "B"]


def test_a_restated_price_label_keeps_the_displayed_comparison():
    from app.answers.plan_scope import shown_comparison_keeps_scope

    plan = {"requested_action": "project_comparison", "subject": "shown_projects",
            "requested_metric": "median_sale_price", "attribute": "cheapest projects"}
    assert shown_comparison_keeps_scope(plan, {}) is True
    assert shown_comparison_keeps_scope({**plan, "attribute": "developer"}, {}) is False
    assert shown_comparison_keeps_scope({**plan, "requested_metric": None}, {}) is False
    assert shown_comparison_keeps_scope({**plan, "requested_metric": "service_charge"}, {}) is False


import pytest


@pytest.mark.parametrize("label, expected", [("price", "median_sale_price"), ("cheapest_project", "median_sale_price"),
                                             ("most expensive", "median_sale_price"), ("lowest price", "median_sale_price"),
                                             ("price_per_sqft", "price_per_sqft"), ("median_annual_rent", "median_annual_rent"),
                                             ("service_charge", "service_charge"), ("gross_yield", "gross_yield"),
                                             ("sale_count", "sale_count")])
def test_price_wording_maps_to_the_card_sale_price_only(label, expected):
    from app.answers.plan_scope import normalize_card_sales_metric

    assert normalize_card_sales_metric(label) == expected
