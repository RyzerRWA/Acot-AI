import run
from app.answers.latest_sale_evidence import apply_sale_segment


def test_off_plan_set_filters_off_plan_and_clear_drops_it():
    scope = {}
    assert apply_sale_segment(scope, {"ready": False}, {"ready": {"operation": "set", "value": "false"}}, "off plan sales jvc")
    assert scope["status"] == "Off-Plan"
    unasked = {}
    apply_sale_segment(unasked, {"ready": False}, {"ready": {"operation": "set", "value": "false"}}, "how active is jvc")
    assert "status" not in unasked
    assert apply_sale_segment(scope, {"ready": False}, {"ready": {"operation": "clear"}}) and "status" not in scope


def test_segment_values_map_to_status_and_unknown_is_refused():
    scope = {}
    assert apply_sale_segment(scope, {}, {"sale_segment": {"operation": "set", "value": "off_plan"}})
    assert scope == {"status": "Off-Plan"}
    assert apply_sale_segment(scope, {}, {"sale_segment": {"operation": "set", "value": "repeat_sales"}})
    assert scope["repeat_sales"] is True
    assert not apply_sale_segment({}, {}, {"sale_segment": {"operation": "set", "value": "cash_buyers"}})


def test_answer_names_the_status_filter():
    assert run._status_bit({"sales_scope": {"status": "Off-Plan"}}) == "off-plan "
    assert run._status_bit({}) == ""
