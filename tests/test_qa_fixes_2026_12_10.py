"""Checks for the 2026-12-10 QA fixes that need no database or model."""
from datetime import date

import run
from app.retrieval import dld_query


def test_sales_and_rents_metrics_come_from_both_tables(monkeypatch):
    spec = {"answerable": True, "table": "sales", "places": ["Gemz by Danube"], "date_from": "2026-06-10",
            "date_to": "2026-12-11", "filters": [{"field": "bedrooms", "op": "eq", "value": "2"}], "group_by": [],
            "metrics": [{"fn": "median", "field": "price"}, {"fn": "median", "field": "annual_rent"}],
            "mode": "aggregate", "order_by": "", "order_dir": "desc", "limit": 0}
    monkeypatch.setattr(dld_query, "_places_clause", lambda *a: ("", [], []))
    seen = []
    monkeypatch.setattr(dld_query, "fetch", lambda sql, params: seen.append(sql) or [
        {"metric_1_median_annual_rent": 105000.0, "metric_2_count_none": 57.0}])
    rows, sql = dld_query._with_other_table(spec, date(2026, 12, 10), [{"metric_1_median_price": 1742500.0}], "S")
    assert "public.propai_rents" in seen[0]
    assert rows == [{"metric_1_median_price": 1742500.0, "metric_1_median_annual_rent": 105000.0,
                     "metric_0_rents_records": 57.0}]
    # A spec whose metrics are all in its own table is left alone.
    only_sales = {**spec, "metrics": [{"fn": "median", "field": "price"}]}
    assert dld_query._with_other_table(only_sales, date(2026, 12, 10), [{"x": 1}], "S") == ([{"x": 1}], "S")


def test_short_information_replies_decode():
    assert run._project_information_choices("Project details and sales.") == ["project_detail", "sales_list"]
    assert run._project_information_choices("Include rental information also.") == ["registered_rents"]
    assert run._project_information_choices("Just the rents") == ["registered_rents"]
    assert run._project_information_choices("Compare the first and third projects.") == []


def test_latest_record_versus_latest_date():
    assert run._SHOW_SALE_RECORD_ASK.search("Show me the latest recorded transaction for this project.")
    assert not run._SHOW_SALE_RECORD_ASK.search("When was the latest sale?")
    assert not run._SHOW_SALE_RECORD_ASK.search("What is the latest transaction date in your data?")


def test_each_community_quota_phrases():
    assert run._EACH_PLACE_ASK.search("Show me three projects from each community.")
    assert run._EACH_PLACE_ASK.search("two in every area")
    assert not run._EACH_PLACE_ASK.search("Show me more.")


def test_numbered_community_not_widened_to_parent(monkeypatch):
    seen = []
    monkeypatch.setattr(dld_query, "_resolved", lambda raw: {"Damac Hills 2": "Damac Hills", "JVC": "Jumeirah Village Circle"}.get(raw))
    monkeypatch.setattr(dld_query, "_place_match", lambda names, *a: seen.append(names) or ("true", []))
    dld_query._places_clause(["Damac Hills 2", "JVC"], {}, "", "")
    assert "damac hills" not in seen[0] and "damac hills ii" in seen[0]
    assert "jumeirah village circle" in seen[1]


def test_handover_bound_phrases():
    assert run._handover_bound("Remove the ones handing over after 2027.") == {"max": 2027}
    assert run._handover_bound("Only show projects handing over by 2027") == {"max": 2027}
    assert run._handover_bound("Keep the ones with handover before 2028") == {"max": 2027}
    assert run._handover_bound("Exclude projects completing before 2026") == {"min": 2026}
    assert run._handover_bound("Show me more.") is None


def test_handover_bound_survives_state_patch():
    from app.memory.dialogue_state import normalize_dialogue_state, patch_dialogue_state

    state = normalize_dialogue_state({"action": "search", "place": "Dubai Creek Harbour", "handover_years": {"max": 2027}})
    assert state["handover_years"] == {"max": 2027}
    assert patch_dialogue_state(state, {"offset": 0})["handover_years"] == {"max": 2027}
    assert normalize_dialogue_state({"action": "search", "place": "JVC"})["handover_years"] is None


def test_income_affordability_limits():
    from app.answers.finance_calc import affordability_limits, pmt

    limits = affordability_limits("I earn AED 40,000 a month. What can I afford to buy in Arjan with a mortgage?")
    assert limits["installment"] == 20_000 and limits["years"] == 25
    for rate, loan, price in limits["rows"]:
        assert abs(pmt(rate / 1200, 300, loan) - 20_000) < 0.01 and abs(price * 0.8 - loan) < 0.01
    yearly = affordability_limits("My salary is 600k per year, how much can I borrow at 4.25% over 20 years?")
    assert yearly["income"] == 50_000 and [r for r, *_ in yearly["rows"]] == [4.25]
    assert yearly["rows"][0][2] > 5_000_000 and abs(yearly["rows"][0][2] * 0.7 - yearly["rows"][0][1]) < 0.01
    assert affordability_limits("What can I afford in Arjan?") is None


def test_offplan_search_filter_is_kept():
    from app.memory.dialogue_state import normalize_dialogue_state, patch_dialogue_state

    state = normalize_dialogue_state({"action": "search", "place": "Dubai Creek Harbour", "offplan_only": True})
    assert patch_dialogue_state(state, {"handover_years": {"max": 2027}})["offplan_only"] is True
    assert normalize_dialogue_state({"action": "search", "ready_only": True, "offplan_only": True})["offplan_only"] is False
    assert run._OFF_PLAN_ASK.search("Show me off-plan projects in Dubai Creek Harbour.")
