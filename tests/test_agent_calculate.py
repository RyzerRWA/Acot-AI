import asyncio

from app.agent import calculate as calc


def _run(args, seen=(), question=""):
    ctx = {"seen_numbers": calc.numbers_in(list(seen)), "question": question}
    return asyncio.run(calc.calculate(args, ctx))


def test_yield_and_change():
    assert _run({"operation": "yield", "price": 1485000, "annual_rent": 120000}, [1485000, 120000])["gross_yield_pct"] == 8.08
    out = _run({"operation": "change", "old": 100, "new": 112}, [100, 112])
    assert out["pct_change"] == 12.0 and out["direction"] == "up"


def test_rank_needs_eight_sales_and_eight_rents():
    items = [{"name": "A", "gross_yield_pct": 9.0, "sales_count": 4, "rent_contracts": 50},
             {"name": "B", "gross_yield_pct": 8.0, "sales_count": 20, "rent_contracts": 30},
             {"name": "C", "gross_yield_pct": 7.0, "sales_count": 20, "rent_contracts": 5},
             {"name": "D", "sales_count": 20}]
    out = _run({"operation": "rank", "items": items, "by": "gross_yield_pct"}, [9.0, 8.0, 7.0, 4, 50, 20, 30, 5])
    assert [r["name"] for r in out["ranked"]] == ["B"]
    assert {r["name"] for r in out["limited_data"]} == {"A", "C"} and out["no_data"] == ["D"]


def test_scenario_labels_assumptions_and_what_ifs():
    out = _run({"operation": "scenario", "price": 2000000, "annual_rent": 120000, "down_payment_pct": 25,
                "assumptions": {"mortgage_rate_pct": 5}}, [120000], "2M apartment with 25% down")
    assert out["cash_needed"] == 500000 + 120000
    assert out["assumptions_from_user"] == ["mortgage_rate_pct"] and "dld_fee_pct" in out["assumptions_defaulted"]
    assert set(out["what_if"]) == {"rent_down_10pct", "rate_up_1pt"}


def test_made_up_inputs_are_refused():
    assert _run({"operation": "yield", "price": 1234567, "annual_rent": 99999})["ok"] is False


def test_net_yield_deducts_vacancy_service_and_maintenance():
    question = ("If I purchase a property for AED 350,000 and receive an annual rent of AED 30,000, with AED 4,500 "
                "in service charges, AED 1,500 in maintenance expenses and one month of vacancy per year, what is "
                "my gross rental yield and net rental yield?")
    out = _run({"operation": "yield", "price": 350000, "annual_rent": 30000}, [350000, 30000], question)
    assert out["gross_yield_pct"] == 8.57
    assert out["vacancy_loss_aed"] == 2500
    assert out["collected_rent_aed"] == 27500
    assert out["annual_expenses_aed"] == 6000
    assert out["net_annual_income_aed"] == 21500
    assert out["net_yield_pct"] == 6.14
    no_vacancy = _run({"operation": "yield", "price": 350000, "annual_rent": 30000,
                       "assumptions": {"service_charge_aed": 4500, "maintenance_aed": 1500, "vacancy_months": 0}},
                      [350000, 30000, 4500, 1500])
    assert no_vacancy["net_yield_pct"] == 6.86
    assert _run({"operation": "yield", "price": 350000, "annual_rent": 30000, "vacancy_months": 13},
                [350000, 30000, 13], "vacancy 13 months")["ok"] is False


def test_reverse_yield_returns_a_maximum_price():
    out = _run({"operation": "max_price", "annual_rent": 30000, "target_yield_pct": 8}, [30000, 8],
               "I want an 8% gross yield and the rent is AED 30,000. What maximum price should I pay?")
    assert out["max_price_aed"] == 375000
    assert out["check_yield_pct"] == 8.0


def test_payment_plan_flags_a_total_over_100():
    out = _run({"operation": "payment_plan", "items": [
        {"name": "down payment", "pct": 20}, {"name": "construction", "pct": 70}, {"name": "handover", "pct": 30}]},
        [20, 70, 30], "20% down, 70% construction, 30% handover")
    assert out["total_pct"] == 120 and out["status"] == "conflict" and out["difference_pct"] == 20
    valid = _run({"operation": "payment_plan", "items": [
        {"name": "down payment", "pct": 20}, {"name": "construction", "pct": 50}, {"name": "handover", "pct": 30}]},
        [20, 50, 30])
    assert valid["total_pct"] == 100 and valid["status"] == "valid"


def test_area_typical_rent_and_price_are_not_yield_inputs():
    ctx = {"seen_numbers": calc.numbers_in([723000, 63000]), "question": "France Cluster yield",
           "yield_rows": [{"typical_price": 723000, "typical_annual_rent": 63000, "gross_yield_pct": 9.16,
                           "rent_per_sqft": 63.0, "price_per_sqft": 688.0}]}
    out = asyncio.run(calc.calculate({"operation": "yield", "price": 723000, "annual_rent": 63000}, ctx))
    assert out["ok"] is False
    assert "9.16" in out["error"] and "63.0" in out["error"]
