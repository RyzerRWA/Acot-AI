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
