from datetime import date

from app.retrieval import dld_query


def test_card_rates_are_the_gross_yield():
    # Prop-AI International City Phase 2 apartments: 72 rent psf / 878 price psf.
    assert dld_query.yield_from_rates(72, 878) == 8.2
    # DIP First villas card: 45 / 910.
    assert dld_query.yield_from_rates(45, 910) == 4.95
    assert dld_query.yield_from_rates(0, 878) is None


def test_yield_query_uses_ready_psf_and_drops_part_shares(monkeypatch):
    captured = {}

    monkeypatch.setattr(dld_query, "_places_clause", lambda *args, **kwargs: ("", [], []))

    def fake_fetch(sql, params):
        captured["sql"] = sql
        captured["params"] = params
        return [{
            "community": "INTERNATIONAL CITY PHASE 2",
            "sales": 130,
            "rents": 824,
            "projects": 4,
            "typical_price": 500000,
            "typical_annual_rent": 97500,
            "price_per_sqft": 878,
            "rent_per_sqft": 72,
            "gross_yield_pct": 8.2,
        }]

    monkeypatch.setattr(dld_query, "fetch", fake_fetch)
    rows, sql = dld_query._yield_rows({
        "places": [],
        "group_by": ["community"],
        "filters": [{"field": "property_type", "op": "eq", "value": "Apartment"}],
        "limit": 10,
    }, date(2026, 12, 29))

    assert "development_status = 'Existing'" in sql
    assert "100.0 * r.rent_psf / s.price_psf" in sql
    assert "0.75" in sql
    assert "contract_months between 11 and 13" in sql
    assert "units_in_contract = 1" in sql
    assert "s.projects >= 2" in sql
    assert "rent / price" not in sql.replace(" ", "")
    assert rows[0]["gross_yield_pct"] == 8.2
    assert rows[0]["rent_per_sqft"] == 72
    assert "median rent per sq ft" in rows[0]["yield_method"]
    # 97,500 / 500,000 is the old rent/price method; the returned yield is the psf figure.
    assert rows[0]["gross_yield_pct"] != round(97500 / 500000 * 100, 2)


def test_named_community_yield_does_not_require_two_projects(monkeypatch):
    monkeypatch.setattr(dld_query, "_places_clause", lambda *args, **kwargs: ("master_project_prop_ai = %s", ["INTERNATIONAL CITY PHASE 2"], []))
    captured = {}

    def fake_fetch(sql, params):
        captured["sql"] = sql
        return []

    monkeypatch.setattr(dld_query, "fetch", fake_fetch)
    dld_query._yield_rows({
        "places": ["International City Phase 2"],
        "filters": [{"field": "property_type", "op": "eq", "value": "Apartment"}],
    }, date(2026, 12, 29))
    assert "s.projects >= 2" not in captured["sql"]
    assert "development_status = 'Existing'" in captured["sql"]
    assert "group by true" not in captured["sql"]
