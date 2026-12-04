from datetime import date

import pytest

from app.retrieval import dld_query

TODAY = date(2026, 12, 4)
NAMES = {  # DLD spellings as stored, per name column
    "master_project_prop_ai": ["JUMEIRAH VILLAGE CIRCLE", "JUMEIRAH VILLAGE TRIANGLE", "JUMERIAH BEACH RESIDENCE  - JBR",
                               "ARABIAN RANCHES", "ARABIAN RANCHES II", "SOBHA HARTLAND II"],
    "project_name_prop_ai": ["AZIZI VENICE", "AZIZI VENICE 15", "AZIZI VENICE 3", "AZIZI VENICE HEIGHTS PLAZA"],
    "building_name_prop_ai": ["AZIZI VENICE 15 - BUILDING B"],
    "area_name_prop_ai": ["AL BARSHA SOUTH FOURTH"],
}


@pytest.fixture(autouse=True)
def no_database(monkeypatch):
    monkeypatch.setattr(dld_query, "_names_in_window", lambda *a: NAMES)
    monkeypatch.setattr(dld_query, "_resolved", {"jvc": "Jumeirah Village Circle", "jvt": "Jumeirah Village Triangle",
                                                 "jbr": "Jumeirah Beach Residence"}.get)


def spec(**kw):
    base = {"answerable": True, "table": "sales", "places": [], "date_from": "2026-01-01", "date_to": "2026-12-05",
            "filters": [], "group_by": [], "metrics": [{"fn": "count", "field": "none"}], "mode": "aggregate",
            "order_by": "", "order_dir": "desc", "limit": 5}
    return {**base, **kw}


def place_values(place):
    _, params = dld_query.compile_spec(spec(places=[place]), TODAY)
    return [v for p in params if isinstance(p, list) for v in p]


def test_values_are_bound_parameters_never_sql():
    evil = "Yes'; drop table propai_sales; --"
    sql, params = dld_query.compile_spec(spec(places=["JVC"], filters=[{"field": "mortgage", "op": "eq", "value": evil}]), TODAY)
    assert "drop table" not in sql and evil in params and sql.count("%s") == len(params)


def test_places_match_dld_spellings():
    assert place_values("jvc") == ["JUMEIRAH VILLAGE CIRCLE"]
    assert place_values("JBR") == ["JUMERIAH BEACH RESIDENCE  - JBR"]  # typo and alias suffix in the register
    assert place_values("Sobha Hartland 2") == ["SOBHA HARTLAND II"]
    assert place_values("Arabian Ranches") == ["ARABIAN RANCHES"]  # II is a separate community


def test_numbered_phases_and_buildings_belong_to_the_project():
    values = place_values("Azizi Venice")
    assert {"AZIZI VENICE", "AZIZI VENICE 15", "AZIZI VENICE 3", "AZIZI VENICE 15 - BUILDING B"} <= set(values)
    assert "AZIZI VENICE HEIGHTS PLAZA" not in values


def test_unknown_place_matches_nothing():
    sql, _ = dld_query.compile_spec(spec(places=["Atlantis Moon"]), TODAY)
    assert "(false)" in sql


def test_compare_places_groups_by_requested_place():
    sql, params = dld_query.compile_spec(spec(places=["jvc", "jvt"], group_by=["place"],
                                              metrics=[{"fn": "median", "field": "price"}]), TODAY)
    assert "as place" in sql and "group by 1" in sql and sql.count("%s") == len(params)
    assert "jvc" in params and "jvt" in params  # labels for the two groups


def test_unknown_field_for_table_is_refused():
    with pytest.raises(ValueError):
        dld_query.compile_spec(spec(table="rents", filters=[{"field": "mortgage", "op": "eq", "value": "Yes"}]), TODAY)


def test_future_end_date_is_capped_at_today():
    _, params = dld_query.compile_spec(spec(date_to="2027-01-01"), TODAY)
    assert "2026-12-05" in params and "2027-01-01" not in params


def test_scope_is_plain_words():
    text = dld_query.describe(spec(filters=[{"field": "bedrooms", "op": "eq", "value": "0"}]), TODAY)
    assert "1 Jan 2026 to 4 Dec 2026" in text and "bedrooms is studio" in text
