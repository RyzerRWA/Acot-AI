"""One place, several stored names: DLD master labels and home types (data fixes, Dec 2026)."""

from app.retrieval import propai_catalog as catalog


def _places(monkeypatch, rows):
    monkeypatch.setattr(catalog, "_MASTER_SIBLINGS", None)
    monkeypatch.setattr(catalog, "fetch", lambda *a, **k: rows)


def test_master_with_generic_last_word_includes_its_sibling(monkeypatch):
    _places(monkeypatch, [
        {"area": "HADAEQ SHEIKH MOHAMMED BIN RASHID", "label": "DUBAI HILLS"},
        {"area": "HADAEQ SHEIKH MOHAMMED BIN RASHID", "label": "DUBAI HILLS ESTATE"},
        {"area": "HADAEQ SHEIKH MOHAMMED BIN RASHID", "label": "DUBAI HILLS - PARKWAYS"},
        {"area": "AL WASL", "label": "AL WASL DISTRICT"},
        {"area": "AL WASL", "label": "AL WASL"},
    ])
    assert catalog.master_siblings("Dubai Hills Estate") == ["DUBAI HILLS"]
    assert catalog.master_siblings("dubai hills") == ["DUBAI HILLS ESTATE"]
    assert catalog.master_siblings("Al Wasl") == ["AL WASL DISTRICT"]
    names = catalog._expanded(["Dubai Hills Estate"])
    assert names[0] == "Dubai Hills Estate" and "DUBAI HILLS" in names
    assert "DUBAI HILLS - PARKWAYS" not in names  # a named sub-phase stays its own place


def test_names_in_other_areas_or_with_a_real_word_apart_are_not_merged(monkeypatch):
    _places(monkeypatch, [
        {"area": "MIRDIF", "label": "MIRDIF"},
        {"area": "MIRDIF", "label": "MIRDIF HILLS"},
        {"area": "DUBAI INVESTMENT PARK SECOND", "label": "DAMAC RIVERSIDE"},
        {"area": "DUBAI INVESTMENT PARK SECOND", "label": "DAMAC RIVERSIDE VIEW"},
        {"area": "AREA ONE", "label": "PALM ESTATE"},
        {"area": "AREA TWO", "label": "PALM"},
    ])
    assert catalog.master_siblings("Mirdif") == []
    assert catalog.master_siblings("Damac Riverside") == []
    assert catalog.master_siblings("Palm") == []


def test_no_database_means_no_widening(monkeypatch):
    monkeypatch.setattr(catalog, "_MASTER_SIBLINGS", None)

    def down(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(catalog, "fetch", down)
    assert catalog.master_siblings("Dubai Hills") == []


def test_numbered_place_adds_its_stored_roman_label(monkeypatch):
    _places(monkeypatch, [])
    monkeypatch.setattr(catalog, "_NUMBERED_LABELS", {})
    monkeypatch.setattr(catalog, "exact_catalog_area",
                        lambda name: ("Arabian Ranches III", "master") if name.endswith("3") else None)
    assert catalog._expanded(["Arabian Ranches 3"]) == ["Arabian Ranches 3", "Arabian Ranches III"]
    assert catalog._expanded(["Dubai Marina"]) == ["Dubai Marina"]


def test_townhouse_sales_use_villa_records_of_townhouse_developments():
    sql = catalog.townhouse_sale_sql("propai_sales")
    assert "property_sub_type_en = 'Villa'" in sql  # DLD registers townhouses as villas
    assert "townhouse.description" in sql and "townhouse.name" in sql
    assert catalog._browse_sale_filters({"property_types": ["townhouses"]}) == [f"({sql})"]
    assert catalog._browse_sale_filters({"property_types": ["villa"]}) == [f"({catalog.VILLA_SALE_SQL})"]


def test_rankings_count_a_community_once_under_its_longest_label(monkeypatch):
    _places(monkeypatch, [
        {"area": "HADAEQ SHEIKH MOHAMMED BIN RASHID", "label": "DUBAI HILLS"},
        {"area": "HADAEQ SHEIKH MOHAMMED BIN RASHID", "label": "DUBAI HILLS ESTATE"},
    ])
    sql = catalog.master_group_sql("m")
    assert sql == "(case upper(btrim(m)) when 'DUBAI HILLS' then 'DUBAI HILLS ESTATE' else m end)"
    _places(monkeypatch, [])
    assert catalog.master_group_sql("m") == "m"
