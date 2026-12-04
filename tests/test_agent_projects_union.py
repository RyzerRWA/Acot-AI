from app.retrieval import propai_catalog as catalog


def test_agent_projects_union_includes_live_agent_listing_and_omits_private_contact(monkeypatch):
    calls = []

    def fake_fetch(sql, params=()):
        calls.append((sql, params))
        if "unique_projects" in sql:
            return [
                {
                    "key": "agent_project_11111111-1111-1111-1111-111111111111",
                    "location_key": None,
                    "name": "Valia Tower",
                    "developer": "Emaar",
                    "area": "Dubai Creek Harbour",
                    "master_project": "Dubai Creek Harbour",
                    "offplan_status": "On Sale",
                    "end_date": None,
                    "description": "Waterfront residences.",
                    "agent_price_from": 1600000,
                    "agent_bed_min": 1,
                    "agent_bed_max": 3,
                    "agent_handover": "Q3 2028",
                }
            ]
        if "acot.agent_listing_files" in sql:
            return [
                {
                    "listing_id": "11111111-1111-1111-1111-111111111111",
                    "url": "https://cdn.example/valia-1.jpg",
                }
            ]
        return []

    monkeypatch.setattr(catalog, "fetch", fake_fetch)
    monkeypatch.setattr(catalog, "_add_sale_facts", lambda *args, **kwargs: None)
    monkeypatch.setattr(catalog, "_add_rent_yield", lambda *args, **kwargs: None)

    projects, total = catalog.agent_projects({"communities": ["Dubai Creek Harbour"]}, limit=8)
    assert total == 1
    assert len(projects) == 1
    p = projects[0]
    assert p["key"] == "agent_project_11111111-1111-1111-1111-111111111111"
    assert p["name"] == "Valia Tower"
    assert p["price"] == 1600000
    assert p["photos"] == ["https://cdn.example/valia-1.jpg"]
    assert p["source"] == "agent_listing"

    # Union SQL filters strictly to live rows and never selects developerPhone/developerEmail
    union_sql = calls[0][0]
    assert "from acot.agent_listings l" in union_sql
    assert "l.status = 'live'" in union_sql
    assert "developerPhone" not in union_sql
    assert "developerEmail" not in union_sql


def test_agent_by_id_resolves_agent_project_key(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "agent_projects",
        lambda filters, limit=8, **kwargs: (
            [{"key": filters["key"], "name": "Valia Tower"}] if filters.get("key") == "agent_project_abc" else [],
            1 if filters.get("key") == "agent_project_abc" else 0,
        ),
    )
    hit = catalog.agent_by_id("agent_project_abc")
    assert hit == {"key": "agent_project_abc", "name": "Valia Tower"}
