from app.retrieval import propai_catalog as catalog


def test_filtered_pages_count_all_eligible_projects_and_stop_at_last_page(monkeypatch):
    candidates = [
        dict(key=f"k{i}", location_key=f"l{i}", name=f"Project {i:03d}")
        for i in range(320)
    ]

    def fetch(sql, params):
        if "unique_projects" in sql:
            return candidates[:params[-1]] if sql.strip().endswith("limit %s") else candidates
        return [{"n": len(candidates)}]

    def sales(projects, **kwargs):
        for project in projects:
            i = int(project["id"][1:])
            if i % 5:  # Some candidates lack qualifying sale evidence, including past row 200.
                project.update(price=900000 + i, last_sale="2026-02-01", bedroom_min=1, bedroom_max=1)

    monkeypatch.setattr(catalog, "fetch", fetch)
    monkeypatch.setattr(catalog, "_add_sale_facts", sales)
    for name in ("_attach_photos", "_attach_brochures", "_add_rent_yield"):
        monkeypatch.setattr(catalog, name, lambda *args, **kwargs: None)
    expected = [row for i, row in enumerate(candidates) if i % 5]
    shown = []
    for start in range(0, len(expected) + 13, 13):
        rows, total, miss = catalog.browse_projects_near_budget(
            dict(bedrooms=1, max_price=950000), limit=13, sort="cheapest", skip_names=shown,
        )
        assert total == len(expected) and miss is None
        assert [p["key"] for p in rows] == [p["key"] for p in expected[start:start + 13]]
        shown.extend(p["name"] for p in rows)
    assert shown == [p["name"] for p in expected]


def test_plain_catalog_window_advances_past_prior_pages(monkeypatch):
    candidates = [dict(key=str(i), name=f"Project {i:03d}") for i in range(244)]

    def fetch(sql, params):
        if "unique_projects" in sql:
            return candidates[:params[-1]] if sql.strip().endswith("limit %s") else candidates
        return [{"n": len(candidates)}]

    monkeypatch.setattr(catalog, "fetch", fetch)
    for name in ("_add_sale_facts", "_attach_photos", "_attach_brochures", "_add_rent_yield"):
        monkeypatch.setattr(catalog, name, lambda *args, **kwargs: None)
    rows, total = catalog.agent_projects({}, limit=7, skip_names=[p["name"] for p in candidates[:218]])
    assert total == 244
    assert [p["key"] for p in rows] == [str(i) for i in range(218, 225)]


def test_catalog_budget_and_cards_share_the_same_project_identity(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "_SALE_FACTS", {})
    monkeypatch.setattr(catalog, "_SALE_FACTS_LOADED_AT", None)
    for name in ("_attach_photos", "_attach_brochures", "_add_rent_yield"):
        monkeypatch.setattr(catalog, name, lambda *args, **kwargs: None)

    def fetch(sql, params):
        calls.append((sql, params))
        if "unique_projects" in sql:
            return [dict(key="catalog-1", name="Twin", location_key="north_twin"),
                    dict(key="catalog-2", name="Other", location_key=None)]
        return [dict(name="NORTH_TWIN", price=920000, last_sale="2026-05-10",
                     bedroom_min=0, bedroom_max=0, sales=5)]

    monkeypatch.setattr(catalog, "fetch", fetch)
    rows, n = catalog.agent_projects(dict(max_price=920000, bedrooms=0))
    assert n == 1 and [r["key"] for r in rows] == ["catalog-1"]
    assert rows[0]["price"] == 920000 and rows[0]["price_kind"] == "recent_sale"
    assert "upper(location_key_project) as band_key" in calls[0][0]
    assert "band.band_key = upper(propai_projects.location_key)" in calls[0][0]
    assert calls[0][1][:2] == (0, 920000)
    assert "upper(location_key_project) = any" in calls[1][0]
    assert calls[1][1] == (["NORTH_TWIN"], 0)
    assert "sale_evidence_scoped" not in rows[0]


def test_catalog_does_not_borrow_cached_sales_from_a_namesake(monkeypatch):
    monkeypatch.setattr(catalog, "_SALE_FACTS", {})
    monkeypatch.setattr(catalog, "_SALE_FACTS_LOADED_AT", None)
    for name in ("_attach_photos", "_attach_brochures", "_add_rent_yield"):
        monkeypatch.setattr(catalog, name, lambda *args, **kwargs: None)
    keys = iter(["east", "west", None])
    seen = []

    def fetch(sql, params):
        if "unique_projects" in sql:
            key = next(keys)
            return [dict(key=key or "agent_project_3", location_key=key, name="Twin",
                         agent_price_from=None if key else 720000)]
        seen.append(params[0])
        return [dict(name="EAST", price=600000, last_sale="2026-05-10")] if params[0] == ["EAST"] else []

    monkeypatch.setattr(catalog, "fetch", fetch)
    east, west, listing = [catalog.agent_projects({})[0][0] for _ in range(3)]
    assert seen == [["EAST"], ["WEST"]]
    assert east["price"] == 600000 and east["price_kind"] == "recent_sale"
    assert west["price"] is None and "last_sale" not in west
    assert listing["price"] == 720000 and listing["price_kind"] == "asking"


def test_agent_projects_union_includes_live_agent_listing_and_omits_private_contact(monkeypatch):
    import app.retrieval.propai_catalog as catalog_module

    monkeypatch.setattr(catalog_module, "_MASTER_SIBLINGS", {})  # no sibling-label lookup in this SQL check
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
