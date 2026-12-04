from app.retrieval.propai_catalog import _UNIFIED_CATALOG_FROM


def test_unified_catalog_exposes_is_plot_in_both_branches():
    # agent_projects' verified-scope filter uses "not is_plot"; without it every shortlist recommendation crashed.
    projects, listings = _UNIFIED_CATALOG_FROM.split("union all")
    assert "is_plot" in projects and "false as is_plot" in listings
