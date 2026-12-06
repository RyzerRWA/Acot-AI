import pytest


@pytest.fixture(autouse=True)
def no_public_web_search(monkeypatch):
    """Tests never search the web; test_public_search covers the fallback's gate."""
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "0")
