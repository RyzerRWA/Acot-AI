"""The admin refresh box reuses its row counts instead of recounting full tables on every check."""
import app.market_refresh as mr


def test_counts_are_reused_until_a_run_finishes(monkeypatch):
    calls = []
    monkeypatch.setattr(mr, "fetch", lambda sql: calls.append(sql) or [{"sales": len(calls)}])
    monkeypatch.setattr(mr, "_data_cache", None)
    assert mr._data() == {"sales": 1}
    assert mr._data() == {"sales": 1}
    assert len(calls) == 1
    mr._data_cache = None  # what _run does when it finishes
    assert mr._data() == {"sales": 2}


def test_counts_expire_after_ttl(monkeypatch):
    calls = []
    monkeypatch.setattr(mr, "fetch", lambda sql: calls.append(sql) or [{}])
    monkeypatch.setattr(mr, "_data_cache", (mr.time.monotonic() - mr.DATA_TTL - 1, {"old": True}))
    assert mr._data() == {}
    assert len(calls) == 1
