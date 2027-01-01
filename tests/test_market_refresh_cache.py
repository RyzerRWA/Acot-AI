"""The admin refresh box reuses its row counts instead of recounting full tables on every check."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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


@pytest.mark.parametrize("embedding_fails", [False, True])
def test_refresh_backfills_after_sync_and_preserves_synced_data(monkeypatch, embedding_fails):
    events = []

    def execute(sql, params=None):
        if sql.startswith("select job"):
            return []
        if sql.startswith("set local lock_timeout"):
            events.append(("lock_timeout", sql))
        if sql.startswith("refresh materialized view"):
            events.append(("view", sql))
        if sql.startswith("update public.propai_refresh_runs"):
            events.append(("result", (params[0], params[3])))

    def backfill():
        events.append(("embeddings", None))
        if embedding_fails:
            raise RuntimeError("embedding model unavailable")
        return 4

    sync = SimpleNamespace(
        state=lambda *_: (None, None, None, None, 0),
        run=lambda job, _: events.append(("sync", job)),
        run_status=lambda _: events.append(("status", None)) or True,
        run_communities=lambda _: True,
    )
    conn = SimpleNamespace(execute=execute)
    monkeypatch.setattr(mr, "_sync", lambda: sync)
    monkeypatch.setattr(mr, "_count", lambda _: 10)
    monkeypatch.setattr(mr, "_get_pool", lambda: SimpleNamespace(connection=lambda: nullcontext(conn)))
    monkeypatch.setattr(mr.httpx, "Client", lambda **_: nullcontext(object()))
    monkeypatch.setattr(mr, "_backfill_embeddings", backfill)
    monkeypatch.setattr(mr, "_copy_photos", lambda: events.append(("photos", None)) or 2)
    monkeypatch.setattr(mr, "_data_cache", None)
    monkeypatch.setenv("PROPAI_API_KEY", "test")
    lock = Mock()

    mr._run("schedule", 1, lock)

    assert events[:-1] == [
        *(("sync", job) for job in mr.JOBS),
        ("status", None),
        ("photos", None),
        *(event for view in mr.VIEWS for event in (
            ("lock_timeout", "set local lock_timeout = '10s'"),
            ("view", f"refresh materialized view concurrently public.{view}"),
        )),
        ("embeddings", None),
    ]
    assert events[-1] == (
        "result",
        ("partial", "Market data refreshed, but some embeddings could not be generated.")
        if embedding_fails else ("ok", None),
    )
    lock.close.assert_called_once()
