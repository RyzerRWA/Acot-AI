"""Project status refresh: saves every answer, counts requests, and stops cleanly on the budget or a rate limit."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import propai_sync as ps  # noqa: E402


@pytest.mark.parametrize("budget,limited,done,saved,used", [
    (100, False, True, 25, 7), (6, False, False, 20, 6), (100, True, False, 0, 6)])
def test_run_status(monkeypatch, budget, limited, done, saved, used):
    rows, spent = [], []

    def execute(sql, params=None):
        if sql.startswith("select p.project_number"):
            return [(str(n),) for n in range(25)]
        if sql.startswith("update propai_sync_state"):
            spent.append(params[0])

    conn = SimpleNamespace(execute=execute, cursor=lambda: SimpleNamespace(executemany=lambda _, r: rows.extend(r)))
    monkeypatch.setattr(ps, "_get_pool", lambda: SimpleNamespace(connection=lambda: nullcontext(conn)))
    monkeypatch.setattr(ps, "state", lambda *_: (None, None, None, None, 5))
    monkeypatch.setattr(ps, "BUDGET", budget)
    client = SimpleNamespace(get=lambda _, params: SimpleNamespace(
        status_code=429 if limited else 200, raise_for_status=lambda: None,
        json=lambda: {"data": [{"project_number": n} for n in params["project_number"].split(",")]}))

    assert ps.run_status(client) is done
    assert len(rows) == saved
    assert spent[-1] == used
