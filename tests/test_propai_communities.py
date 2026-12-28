"""Community figures: every page of every home size is saved, at most weekly, and it stops cleanly on the budget or a rate limit."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import propai_sync as ps  # noqa: E402

FULL = len(ps.COMMUNITY_HOMES) + 1  # the first home size has two pages


@pytest.mark.parametrize("fresh,budget,limited,done,saved,calls", [
    (False, 100, False, True, FULL, FULL), (True, 100, False, True, 0, 0),
    (False, 7, False, False, 2, 2), (False, 100, True, False, 0, 1)])
def test_run_communities(monkeypatch, fresh, budget, limited, done, saved, calls):
    rows, sql_run, asked = [], [], []

    def execute(sql, params=None):
        sql_run.append(sql)
        return SimpleNamespace(fetchone=lambda: (1,) if fresh else None)

    def get(_, params):
        asked.append(params)
        body = {"data": [{"area_name_prop_ai": "A", "master_project_prop_ai": f"M{params['page']}", "number_of_bedrooms": 1}],
                "pagination": {"has_next": params["property_type"] == "All" and params["page"] == 1}}
        return SimpleNamespace(status_code=429 if limited else 200, raise_for_status=lambda: None, json=lambda: body)

    conn = SimpleNamespace(execute=execute, cursor=lambda: SimpleNamespace(executemany=lambda _, r: rows.extend(r)))
    monkeypatch.setattr(ps, "_get_pool", lambda: SimpleNamespace(connection=lambda: nullcontext(conn)))
    monkeypatch.setattr(ps, "state", lambda *_: (None, None, None, None, 5))
    monkeypatch.setattr(ps, "BUDGET", budget)

    assert ps.run_communities(SimpleNamespace(get=get)) is done
    assert (len(rows), len(asked)) == (saved, calls)
    assert len({key for key, _ in rows}) == saved
    assert any("done=true" in sql for sql in sql_run) is (done and not fresh)
    if saved == FULL:
        assert json.loads(rows[-1][1])["number_of_bedrooms"] == "4"  # always text, as asked for
