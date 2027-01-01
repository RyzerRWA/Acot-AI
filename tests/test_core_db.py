import pytest

from app.database.core_db import is_core, with_agent_listings
from app.retrieval.propai_catalog import _UNIFIED_CATALOG_FROM


def test_one_database_changes_nothing(monkeypatch):
    monkeypatch.delenv("CORE_DATABASE_URL", raising=False)
    sql = "select 1 from propai_projects join acot.agent_listings l on true"
    assert not is_core("select 1 from acot.messages")
    assert with_agent_listings(sql, (1,), None) == (sql, (1,))


def test_each_query_goes_to_the_database_with_its_tables(monkeypatch):
    monkeypatch.setenv("CORE_DATABASE_URL", "postgres://core")
    for sql in ("select 1 from acot.messages", "select * from public.get_user_questions(%s)", "delete from acot_agent_sessions"):
        assert is_core(sql)
    for sql in ("select 1 from propai_sales", "select 1 from rag.chunks", f"select 1 from {_UNIFIED_CATALOG_FROM}"):
        assert not is_core(sql)


def test_agent_listings_keep_the_order_of_parameters(monkeypatch):
    monkeypatch.setenv("CORE_DATABASE_URL", "postgres://core")
    sql, params = with_agent_listings(
        f"select %s, '50%%' from {_UNIFIED_CATALOG_FROM} where area = %s", ("first", "last"), lambda _: "[]")
    assert params == ("first", "[]", "last")
    assert "acot." not in sql
    sql, params = with_agent_listings("select '5%' from propai_projects, (select 1 from acot.agent_listings) x", (), lambda _: "[]")
    assert "'5%%'" in sql and params == ("[]",)
    with pytest.raises(RuntimeError):
        with_agent_listings("select 1 from propai_projects join acot.users u on true", (), lambda _: "[]")
