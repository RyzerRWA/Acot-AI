"""Which database a query runs on, once user data and market data are in separate ones.

DATABASE_URL holds the market data (projects, sales, rents, communities, search chunks). CORE_DATABASE_URL holds
users, chats and agents: the `acot` schema plus the few user functions and tables named below. Without
CORE_DATABASE_URL both are in one database and every query runs where it always did.
"""
import os
import re

_CORE = re.compile(
    r"\bacot\.\w|\bacot_agent_sessions\b|\b(?:get_user_questions|get_account_intelligence|save_account_intelligence)\s*\(", re.I)
_MARKET = re.compile(r"\bpropai_\w|\brag\.\w", re.I)
_LISTINGS = re.compile(r"\b(from|join)\s+acot\.agent_listings\b", re.I)
# ponytail: every live agent listing travels with the query (about 150 in Dec 2026). Past a few thousand, copy the
# table to the market database with logical replication instead.
_LISTINGS_SQL = ("select coalesce(jsonb_agg(jsonb_build_object('id', id, 'status', status, 'details', "
                 "details - 'developerPhone' - 'developerEmail')), '[]')::text from acot.agent_listings where status = 'live'")
_LISTINGS_ROWS = r"\1 (select * from jsonb_to_recordset(%s::text::jsonb) as r(id uuid, status text, details jsonb))"


def core_url() -> str | None:
    return (os.getenv("CORE_DATABASE_URL") or "").strip() or None


def is_core(sql: str) -> bool:
    """True for a query about users, chats or agents that touches no market table."""
    return bool(core_url() and _CORE.search(sql) and not _MARKET.search(sql))


def with_agent_listings(sql: str, params, read_core) -> tuple[str, tuple]:
    """A market query that also lists agents' projects: those rows go with it as a parameter."""
    params = tuple(params or ())
    if not core_url() or not _CORE.search(sql):
        return sql, params
    if not params:
        sql = sql.replace("%", "%%")  # it had no parameters, so a % in it was plain text until now
    rows, out, used, last = read_core(_LISTINGS_SQL), [], 0, 0
    for found in _LISTINGS.finditer(sql):
        before = re.findall(r"%%|%s", sql[last:found.start()]).count("%s")
        out += [*params[used:used + before], rows]
        used, last = used + before, found.end()
    sql = _LISTINGS.sub(_LISTINGS_ROWS, sql)
    if _CORE.search(sql):
        raise RuntimeError("This query joins user data to market data. Read them separately.")
    return sql, (*out, *params[used:])
