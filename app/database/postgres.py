"""Single PostgreSQL access point for the ACOT AI service (PostgreSQL access layer)."""
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg
import psycopg_pool
from psycopg_pool import ConnectionPool
from app.retrieval.evidence_capture import record_property_rows

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

_pool: ConnectionPool | None = None
_READ_POOL_TIMEOUT_SECONDS = 5


def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        url = os.getenv("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL is missing")
        _pool = ConnectionPool(
            url,
            min_size=1,
            max_size=int(os.getenv("DB_POOL_MAX", "10")),
            kwargs={
                "prepare_threshold": None,
                # keep idle connections alive: the hosted database closes quiet ones, and the next
                # question then failed with "server closed the connection unexpectedly"
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
            check=ConnectionPool.check_connection,  # test a connection before handing it out; replace it if dead
            max_idle=int(os.getenv("DB_POOL_MAX_IDLE", "120")),
            max_lifetime=int(os.getenv("DB_POOL_MAX_LIFETIME", "1800")),
            open=True,
        )
    return _pool


def _retry(work):
    """Run work(); if the connection died (server restart, idle timeout), try once more on a fresh one."""
    try:
        return work()
    except (psycopg.errors.LockNotAvailable, psycopg_pool.PoolTimeout):
        raise
    except psycopg.OperationalError:
        return work()


def fetch(sql: str, params: tuple = ()) -> list[dict]:
    """Run a SELECT; each row comes back as a plain JSON-style dict (numbers, ISO-string
    timestamps), the same shapes the previous REST client returned. Embeddings are dropped."""
    def work():
        with _get_pool().connection(timeout=_READ_POOL_TIMEOUT_SECONDS) as conn, conn.pipeline():
            # Apply both limits only to this read transaction. An abandoned
            # client must not retain its read locks and stall a market refresh.
            conn.execute(
                "select set_config('lock_timeout', '4s', true), "
                "set_config('idle_in_transaction_session_timeout', '30s', true)"
            )
            rows = conn.execute(f"select to_jsonb(r) - 'embedding' from ({sql}) r", params or None)
            return [row[0] for row in rows]
    try:
        rows = _retry(work)
    except Exception:
        record_property_rows(sql)
        raise
    record_property_rows(sql, rows, params)
    return rows


def execute(sql: str, params: tuple = ()) -> None:
    def work():
        with _get_pool().connection() as conn:
            conn.execute(sql, params or None)
    _retry(work)


def match(function: str, embedding, threshold: float, count: int) -> list[dict]:
    """Vector search via match_communities / match_projects / match_document_chunks."""
    if function not in {"match_communities", "match_projects", "match_document_chunks"}:
        raise ValueError(f"Unknown match function: {function}")

    def work():
        with _get_pool().connection() as conn:
            rows = conn.execute(
                f"select * from public.{function}(%s::real[], %s::float8, %s::int)",
                (list(embedding), threshold, count),
            )
            return [row[0] for row in rows]
    return _retry(work)


def scalar(sql: str, params: tuple = ()):
    """First column of the first row (jsonb comes back as a dict), or None."""
    def work():
        with _get_pool().connection() as conn:
            row = conn.execute(sql, params).fetchone()
            return row[0] if row else None
    return _retry(work)

# The one definition of a usable recorded sale. Every sales statistic filters with this,
# so the same question gets the same number whichever answer path handles it.
# Under AED 100k, or AED 150/sq ft (non-land), is a partial transfer or a typo, not a market sale.
DUBAI_TODAY_SQL = "(now() at time zone 'Asia/Dubai')::date"

# DLD registers most detached villas as Land (the plot with the home on it). Recorded bedrooms tell the home from a bare plot.
LAND_VILLA = "(property_type = 'Villa' and property_type_en = 'Land' and bedrooms is not null)"
# The one definition of a villa sale, for prices, searches and recommendations alike. Many are registered as Building.
VILLA_SALE = ("(property_sub_type_en = 'Villa' or "
              "(property_type_en = 'Villa' and nullif(btrim(property_sub_type_en), '') is null)"
              f" or {LAND_VILLA})")
# Registration type to show a buyer: "Villa", not "Land", for those homes.
SALE_TYPE_LABEL = f"(case when {LAND_VILLA} then 'Villa' else property_type_en end)"

CLEAN_SALE = (
    "deleted_at is null and coalesce(outlier_flag, '') <> 'True' and sale_price >= 100000 "
    f"and instance_date <= {DUBAI_TODAY_SQL} "
    "and (property_type = 'Land' or price_per_sqft is null or price_per_sqft >= 150) "
    # A 1+ bedroom home under 250 sq ft is a mislabelled parking bay or storage unit (e.g. "2-bed, 74 sq ft, AED 100k").
    "and not (coalesce(bedrooms, 0) >= 1 and coalesce(procedure_area_sqft, 9999) < 250)"
)
