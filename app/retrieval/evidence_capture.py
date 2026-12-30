"""Request-scoped evidence for local answer review, independent of subscription usage."""
from contextlib import contextmanager
from contextvars import ContextVar
import re

_capture = ContextVar("acot_answer_evidence", default=None)
_TABLE = re.compile(r"\b(?:from|join)\s+(?:public\.)?(propai_[a-z_]+)\b", re.I)
_ORDER = re.compile(r"\border by (.+?)(?=\s+(?:limit|offset)\b|\)|$)", re.I)
_WINDOW = re.compile(r"\b(?:current_date|now\(\))\s*-\s*interval\s*'[^']+'", re.I)
_WHERE = re.compile(r"\bwhere\s+(.+?)(?=\s+(?:group by|order by|limit|having|union|window)\b|\)\s*(?:select|,|$)|$)", re.I)
_PRIVATE = ("email", "phone", "mobile", "contact", "address", "token", "secret", "password", "broker")


@contextmanager
def capture_evidence():
    receipts = []
    token = _capture.set(receipts)
    try:
        yield receipts
    finally:
        _capture.reset(token)


def _json_text(value):
    """A JSON column (payment plans, unit types) as bounded text, so the check sees the values the answer used."""
    import json

    try:
        return json.dumps(value, ensure_ascii=False, default=str)[:1200]
    except (TypeError, ValueError):
        return None


def record_evidence(source, data):
    receipts = _capture.get()
    if receipts is not None:
        receipts.append({"source": source, "data": data})
        del receipts[:-16]


def record_property_rows(sql, rows=None, params=None):
    if _capture.get() is None:
        return
    tables = sorted({table for table in _TABLE.findall(sql.lower()) if "broker" not in table and table != "propai_raw"})
    if not tables or "propai_raw" in sql.lower() or "propai_brokers" in sql.lower():
        return
    if rows is None:
        record_evidence("property_lookup_error", {"tables": tables})
        return
    sample = [
        {key: (value[:1200] if isinstance(value, str) else _json_text(value) if isinstance(value, (list, dict)) else value)
         for key, value in row.items()
         if not any(private in key.lower() for private in _PRIVATE)
         and isinstance(value, (str, int, float, bool, type(None), list, dict))}
        # The answer check compares every displayed row with this receipt: keep at least as many rows as an
        # answer shows (lists go to 10-15), and the query's filter values, so a correct answer is not
        # rejected as "rows not in evidence" or "not identified as this area".
        for row in rows[:25] if isinstance(row, dict)
    ]
    receipt = {"rows_returned": len(rows), "sample": sample}
    from app.core.progress import report

    names = {"propai_sales": "DLD sales", "propai_rents": "Ejari rent contracts", "propai_projects": "project catalog",
             "propai_project_details": "project details"}
    lookup = " ".join(sql.split()).lower().startswith("select distinct")  # name lookups, not the user's records
    if not lookup and (shown := [names[t] for t in tables if t in names]):  # internal lookups stay quiet
        report("fetching", f"Fetched {len(rows):,} records from " + ", ".join(shown))
    filters = [value for value in (params.values() if isinstance(params, dict) else params or ())
               if isinstance(value, (str, int, float)) and not (isinstance(value, str) and len(value) > 200)]
    if filters:
        receipt["query_filters"] = filters[:12]
    # How rows were picked, so "latest 8" or "cheapest" in an answer can be checked against the query itself.
    flat = " ".join(sql.split())
    if (order := _ORDER.findall(flat)):
        receipt["sorted_by"] = order[-1][:200]
    if (window := _WINDOW.findall(flat)):
        receipt["date_window"] = sorted(set(window))[:4]
    # The filters as written in the query (values are the %s placeholders, in query_filters order), so
    # "2025 only", "12-month leases" or "Existing status" in an answer can be checked against what actually ran.
    if (where := _WHERE.findall(flat)):
        receipt["where"] = " | ".join(dict.fromkeys(clause.strip() for clause in where))[:900]
    record_evidence(", ".join(tables), receipt)
