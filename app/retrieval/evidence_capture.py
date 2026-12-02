"""Request-scoped evidence for local answer review, independent of subscription usage."""
from contextlib import contextmanager
from contextvars import ContextVar
import re

_capture = ContextVar("acot_answer_evidence", default=None)
_TABLE = re.compile(r"\b(?:from|join)\s+(?:public\.)?(propai_[a-z_]+)\b", re.I)
_PRIVATE = ("email", "phone", "mobile", "contact", "address", "token", "secret", "password", "broker")


@contextmanager
def capture_evidence():
    receipts = []
    token = _capture.set(receipts)
    try:
        yield receipts
    finally:
        _capture.reset(token)


def record_evidence(source, data):
    receipts = _capture.get()
    if receipts is not None:
        receipts.append({"source": source, "data": data})
        del receipts[:-16]


def record_property_rows(sql, rows=None):
    if _capture.get() is None:
        return
    tables = sorted({table for table in _TABLE.findall(sql.lower()) if "broker" not in table and table != "propai_raw"})
    if not tables or "propai_raw" in sql.lower() or "propai_brokers" in sql.lower():
        return
    if rows is None:
        record_evidence("property_lookup_error", {"tables": tables})
        return
    sample = [
        {key: (value[:1200] if isinstance(value, str) else value) for key, value in row.items()
         if not any(private in key.lower() for private in _PRIVATE)
         and isinstance(value, (str, int, float, bool, type(None)))}
        for row in rows[:8] if isinstance(row, dict)
    ]
    record_evidence(", ".join(tables), {"rows_returned": len(rows), "sample": sample})
