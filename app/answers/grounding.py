"""Keep project sale facts honest across cards and answer text.

Rules:
- Never claim recent_sale without a positive price (or clear sale date + kind).
- last_sold_on and last_sale stay in sync when either is present.
- Do not invent prices, dates, or bedroom counts.
"""

from __future__ import annotations


def _positive_price(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _sale_date_iso(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        text = value.isoformat()
        return text[:10]
    text = str(value).strip()
    if not text:
        return None
    return text[:10]


def ground_project_row(record: dict | None) -> dict:
    """Normalize one project row so cards and chat cite the same grounded facts."""
    if not isinstance(record, dict):
        return {}

    row = dict(record)

    price = _positive_price(row.get("price"))
    row["price"] = int(round(price)) if price is not None else None

    sold_raw = row.get("last_sold_on") or row.get("last_sale")
    sold_iso = _sale_date_iso(sold_raw)
    if sold_iso:
        row["last_sold_on"] = sold_iso
        if row.get("last_sale") is None:
            row["last_sale"] = sold_raw
    else:
        row["last_sold_on"] = None
        row["last_sale"] = None

    kind = str(row.get("price_kind") or "").strip().lower()
    if row["price"] is None:
        if kind in {"recent_sale", "latest_sale"}:
            row["price_kind"] = None
    elif kind in {"", "none", "null"}:
        # Sale-backed Prop-AI rows with a price are recent sales, not list prices.
        if sold_iso or str(row.get("source") or "").lower() == "propai":
            row["price_kind"] = "recent_sale"
        else:
            row["price_kind"] = None
    elif kind in {"recent_sale", "latest_sale", "starting_price", "list_price", "asking"}:
        row["price_kind"] = kind
    else:
        row["price_kind"] = kind or None

    return row


def align_registered_rents(prepared):
    """Bind card fields to the dated cohort. Never rescore the catalog rows."""
    summary = prepared.get("structured_summary") or {}
    projects = summary.get("projects") or []
    receipt = prepared.get("project_search_leases") or {}
    comparison = prepared.get("project_market_comparison") or {}
    if receipt:
        rows = receipt.get("rows") or []
        if not projects or [p.get("key") for p in projects] != [r.get("key") for r in rows]:
            return
        values = [(r.get("median_annual_rent"), r.get("contracts")) for r in rows]
    elif (comparison.get("leases") and not comparison.get("bedroom_groups")
          and not comparison.get("addresses_income") and comparison.get("figures")
          and not set(comparison.get("metrics") or ()) & {"gross_yield", "gross_rental_yield"}):
        rows = comparison.get("projects") or []
        if (len(projects) != len(comparison["figures"]) or len(rows) != len(projects)
                or not all(r.get("verified_sale_key") and r.get("name") == p.get("name")
                           and r.get("key") == p.get("key") for r, p in zip(rows, projects))):
            return
        values = [(r.get("median"), r.get("count")) for r in comparison["figures"]]
    else:
        return
    cards = [{**p, "median_rent_aed": rent, "rent_contracts": count,
              # The default yield was computed with a different rent window.
              "gross_yield_pct": None} for p, (rent, count) in zip(projects, values)]
    summary["projects"] = cards
    data = (prepared.get("retrieval_result") or {}).get("structured_data") or {}
    if data.get("projects") == projects:
        data["projects"] = cards


def ground_project_rows(records) -> list[dict]:
    return [
        ground_project_row(record)
        for record in (records or [])
        if isinstance(record, dict)
    ]
