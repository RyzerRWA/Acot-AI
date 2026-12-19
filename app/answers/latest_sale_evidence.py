"""Render a specific verified sale record, separately from a freshness date."""
from datetime import date, timedelta


def record_scope(decision, today):
    """Translate only supported typed sale-record constraints; never drop others."""
    scope = {"date_to": (today + timedelta(days=1)).isoformat()}
    filters = {"sales_scope": scope, "include_record_identity": True}
    for slot, param in (("beds", "bedrooms"), ("months", "months"),
                        ("year", "year"), ("month", "month")):
        value = decision.get(slot)
        if value is not None:
            if type(value) is not int or value < (0 if slot == "beds" else 1):
                raise ValueError("Please confirm the requested numeric sale filters.")
            filters[param] = value
    if "month" in filters and ("year" not in filters or filters["month"] > 12):
        raise ValueError("Please confirm the calendar month and year.")
    if decision.get("ready") is True:
        scope["status"] = "Existing"
    kind = decision.get("home_type")
    if kind not in {None, "any", "apartment", "villa", "townhouse"}:
        raise ValueError("I cannot apply that property type to the recorded-sale query.")
    if kind and kind != "any":
        filters["property_type"] = kind
    # This path is for a latest record, not arbitrary multi-constraint searches.
    # Refuse unsupported edits instead of quietly returning a different cohort.
    for c in decision.get("constraints") or []:
        field, op, val = c.get("field"), c.get("operation"), c.get("value")
        if op == "keep":
            # No preceding record cohort is inherited by this helper.
            raise ValueError("Please confirm the filters to carry forward for the latest record.")
        if field == "area" and op == "set":
            continue  # resolved place is checked by the caller
        if field == "sale_segment" and op == "set" and val == "repeat_sales":
            scope["repeat_sales"] = True
        elif field == "sale_segment" and (op == "clear" or (op == "set" and val == "all_sales")):
            scope.pop("repeat_sales", None)
        elif field == "ready" and op == "set" and str(val).lower() in {"true", "yes", "ready", "existing"}:
            scope["status"] = "Existing"
        elif field in {"bedrooms", "month", "year", "months"} and op == "set":
            target = "bedrooms" if field == "bedrooms" else field
            try:
                n = int(val)
            except (TypeError, ValueError):
                raise ValueError("Please confirm the requested numeric sale filters.") from None
            if n < (0 if target == "bedrooms" else 1) or (target in filters and filters[target] != n):
                raise ValueError("Please confirm the conflicting sale filters.")
            filters[target] = n
        elif field == "property_type" and op == "set" and val in {"apartment", "villa", "townhouse"}:
            if filters.get("property_type", val) != val:
                raise ValueError("Please confirm the conflicting property types.")
            filters["property_type"] = val
        elif field == "budget_aed" and op in {"lt", "lte"}:
            try:
                cap = int(val)
            except (ValueError, TypeError):
                raise ValueError("Please confirm the requested purchase cap.") from None
            if cap <= 0:
                raise ValueError("Please confirm the requested purchase cap.")
            filters.update(max_price=cap, exclusive_max_price=op == "lt")
        else:
            raise ValueError("I cannot verify the latest record with that additional filter safely.")
    if decision.get("budget_aed") is not None and filters.get("max_price") != decision["budget_aed"]:
        raise ValueError("Please confirm whether the purchase amount is a maximum price.")
    if "month" in filters and ("year" not in filters or filters["month"] > 12):
        raise ValueError("Please confirm the calendar month and year.")
    if "year" in filters and "months" in filters:
        raise ValueError("Please confirm one calendar or rolling time window.")
    return filters


def render_record(name, row, today, filters):
    """The date, price, bedrooms and area all come from a single SQL row."""
    missing = f"I couldn’t verify a matching recorded sale for **{name}**. No latest sale or data lag can be established from this lookup."
    if not isinstance(row, dict) or not row.get("transaction_id") or row.get("price") is None:
        return missing, None
    try:
        sold = date.fromisoformat(str(row.get("date"))[:10])
        amount = int(row["price"])
    except (ValueError, TypeError, OverflowError):
        return missing, None
    if sold > today or amount <= 0:
        return missing, None
    scope = filters.get("sales_scope") or {}
    if scope.get("status") == "Existing" and row.get("development_status") != "Existing":
        return missing, None
    lag = (today - sold).days
    bedrooms = row.get("bedrooms")
    bedrooms = "Studio" if bedrooms == 0 else bedrooms
    size = row.get("size_sqft")
    if size is not None:
        size = size if isinstance(size, str) else f"{size:,}"
    lines = [f"The latest matching recorded sale for **{name}** was **AED {amount:,}** on **{sold.isoformat()}**.", "",
             f"- **Project:** {row.get('project') or 'Not recorded'}",
             f"- **Bedrooms:** {bedrooms if bedrooms is not None else 'Not recorded'}",
             "- **Size:** " + (f"{size} sq ft" if size is not None else "Not recorded"),
             f"- **Development status:** {row.get('development_status') or 'Not recorded'}",
             f"- **Transaction ID:** {row['transaction_id']}"]
    if (price_per_sqft := row.get("price_per_sqft")) is not None:
        value = price_per_sqft if isinstance(price_per_sqft, str) else f"{price_per_sqft:,}"
        lines.append(f"- **Price per sq ft:** AED {value}")
    details = []
    if scope.get("status") == "Existing":
        details.append("completed-property sales only")
    if scope.get("repeat_sales"):
        details.append("recorded repeat sales only")
    if filters.get("bedrooms") is not None:
        details.append(f"{filters['bedrooms']} bedrooms")
    if filters.get("property_type"):
        details.append(filters["property_type"])
    if filters.get("months"):
        details.append(f"last {filters['months']} months")
    if filters.get("year"):
        details.append(f"{filters['year']}-{filters['month']:02}" if filters.get("month") else str(filters["year"]))
    if filters.get("max_price") is not None:
        details.append(f"price {'below' if filters.get('exclusive_max_price') else 'up to'} AED {filters['max_price']:,}")
    source = "Dubai Land Department sale records"
    lines += ["", "Scope: " + (", ".join(details) if details else "all matching recorded sale types") + ".",
              f"The newest matching record is **{lag} calendar day{'s' if lag != 1 else ''}** before the Dubai date ({today.isoformat()}).",
              f"Source: {source}. The gap is measured from the record date. Ingestion time and current availability are unverified.",
              "This is a historical sale price. Confirm the unit’s current asking price separately."]
    evidence = {"place": name, "latest_sale_date": sold.isoformat(), "record_date_gap_days": lag,
                "source": source, "filters": filters, "sale": dict(row)}
    return "\n".join(lines), evidence


_SEGMENT_STATUS = {"off_plan": "Off-Plan", "offplan": "Off-Plan", "off-plan": "Off-Plan", "first_sales": "Off-Plan",
                   "ready": "Existing", "ready_sales": "Existing", "existing": "Existing"}


_OFF_PLAN_WORDS = __import__("re").compile(r"off[\s-]?plan|under construction|primary|first[\s-]sales?|new launch", 2)


def apply_sale_segment(scope: dict, decision: dict, constraints: dict, text: str = "") -> bool:
    """Off-plan / ready (DLD development_status) and repeat-sale filters on a sales scope.
    A planner "ready=false" that was set means off-plan only; one that was cleared drops the filter.
    Returns False for a segment the sales table cannot filter."""
    ready_op = (constraints.get("ready") or {}).get("operation")
    if decision.get("ready") is False and ready_op == "set" and _OFF_PLAN_WORDS.search(text or ""):
        scope["status"] = "Off-Plan"
    elif decision.get("ready") is False or ready_op == "clear":
        scope.pop("status", None)
    segment = constraints.get("sale_segment") or {}
    op, value = segment.get("operation"), str(segment.get("value") or "").strip().lower()
    if op == "clear" or value == "all_sales":
        scope.pop("repeat_sales", None)
    elif op == "set" and value == "repeat_sales":
        scope["repeat_sales"] = True
    elif op == "set" and value in _SEGMENT_STATUS:
        scope["status"] = _SEGMENT_STATUS[value]
    elif segment and op != "keep":
        return False
    return True
