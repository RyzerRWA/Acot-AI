"""One view of what the user is searching for right now, shared by every answer path.

The search filters (place, property type, bedrooms, budget, ready / off-plan) and the projects on screen live in
several places of the session memory. `current()` reads them into one object, the planner sees it, and a
follow-up about one of the shown projects ("tell me more about the second one") keeps those filters: the
project's figures for the search the user made are shown next to its project-wide figures, never replaced by
them. Values come from memory only; the question text is never parsed here.
"""

from __future__ import annotations

_FILTERS = (
    ("place", "place"), ("search_property_type", "property_type"), ("beds", "bedrooms"),
    ("budget_aed", "budget_aed"), ("search_budget_operator", "budget_operator"), ("ready_only", "ready_only"),
)


def remember_engine_search(memory, spec: dict) -> None:
    """Save the filters a query-engine answer used (place, type, bedrooms, status, period, table) on the memory.

    Stamped with the turn it belongs to: `current()` uses it only while that answer is the latest turn, so a
    later search by another path is never overridden by an older engine query."""
    if memory is None or not isinstance(spec, dict):
        return
    found = {"records": spec.get("table")}
    places = [p for p in spec.get("places") or () if isinstance(p, str) and p.strip()]
    if len(places) == 1:
        found["place"] = places[0]
    elif places:
        found["places"] = places
    for item in spec.get("filters") or ():
        field, op, value = item.get("field"), item.get("op"), item.get("value")
        if field == "bedrooms" and op == "eq" and str(value).strip().isdigit():
            found["bedrooms"] = int(str(value).strip())
        elif field == "property_type" and op == "eq" and value:
            found["property_type"] = str(value).lower()
        elif field == "status" and op == "eq" and value:
            found["status"] = "off-plan" if "off" in str(value).lower() else "ready"
        elif field in {"price", "annual_rent"} and op in {"lt", "lte", "gt", "gte"} and str(value).replace(".", "", 1).isdigit():
            found["budget_aed"] = float(value)
            found["budget_operator"] = op
    if spec.get("date_from") or spec.get("date_to"):
        found["period"] = {"from": spec.get("date_from"), "to_exclusive": spec.get("date_to")}
    found = {k: v for k, v in found.items() if v not in (None, "", [])}
    memory.engine_search = {"turn": len(getattr(memory, "turns", None) or []), "state": found}


def current(memory) -> dict:
    """{"place", "property_type", "bedrooms", "budget_aed", "budget_operator", "ready_only", "shown_projects", ...}."""
    try:
        state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    except Exception:
        state = {}
    found = {name: state.get(key) for key, name in _FILTERS if state.get(key) not in (None, "", "any", False)}
    engine = getattr(memory, "engine_search", None) or {}
    turns = getattr(memory, "turns", None) or []
    if engine.get("state") and engine.get("turn") == len(turns) - 1:
        # The latest answer came from the query engine: its filters are the current search.
        found = {k: v for k, v in found.items() if k in {"shown_projects"}} | dict(engine["state"])
    shown = [row for row in getattr(memory, "active_candidates", None) or ()
             if isinstance(row, dict) and row.get("name") and str(row.get("entity_type") or "project").lower() == "project"]
    if shown:
        found["shown_projects"] = [row["name"] for row in shown[:20]]
    return found


def describe(state: dict) -> str:
    """'2-bedroom apartment in Jumeirah Village Circle under AED 1,500,000', or ''."""
    bits = []
    if (beds := state.get("bedrooms")) is not None:
        bits.append("studio" if beds == 0 else f"{beds}-bedroom")
    if (kind := state.get("property_type")):
        bits.append(str(kind))
    if (place := state.get("place")):
        bits.append(f"in {place}")
    if isinstance(state.get("budget_aed"), (int, float)):
        word = "over" if state.get("budget_operator") in {"gte", "gt", "over", "min"} else "under"
        bits.append(f"{word} AED {state['budget_aed']:,.0f}")
    if state.get("ready_only"):
        bits.append("ready only")
    return " ".join(bits)


def shown_card(memory, name: str) -> dict | None:
    """The card of a shown project, matched by exact name."""
    wanted = str(name or "").strip().casefold()
    for row in getattr(memory, "active_candidates", None) or ():
        if isinstance(row, dict) and str(row.get("name") or "").strip().casefold() == wanted:
            return row
    return None


def scoped_figures(memory, name: str) -> dict | None:
    """The shown card's figures for the active search filters, when the search was narrowed (bedrooms, type, budget)."""
    state = current(memory)
    card = shown_card(memory, name)
    narrowed = any(state.get(key) is not None for key in ("bedrooms", "property_type", "budget_aed"))
    if not card or not narrowed:
        return None
    price = card.get("price")
    if not isinstance(price, (int, float)) or isinstance(price, bool) or price <= 0:
        return None
    figures = {"project": card["name"], "search": describe(state), "median_recorded_sale_aed": price,
               "period": "last 12 months"}
    if isinstance(card.get("sales_count"), int):
        figures["recorded_sales"] = card["sales_count"]
    return figures


def scoped_lead(figures: dict) -> str:
    """The line that keeps the user's search in a project-detail answer."""
    sales = f" across **{figures['recorded_sales']}** recorded sales" if figures.get("recorded_sales") else ""
    return (f"For your search ({figures['search']}), **{figures['project']}** has a median recorded sale of "
            f"**AED {figures['median_recorded_sale_aed']:,.0f}**{sales} in the {figures['period']}. "
            "Project-wide figures below cover all unit sizes.\n\n")
