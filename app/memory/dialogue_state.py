"""Session dialogue state for ACOT turns.

Stores the active task as slots (place, beds, action…), not sentence patterns.
Phase 1: create / update / read. Follow-up routing builds on this later.
"""
from __future__ import annotations

from typing import Any
from copy import deepcopy


ACTIONS = frozenset({
    "search",
    "project_count",
    "sales_count",
    "sales_stat",
    "sales_list",
    "area_comparison",
    "area_rank",
    "developer_inventory",
    "availability",
    "affordability",
    "rental_evidence",
    "market_cohort",
    "market_evidence",
    "recommend",
    "predict",
    "agents",
    "clarify",
    "general",
})

GOALS = frozenset({
    "family",
    "budget",
    "invest",
    "ready",
    "compare",
    "open_buy",
    "afford",
})


# Recommend subtypes persisted so follow-ups ("studios" after a split) stay on path.
RECOMMEND_KINDS = frozenset({
    "filtered",
    "afford",
    "family_areas",
    "open_best",
    "cheapest",
    "shortlist",
    "split",
    "ready_offplan",
    "yield_areas",
})


def empty_dialogue_state() -> dict[str, Any]:
    return {
        "action": None,
        "pending_action": None,
        "goal": None,
        "kind": None,
        "place": None,
        "catalog_place_level": None,
        "catalog_areas": (),
        "beds": None,
        "preferred_beds": None,
        "search_preferences": {},
        "search_budget_operator": None,
        "search_property_type": None,
        "search_developers": [],
        "sale_order": None,
        "budget_aed": None,
        "strict_budget": False,
        "inventory": None,
        "availability": None,
        "affordability": None,
        "cohort": None,
        "month": None,
        "year": None,
        "ready_only": False,
        # Search handover-year bounds {"min": year, "max": year}, e.g. "remove the ones handing over after 2027".
        "handover_years": None,
        "offplan_only": False,
        "prefer_cheaper": False,
        "exclude_names": [],
        "offset": 0,
        # Last-N for sales_list ("last 5 sales"); None → default page size.
        "limit": None,
        "last_result": None,
        "sales_scope": None,
        "sales_window": None,
        "sale_property_type": None,
        "sale_project_key": None,
        "displayed_sales": None,
        "analysis_context": None,
        "source_question": None,
        # Family-areas ranking flags (kids / avoid_towers / villas).
        "focus": None,
    }


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (OverflowError, TypeError, ValueError):
        return None


def normalize_dialogue_state(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return a full state dict with known keys only."""
    base = empty_dialogue_state()
    if not isinstance(raw, dict):
        return base
    action = _clean_text(raw.get("action"))
    if action in ACTIONS:
        base["action"] = action
    pending = _clean_text(raw.get("pending_action"))
    if action == "clarify" and pending in ACTIONS - {"clarify", "general"}:
        base["pending_action"] = pending
    goal = _clean_text(raw.get("goal"))
    if goal in GOALS:
        base["goal"] = goal
    kind = _clean_text(raw.get("kind"))
    if kind in RECOMMEND_KINDS:
        base["kind"] = kind
    base["place"] = _clean_text(raw.get("place"))
    level = _clean_text(raw.get("catalog_place_level"))
    if base["place"] and level in {"master", "area"}:
        base["catalog_place_level"] = level
    base["beds"] = _clean_int(raw.get("beds"))
    if raw.get("sale_property_type") in {"apartment", "villa", "townhouse"}:
        base["sale_property_type"] = raw["sale_property_type"]
    if base["action"] in {"sales_list", "sales_count", "sales_stat"}:
        base["sale_project_key"] = _clean_text(raw.get("sale_project_key"))
        if raw.get("sale_order") in {"newest", "price_asc", "price_desc"}:
            base["sale_order"] = raw["sale_order"]
    if isinstance(raw.get("displayed_sales"), dict):
        base["displayed_sales"] = dict(raw["displayed_sales"])
    if base["action"] == "area_comparison" and isinstance(raw.get("analysis_context"), dict):
        base["analysis_context"] = deepcopy(raw["analysis_context"])
    preferred_beds = _clean_int(raw.get("preferred_beds"))
    if preferred_beds is not None and 0 <= preferred_beds <= 20:
        base["preferred_beds"] = preferred_beds
    preferences = raw.get("search_preferences")
    if isinstance(preferences, dict):
        base["search_preferences"] = {key: value for key, value in preferences.items()
                                      if key in {"budget_aed", "ready", "property_type", "developer",
                                                 "metro", "waterfront", "near_area"}
                                      and isinstance(value, str) and 0 < len(value) <= 120}
    if base["action"] in {"search", "recommend"}:
        targets = raw.get("catalog_areas")
        if base["action"] == "search" and isinstance(targets, (tuple, list)):
            base["catalog_areas"] = tuple(dict.fromkeys(
                (target[0].strip(), target[1]) for target in targets
                if isinstance(target, (tuple, list)) and len(target) == 2
                and isinstance(target[0], str) and target[0].strip() and target[1] in ("area", "master")
            ))
        if raw.get("search_budget_operator") in ({"lt", "lte", "gt", "gte"} if base["action"] == "recommend" else {"lt", "lte"}):
            base["search_budget_operator"] = raw["search_budget_operator"]
        if raw.get("search_property_type") in {"apartment", "villa", "townhouse"}:
            base["search_property_type"] = raw["search_property_type"]
        years = raw.get("handover_years")
        if isinstance(years, dict):
            base["handover_years"] = {k: _clean_int(years[k]) for k in ("min", "max") if _clean_int(years.get(k))} or None
        developers = raw.get("search_developers")
        if isinstance(developers, list):
            base["search_developers"] = [name for name in developers[:15] if isinstance(name, str) and name.strip()]
    base["budget_aed"] = _clean_int(raw.get("budget_aed"))
    base["strict_budget"] = bool(raw.get("strict_budget"))
    for key in ("inventory", "availability", "affordability", "cohort"):
        if isinstance(raw.get(key), dict):
            base[key] = dict(raw[key])
    base["month"] = _clean_int(raw.get("month"))
    base["year"] = _clean_int(raw.get("year"))
    base["ready_only"] = bool(raw.get("ready_only"))
    base["offplan_only"] = bool(raw.get("offplan_only")) and not base["ready_only"]
    base["prefer_cheaper"] = bool(raw.get("prefer_cheaper"))
    names = raw.get("exclude_names") or []
    if isinstance(names, (list, tuple)):
        base["exclude_names"] = [
            str(name).strip()
            for name in names
            if str(name or "").strip()
        ][:200]
    base["offset"] = max(0, _clean_int(raw.get("offset")) or 0)
    limit = _clean_int(raw.get("limit"))
    if limit is not None:
        base["limit"] = max(1, min(limit, 15))
    last = raw.get("last_result")
    base["last_result"] = dict(last) if isinstance(last, dict) else None
    scope = raw.get("sales_scope")
    window = raw.get("sales_window")
    if isinstance(window, dict):
        base["sales_window"] = {key: _clean_int(window[key]) for key in ("months", "year", "month") if window.get(key) is not None}
    if isinstance(scope, dict):
        base["sales_scope"] = {key: scope[key] for key in (
            "date_from", "date_to", "apartments", "status", "metric", "repeat_sales", "building_name",
        ) if key in scope}
    base["source_question"] = _clean_text(raw.get("source_question"))
    focus = raw.get("focus")
    if isinstance(focus, dict):
        base["focus"] = {
            key: bool(focus.get(key))
            for key in (
                "kids",
                "avoid_towers",
                "want_villas",
                "not_studios",
                "want_3bed",
                "no_yield",
            )
            if key in focus
        } or None
    else:
        base["focus"] = None
    return base


def patch_dialogue_state(
    current: dict[str, Any] | None,
    updates: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge updates into current state. None values in updates leave old fields."""
    state = normalize_dialogue_state(current)
    if not isinstance(updates, dict):
        return state
    if updates.get("place") is not None and _clean_text(updates["place"]) != state["place"]:
        state["catalog_place_level"] = None
        state["catalog_areas"] = ()
    for key, value in updates.items():
        if key not in state:
            continue
        # Optional preferences are independent of mandatory search filters.
        # Handle them before the None guard so explicit clearing works.
        if key in {"search_budget_operator", "search_property_type"}:
            state[key] = value
            continue
        if key == "preferred_beds":
            state[key] = _clean_int(value)
            continue
        if key == "search_preferences":
            state[key] = dict(value) if isinstance(value, dict) else {}
            continue
        if key == "search_developers":
            state[key] = list(value) if isinstance(value, list) else []
            continue
        if key == "catalog_areas":
            state[key] = value
            continue
        if value is None and key not in {
            "ready_only", "offplan_only", "prefer_cheaper", "exclude_names", "offset", "limit",
            "last_result", "focus", "sales_scope", "sales_window", "inventory", "availability", "affordability", "cohort",
            "sale_property_type", "displayed_sales", "analysis_context", "handover_years",
        }:
            # Explicit clear only when caller passes empty string for text slots.
            continue
        if key == "focus":
            if isinstance(value, dict):
                state["focus"] = {
                    k: bool(value.get(k))
                    for k in (
                        "kids",
                        "avoid_towers",
                        "want_villas",
                        "not_studios",
                        "want_3bed",
                        "no_yield",
                    )
                    if k in value
                } or None
            elif value is None:
                state["focus"] = None
            continue
        if key == "exclude_names":
            if isinstance(value, (list, tuple)):
                state["exclude_names"] = [
                    str(name).strip()
                    for name in value
                    if str(name or "").strip()
                ][:200]
            continue
        if key == "analysis_context":
            state[key] = deepcopy(value) if isinstance(value, dict) else None
            continue
        if key == "last_result":
            state["last_result"] = dict(value) if isinstance(value, dict) else None
            continue
        if key in {"sales_scope", "sales_window", "inventory", "availability", "affordability", "cohort", "displayed_sales",
                   "handover_years"}:
            state[key] = dict(value) if isinstance(value, dict) else None
            continue
        if key in {"ready_only", "offplan_only", "prefer_cheaper", "strict_budget"}:
            state[key] = bool(value)
            continue
        if key == "offset":
            state["offset"] = max(0, _clean_int(value) or 0)
            continue
        if key == "limit":
            cleaned = _clean_int(value)
            state["limit"] = max(1, min(cleaned, 15)) if cleaned is not None else None
            continue
        if key in {"beds", "budget_aed", "month", "year"}:
            state[key] = _clean_int(value)
            continue
        if key in {"action", "pending_action"}:
            text = _clean_text(value)
            state[key] = text if text in ACTIONS else state[key]
            continue
        if key == "goal":
            text = _clean_text(value)
            state["goal"] = text if text in GOALS else state["goal"]
            continue
        if key == "kind":
            text = _clean_text(value)
            state["kind"] = text if text in RECOMMEND_KINDS else state["kind"]
            continue
        if key in {"place", "catalog_place_level", "source_question", "sale_property_type"}:
            state[key] = _clean_text(value)
    return normalize_dialogue_state(state)


def state_from_sale_filters(
    *,
    action: str,
    place=None,
    beds=None,
    month=None,
    year=None,
    count=None,
    source_question=None,
    offset: int = 0,
    limit=None,
) -> dict[str, Any]:
    """Build state for sales count / sales list turns."""
    last_result = None
    if count is not None:
        last_result = {"count": _clean_int(count)}
    return normalize_dialogue_state({
        "action": action,
        "place": place,
        "beds": beds,
        "month": month,
        "year": year,
        "offset": offset,
        "limit": limit,
        "last_result": last_result,
        "source_question": source_question,
    })


def sale_filters_from_state(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Legacy-shaped sale_query dict for callers that still read sale_query.

    Only sales_list / sales_count tasks expose sale filters. A recommend/search
    place must not be treated as a prior sales query (that made transaction
    follow-ups jump to area-wide sales after a project shortlist).
    """
    current = normalize_dialogue_state(state)
    if current.get("action") not in {"sales_count", "sales_list"}:
        return None
    out = {
        "place": current.get("place"),
        "bedrooms": current.get("beds"),
        "year": current.get("year"),
        "month": current.get("month"),
        "source_question": current.get("source_question"),
        "action": current.get("action"),
        "limit": current.get("limit"),
        "catalog_place_level": current.get("catalog_place_level"),
        "sales_window": current.get("sales_window"),
        "sales_scope": current.get("sales_scope"),
        "sale_property_type": current.get("sale_property_type"),
        "budget_aed": current.get("budget_aed"),
        "strict_budget": current.get("strict_budget"),
    }
    if isinstance(current.get("last_result"), dict) and current["last_result"].get("count") is not None:
        out["count"] = current["last_result"]["count"]
    return out
