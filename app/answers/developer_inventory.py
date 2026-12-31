"""Answer an explicit developer and resale search using dated evidence."""

from datetime import date
import logging
import re

from app.answers.intent_route import parse_bedrooms, parse_budget_aed
from app.answers.query_rewrite import is_absolute_budget_edit
from app.retrieval.evidence_capture import record_evidence
from app.retrieval import propai_catalog


_LOG = logging.getLogger(__name__)
_PRIMARY = re.compile(r"\b(?:developer\s+(?:projects?|inventory|sales?|units?|stock|offers?|launches?)|primary(?:[- ]market)?|off[- ]plan)\b", re.I)
_RESALE = re.compile(r"\b(?:re[- ]?sales?|secondary[- ]market|secondary\s+(?:inventory|listings?|stock|sales?))\b", re.I)
_PRICE_CAP = re.compile(
    r"\b(under|below|less than|up to|at most|max(?:imum)?|budget(?: of| is)?)\s+(?:AED\s*)?"
    r"(\d+(?:,\d{3})*(?:\.\d+)?\s*(?:million|thousand|[mk]\b)?)", re.I,
)
_PLACE = re.compile(
    r"\b(?:in|within)\s+(?!separate\s+(?:groups?|lists?|sections?|tables?)\b)"
    r"([A-Za-z][\w .&'()\u2019-]*?)(?=\s+(?:under|below|up to|at most|"
    r"separat\w*|split|and\s+date)\b|[;,?!]|$)", re.I,
)
_HOME_TYPES = {"apartment": r"(?:apartments?|flats?)", "villa": r"villas?", "townhouse": r"townhouses?"}


def _amount(value) -> str:
    return f"AED {value:,.2f}".removesuffix(".00")


def _result_line(row, *, developer_price):
    price = ("from " if developer_price else "") + _amount(row["price"])
    place = f" · {row['community']}" if row.get("community") else ""
    label = "layout price captured" if developer_price else "sale recorded"
    return f"- **{row['name']}**{place} · {price} · {label} {row['date']}"


def _inventory_filters(question: str) -> dict | str | None:
    cap = _PRICE_CAP.search(question)
    bedrooms = parse_bedrooms(question)
    if not cap or not bedrooms:
        return None
    budget = parse_budget_aed(f"AED {cap[2]}")
    if budget is None:
        return None
    if len(bedrooms) != 1:
        return "Which bedroom count should I use for the developer and resale search?"

    developers = propai_catalog.developers_in_question(question)
    if not developers:
        return "Which developer should I use for the project and resale search?"

    place = None
    if match := _PLACE.search(question):
        area = match[1].strip(" .")
        if area.casefold() not in {"dubai", "all of dubai"}:
            place = propai_catalog.exact_catalog_area(area)
            if not place:
                return f"Can you confirm the Dubai community you mean by **{area}**?"

    home_types = [name for name, pattern in _HOME_TYPES.items() if re.search(rf"\b{pattern}\b", question, re.I)]
    if len(home_types) > 1:
        return "Which property type should I use for the developer and resale search?"
    return {
        "developers": developers, "bedrooms": bedrooms[0], "budget": budget, "place": place,
        "home_type": home_types[0] if home_types else None,
        "inclusive": cap[1].lower() not in {"under", "below", "less than"},
    }


def answer_developer_inventory(question: str, memory=None) -> str | None:
    state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    prior = state.get("inventory") if state.get("action") == "developer_inventory" else None
    new_search = bool(_PRIMARY.search(question) and _RESALE.search(question))
    budget_edit = prior and is_absolute_budget_edit(question)
    if not (new_search or budget_edit):
        return None
    try:
        filters = _inventory_filters(question) if new_search else None
        if filters is None and budget_edit:
            budget = parse_budget_aed(question)
            if budget is not None:
                filters = {**prior, "budget": budget}
                # If another filter is supplied explicitly, apply it with the price edit.
                if developers := propai_catalog.developers_in_question(question):
                    filters["developers"] = developers
                if bedrooms := parse_bedrooms(question):
                    if len(bedrooms) != 1:
                        return "Which bedroom count should I use for the developer and resale search?"
                    filters["bedrooms"] = bedrooms[0]
                if cap := _PRICE_CAP.search(question):
                    filters["inclusive"] = cap[1].lower() not in {"under", "below", "less than"}
        if not isinstance(filters, dict):
            return filters
        developers, bedrooms, budget = (filters[key] for key in ("developers", "bedrooms", "budget"))
        inclusive, place, home_type = (filters[key] for key in ("inclusive", "place", "home_type"))
        if hasattr(memory, "set_dialogue_state"):
            memory.set_dialogue_state({
                "action": "developer_inventory", "inventory": filters, "beds": bedrooms,
                "budget_aed": budget, "place": place[0] if place else None,
                "catalog_place_level": place[1] if place else None, "source_question": question,
            })
        rows = propai_catalog.developer_inventory_evidence(
            developers, bedrooms, budget, inclusive=inclusive, place=place, home_type=home_type,
        )
    except Exception:
        _LOG.warning("Developer and resale evidence lookup failed", exc_info=True)
        return "I couldn’t check the developer prices and resale records right now. Please try again."

    rows = [row for row in rows if row["price"] < budget or (inclusive and row["price"] == budget)]
    project_rows = [row for row in rows if row["kind"] == "developer"]
    sale_rows = [row for row in rows if row["kind"] == "recorded"]
    checked = date.today().isoformat()
    record_evidence("developer_inventory", {
        "developers": developers, "bedrooms": bedrooms, "budget_aed": budget,
        "inclusive": inclusive, "place": place, "home_type": home_type,
        "checked_on": checked, "active_listings_checked": False, "resale_window_months": 12, "rows": rows,
    })
    scope = f"in {place[0] if place else 'Dubai'}"
    developer_label = " and ".join(name.title() if name.isupper() else name for name in developers)
    unit = ("Studio" if bedrooms == 0 else f"{bedrooms}-bedroom") + f" {home_type or 'home'}s"
    ceiling = "up to" if inclusive else "under"
    lines = [f"**{developer_label} · {unit} {scope} {ceiling} {_amount(budget)}**", "", "### Developer projects"]
    if project_rows:
        lines += ["These are recorded starting prices for matching layouts. Confirm today’s unit availability and price with the developer."]
        lines += [_result_line(row, developer_price=True) for row in project_rows]
    else:
        lines += [f"Matching layout prices still need a dated price sheet for projects marked on sale as of {checked}."]

    lines += ["", "### Active resale inventory",
              "Active listings matching these filters still need confirmation. Completed sales provide a price reference."]
    if sale_rows:
        lines += ["", "**Recent completed resales for price context** (last 12 months)"]
        lines += [_result_line(row, developer_price=False) for row in sale_rows]
    return "\n".join(lines)
