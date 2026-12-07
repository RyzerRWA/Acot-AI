"""Answer conversation questions from the buyer's own messages and saved brief."""
from datetime import date

from app.answers.intent_route import parse_budget_aed
from app.answers.plan_scope import exact_period_note
from app.answers.sales_window import window_note


FIELDS = ("commitments", "budget", "preferences", "requirements", "history", "search_filters")
LABELS = {
    "commitments": "Commitments you stated",
    "budget": "Personal spending limit",
    "preferences": "Preferences you stated",
    "requirements": "Current requirements",
    "history": "Earlier changes",
    "search_filters": "Search filters you used",
}
ABSENT = {
    "commitments": "I found no explicit property commitment in the available messages in this conversation.",
    "budget": "You haven't stated a personal spending limit in the available messages in this conversation.",
    "preferences": "I couldn't verify a preference you stated in the available messages in this conversation.",
    "requirements": "I couldn't verify a current requirement in the available messages in this conversation.",
    "history": "I couldn't verify an earlier change in the available messages in this conversation.",
    "search_filters": "I couldn't verify a search filter you stated in the available messages in this conversation.",
}


def buyer_messages(memory):
    """Expose only user-authored turns, using stable indexes within this bounded view."""
    turns = (getattr(memory, "turns", None) or [])[-8:]
    return {index: value[:650] for index, turn in enumerate(turns, 1)
            if (value := turn.get("user_question"))}


def buyer_statement_fields(memory):
    turns = (getattr(memory, "turns", None) or [])[-8:]
    return {index: tuple(statements) for index, turn in enumerate(turns, 1)
            if (statements := turn.get("buyer_statements"))}


def _quoted_evidence(history, decision):
    evidence = {field: [] for field in FIELDS}
    for item in decision.get("recall_evidence") or []:
        if not isinstance(item, dict):
            continue
        field, turn, quote = item.get("field"), item.get("turn"), item.get("quote")
        if field not in evidence or type(turn) is not int or not isinstance(quote, str) or not 3 <= len(quote) <= 180:
            continue
        original = " ".join(history.get(turn, "").split())
        span = " ".join(quote.split())
        if span not in original or (field == "budget" and parse_budget_aed(span) is None):
            continue
        evidence[field].append((turn, span))
    return evidence


def statement_evidence(question, decision):
    return {field: tuple(quote for _, quote in spans)
            for field, spans in _quoted_evidence({0: question}, decision).items() if spans}


def acknowledge_statement(evidence):
    quotes = list(dict.fromkeys(quote for spans in evidence.values() for quote in spans))
    if not quotes:
        return "I’ll keep what you just shared in mind for this conversation."
    return "I’ll keep these details in mind for this conversation.\n" + "\n".join(f"- You said “{quote}”" for quote in quotes)


def _sales_filter_recall(turns, evidence):
    for index, _ in sorted(evidence, reverse=True):
        scope = turns[index - 1].get("sales_search_scope")
        if not scope:
            continue
        lines = [f"- Area or project: **{scope['place']}**"] if scope.get("place") else []
        if scope.get("beds") is not None:
            beds = scope["beds"]
            lines.append(f"- Bedroom filter: **{'studio' if beds == 0 else beds}**")
        if scope.get("sale_property_type"):
            lines.append(f"- Property type: **{scope['sale_property_type']}**")
        if scope.get("budget_aed") is not None:
            operator = "below" if scope.get("strict_budget") else "at or below"
            lines.append(f"- Price: **{operator} AED {scope['budget_aed']:,}**")
        period = exact_period_note(scope.get("sales_scope")) or window_note(scope.get("sales_window") or {})
        if not period and scope.get("year"):
            year, month = scope["year"], scope.get("month")
            period = f"\n\nPeriod: {date(year, month, 1):%B %Y}." if month else f"\n\nPeriod: {year}."
        return "\n".join(lines) + period if lines else None
    return None


def render_recall(memory, decision):
    requested = tuple(dict.fromkeys(field for field in decision.get("recall_fields") or [] if field in FIELDS))
    if not requested:
        requested = ("requirements",)
    evidence = _quoted_evidence(buyer_messages(memory), decision)
    turns = (getattr(memory, "turns", None) or [])[-8:]
    for field in ("budget", "commitments"):
        proposed = evidence[field]
        evidence[field] = []
        for index, turn in enumerate(turns, 1):
            statements = turn.get("buyer_statements") or {}
            if statements.get(field):
                evidence[field].extend((index, quote) for quote in statements[field])
            elif field == "budget" and turn.get("information_source") == "market":
                evidence["search_filters"].extend((idx, quote) for idx, quote in proposed if idx == index)
        if field == "commitments" and evidence[field]:
            # A later update supersedes an earlier statement such as “no offer yet.”
            latest = max(index for index, _ in evidence[field])
            evidence[field] = [(index, quote) for index, quote in evidence[field] if index == latest]
    saved = getattr(memory, "buyer_brief", None) or {}
    lines = []
    for field in requested:
        if field == "budget" and type(saved.get("budget")) is int:
            lines.append(f"**{LABELS[field]}:** AED {saved['budget']:,}.")
        elif field == "history" and saved.get("history"):
            lines.append(f"**{LABELS[field]}, oldest first**\n" + "\n".join(f"- {value}" for value in saved["history"]))
        elif field == "requirements" and saved:
            from app.answers.buyer_brief import _format_brief
            lines.append(_format_brief(saved))
        elif field == "search_filters" and (filters := _sales_filter_recall(turns, evidence[field])):
            lines.append(f"**{LABELS[field]}**\n{filters}")
        elif evidence[field]:
            verified = sorted(set(evidence[field]))
            if field == "budget":
                verified = verified[-1:]
            lines.append(f"**{LABELS[field]}**\n" + "\n".join(f"- You said “{quote}”" for _, quote in verified))
        else:
            lines.append(ABSENT[field])

    if "budget" in requested and "search_filters" not in requested and not saved.get("budget") and evidence["search_filters"]:
        _, quote = sorted(evidence["search_filters"])[-1]
        lines.append(f"You used “{quote}” as a search filter.")
    return "\n\n".join(lines)
