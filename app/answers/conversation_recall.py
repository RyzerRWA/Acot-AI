"""Answer conversation questions from the buyer's own messages and saved brief."""
import re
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


def conversation_turns(memory):
    """Every remembered turn, oldest first: the buyer's words from earlier turns, then the full recent ones."""
    return [*(getattr(memory, "earlier_turns", None) or []), *(getattr(memory, "turns", None) or [])[-8:]]


def buyer_messages(memory):
    """Expose only user-authored turns, using stable indexes within this bounded view."""
    turns = conversation_turns(memory)
    return {index: value[:650] for index, turn in enumerate(turns, 1)
            if (value := turn.get("user_question"))}


def buyer_statement_fields(memory):
    turns = conversation_turns(memory)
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
    from app.retrieval.evidence_capture import record_evidence

    requested = tuple(dict.fromkeys(field for field in decision.get("recall_fields") or [] if field in FIELDS))
    if not requested:
        requested = ("requirements",)
    evidence = _quoted_evidence(buyer_messages(memory), decision)
    turns = conversation_turns(memory)
    for field in ("budget", "commitments"):
        proposed = evidence[field]
        evidence[field] = []
        for index, turn in enumerate(turns, 1):
            statements = turn.get("buyer_statements") or {}
            stated = [quote for idx, quote in proposed if idx == index
                      and re.search(r"\b(?:my|our)\s+(?:purchase\s+)?budget\b", quote, re.I)
                      and not re.search(r"\b(?:if|hypothetical\w*|suppose|imagine)\b", turn.get("user_question") or "", re.I)]
            if statements.get(field):
                evidence[field].extend((index, quote) for quote in statements[field])
            elif field == "budget" and stated:  # "my budget is…" is personal even when the message also ran a search
                evidence[field].extend((index, quote) for quote in stated)
            elif field == "budget" and turn.get("information_source") == "market":
                evidence["search_filters"].extend((idx, quote) for idx, quote in proposed if idx == index)
        if field == "commitments" and evidence[field]:
            # A later update supersedes an earlier statement such as “no offer yet.”
            latest = max(index for index, _ in evidence[field])
            evidence[field] = [(index, quote) for index, quote in evidence[field] if index == latest]
    saved = getattr(memory, "buyer_brief", None) or {}
    attempts = [turn.get("intent_attempt") or {} for turn in turns]

    def matching_pages(attempt):
        if attempt.get("displayed_search"):
            return [attempt["displayed_search"]]
        return [page for page in attempt.get("displayed_searches") or () if decision.get("beds") in (None, page.get("beds"))
                and decision.get("home_type") in (None, "any", page.get("home_type"))
                and (not decision.get("place") or str(page.get("area")).casefold() == decision["place"].casefold())]

    # A market filter alone is not a buyer commitment. Quote a cap only
    # when the buyer span and the accepted purchase screen agree.
    budget_pages = [(index, quote) for index, quote in evidence["search_filters"]
                    if (cap := parse_budget_aed(quote)) is not None
                    and any(page.get("budget_aed") == cap for page in matching_pages(attempts[index - 1]))]
    referenced = {index for index, _ in evidence["search_filters"]}
    pages = []
    for index in range(len(attempts), 0, -1):
        if not referenced or index in referenced:
            pages = [page for page in matching_pages(attempts[index - 1])
                     if decision.get("beds") in (None, page.get("beds"))]
            if pages:
                break
    shortlist = next((item for item in reversed(attempts) if item.get("shortlist")), {})
    investment = next((item for item in attempts if item.get("budget_statement")), {})
    # The judge's recent assistant-and-user view is shorter than the recall
    # window. Supply the verified buyer quotes used by this answer separately.
    quote_evidence = [
        {"field": field, "quote": quote}
        for field in requested for _, quote in sorted(set(evidence[field]))[-3:]
    ]
    if quote_evidence:
        record_evidence("recalled_buyer_quotes", {"quotes": quote_evidence})
    lines = []
    for field in requested:
        if field == "budget" and type(saved.get("budget")) is int:
            lines.append(f"**{LABELS[field]}:** AED {saved['budget']:,}.")
        elif field == "budget" and investment and not evidence[field]:
            record_evidence("recalled_investment_budget", {
                "budget_aed": investment["purchase_budget"], "buyer_quote": investment["budget_statement"]})
            lines.append(f"**Stated investment budget:** AED {investment['purchase_budget']:,}.")
        elif field == "budget" and budget_pages and not evidence[field]:
            caps = list(dict.fromkeys(parse_budget_aed(quote) for _, quote in sorted(budget_pages)))
            record_evidence("recalled_search_budgets", {"buyer_quotes": budget_pages, "purchase_caps_aed": caps})
            lines.append("**Purchase search budget:** " + " → ".join(f"AED {cap:,}" for cap in caps) + ".")
        elif (field in {"search_filters", "history"} and decision.get("subject") == "shown_projects"
              and len(pages) == 1 and not decision.get("result_positions") and not decision.get("result_page")
              and not any(item.get("kind") == "scenario" for item in decision.get("deliverables") or ())):
            page = pages[-1]
            record_evidence("recalled_project_search", page)
            beds = page.get("beds")
            label = "Studio projects" if beds == 0 else f"{beds}-bedroom projects" if beds is not None else "Projects"
            lines.append(f"**{label} shown:** " + ", ".join(p["name"] for p in page["projects"]) + ".")
            if page.get("area"):
                lines.append(f"Search area: {page['area']}.")
        elif field == "history" and saved.get("history"):
            lines.append(f"**{LABELS[field]}, oldest first**\n" + "\n".join(f"- {value}" for value in saved["history"]))
        elif field == "requirements" and saved:
            from app.answers.buyer_brief import _format_brief
            lines.append(_format_brief(saved))
        elif field == "search_filters" and (filters := _sales_filter_recall(turns, evidence[field])):
            lines.append(f"**{LABELS[field]}**\n{filters}")
        elif field == "history" and shortlist and "budget" in requested:
            page = shortlist["shortlist"]
            beds = page["beds"]
            category = "studio" if beds == 0 else f"{beds}-bedroom" if beds is not None else ""
            filters = " ".join(filter(None, ("completed" if page["ready"] else "", category, page["home_type"])))
            if areas := shortlist.get("compared_areas"):
                lines.append("**Communities compared:** " + ", ".join(areas) + ".")
            where = f" in {page['area']}" if page["area"] else ""
            lines.append(f"**Projects shortlisted{where}**" + (f" ({filters})" if filters else ""))
            rows = page.get("market_rows") or []
            if rows and page.get("rent_period"):
                record_evidence("recalled_project_search", {
                    "source": "DLD sales and registered leases from the earlier project search",
                    "sale_window_months": 12, "rent_dates_inclusive": page["rent_period"],
                    "area": page.get("area"), "beds": beds, "home_type": page.get("home_type"), "rows": rows})
                lines.append("Median annual registered rents, " + " to ".join(page["rent_period"]))
            details = []
            for i, name in enumerate(page["projects"]):
                row = rows[i] if i < len(rows) and rows[i].get("project") == name else {}
                rent = row.get("median_annual_rent")
                label = (f" — AED {rent:,} from {row['contracts']} contracts" if rent is not None
                         else {"lookup_failed": " — lease lookup was unavailable",
                               "unresolved_project": " — project link unverified",
                               "no_records": " — no matching rent"}.get(row.get("lease_status"), ""))
                if row.get("median_sale_12mo") is not None:
                    label += f" · 12-month median sale AED {row['median_sale_12mo']:,}"
                details.append(f"- **{name}**{label}")
            lines.append("\n".join(details))
            if rows and all(row.get("median_annual_rent") is not None for row in rows):
                highest = max(row["median_annual_rent"] for row in rows)
                leaders = [row["project"] for row in rows if row["median_annual_rent"] == highest]
                lines.append("Highest recorded median rent in this group — " + ", ".join(leaders) + ".")
                counts = [row["contracts"] for row in rows if row.get("contracts") is not None]
                if counts and min(counts) < max(counts):
                    largest = [row["project"] for row in rows if row.get("contracts") == max(counts)]
                    lines.append("Largest lease sample — " + ", ".join(largest) + ". "
                                 "A smaller sample makes a median more sensitive to individual leases.")
            # The customer requested history. Quote only the delivered calculation
            # summaries after this shortlist, never use those numbers as filters.
            summaries = []
            for turn in reversed(turns):
                attempt = turn.get("intent_attempt") or {}
                if attempt.get("shortlist"):
                    break
                if attempt.get("action") == "calculate" and turn.get("answer"):
                    first = turn["answer"].strip().split("\n", 1)[0]
                    if len(first) <= 420 and any(c.isdigit() for c in first):
                        summaries.append(first)
            if summaries:
                reported = list(reversed(summaries[:2]))
                record_evidence("recalled_example_text", {"previously_delivered_summary": reported,
                                "use": "Conversation history only. This does not certify the arithmetic or market assumptions."})
                lines.append("**Separate calculation examples discussed**\n" + "\n".join(
                    f"- {summary}" for summary in reported))
            if summaries or any(item.get("kind") == "scenario" for item in decision.get("deliverables") or ()):
                lines.append("**Before buying**\n- Check today's asking price and achievable rent. "
                             "Recorded prices and rents are historical benchmarks and can come from different units.\n"
                             "- Allow for vacancy, maintenance, service charges and management fees. Check acquisition "
                             "and financing costs separately when budgeting and comparing returns.")
        elif evidence[field]:
            verified = sorted(set(evidence[field]))
            if field == "budget":
                verified = verified[-1:]
            lines.append(f"**{LABELS[field]}**\n" + "\n".join(f"- You said “{quote}”" for _, quote in verified))
        elif not (shortlist and "history" in requested and field in {"preferences", "requirements"}):
            lines.append(ABSENT[field])

    if ("budget" in requested and "search_filters" not in requested and not saved.get("budget")
            and evidence["search_filters"] and not budget_pages):
        _, quote = sorted(evidence["search_filters"])[-1]
        lines.append(f"You used “{quote}” as a search filter.")
    return "\n\n".join(lines)
