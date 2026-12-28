"""Explicit date windows for sale lists, shared by project and area requests."""
import re


_ALL_TIME = re.compile(r"\b(?:all[- ]time|full history|entire history|all historical)\b", re.I)
# Weaker wording ("the entire sales data") means every year only when no other period is named.
_ALL_RECORDS = re.compile(
    r"\b(?:entire|whole|complete|full|all(?: the)?)\s+(?:recorded\s+)?(?:(?:sales?|rent(?:al)?s?|transactions?|price)\s+)(?:data|records?|history)\b"
    r"|\b(?:over|across|from|in|for|on|using)\s+(?:the\s+|all\s+)*(?:entire|whole|complete|full|all)\s+(?:the\s+)?(?:data|records?|period|years)\b"
    r"|\bsince (?:the )?(?:beginning|start|records began)\b", re.I)
_OTHER_PERIOD = re.compile(r"\b(?:last|past|this|previous)\s+(?:\d+\s+)?(?:days?|weeks?|months?|quarters?|years?)\b|\b20\d{2}\b", re.I)
_REJECTED_PERIOD = re.compile(r"\b(?:not|instead of|rather than|beyond|more than)\s+(?:just\s+|only\s+|the\s+)*(?:last|past)\s+(?:\d+\s+)?(?:months?|years?)\b", re.I)


def asks_all_time(question: str | None) -> bool:
    """Whether the user wants every recorded year, not the usual 12 months."""
    text = _REJECTED_PERIOD.sub(" ", question or "")
    return bool(_ALL_TIME.search(text) or (_ALL_RECORDS.search(text) and not _OTHER_PERIOD.search(text)))


def sales_window(question: str | None, *, default_recent=True, reference_date=None) -> dict:
    text = question or ""
    if asks_all_time(text):
        return {}
    lookback = re.search(r"\b(?:last|past)\s+(\d+)\s+(months?|years?)\b", text, re.I)
    if lookback:
        months = int(lookback[1]) * (12 if lookback[2].lower().startswith("year") else 1)
        return {"months": max(1, min(months, 1200))}
    from app.retrieval.propai_catalog import _MONTH_NUMBERS, parse_sale_month_year

    month, year = parse_sale_month_year(text)
    if year:
        return {"year": year, **({"month": month} if month else {})}
    year_only = re.search(r"\b(20\d{2})\b", text)
    if year_only:
        return {"year": int(year_only[1])}
    if reference_date is not None:
        # Full unambiguous month names. "May" needs capitalization or a calendar preposition.
        months = {name: number for name, number in _MONTH_NUMBERS.items() if len(name) > 3}
        matched = {months[word.lower()] for word in re.findall(r"\b[A-Za-z]+\b", text)
                   if word.lower() in months and word.lower() != "sept"}
        if re.search(r"\bMay\b", text) or re.search(r"\b(?:in|during|for|from) may\b", text, re.I):
            matched.add(5)
        if len(matched) == 1:
            month = matched.pop()
            return {"month": month, "year": reference_date.year - (month > reference_date.month)}
    if default_recent and re.search(r"\b(?:recent(?:ly)?|lately|latest|newest|last year|past year)\b", text, re.I):
        return {"months": 12}
    return {}


def window_note(window: dict) -> str:
    months = window.get("months")
    return f"\n\nPeriod: last {months} months. Older records are excluded." if months else ""
