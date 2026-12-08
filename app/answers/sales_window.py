"""Explicit date windows for sale lists, shared by project and area requests."""
import re


def sales_window(question: str | None, *, default_recent=True, reference_date=None) -> dict:
    text = question or ""
    if re.search(r"\b(?:all[- ]time|full history|entire history|all historical)\b", text, re.I):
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
    if default_recent and re.search(r"\b(?:recent(?:ly)?|lately|latest|newest|last year|past year|last Day)\b", text, re.I):
        return {"months": 12}
    return {}


def window_note(window: dict) -> str:
    months = window.get("months")
    return f"\n\nPeriod: last {months} months. Older records are excluded." if months else ""
