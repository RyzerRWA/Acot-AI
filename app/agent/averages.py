"""When a question asks for the arithmetic mean, and whether the answer shows it.

On its own "average" is answered with the median. Asked beside the median, or as "mean", it is the arithmetic
mean: code adds that figure to every records lookup and checks that the answer carries it.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

FIELDS = {"sales": {"value": "price", "psf": "price_per_sqft", "size": "size_sqft"},
          "rents": {"value": "annual_rent", "psf": "rent_per_sqft", "size": "size_sqft"}}

_MEDIAN = re.compile(r"\bmedians?\b|माध्यिका|मीडियन|मेडियन|الوسيط|وسيط", re.I)
_AVERAGE = re.compile(r"\b(?:averages?|avg|avrg|avrage)\b\.?|औसत|متوسط", re.I)
_EXPLICIT = re.compile(r"\b(?:arithmetic|arithmetical|statistical|mathematical|weighted|simple|true|actual)\s+"
                       r"(?:mean|average)\b", re.I)
_NOT_MEDIAN = re.compile(r"\b(?:not|instead of|rather than|as opposed to)\s+(?:the\s+|a\s+|just\s+)?median\b", re.I)
_NOT_AVERAGE = re.compile(
    r"\b(?:above|below|under|over)[\s-]+(?:the\s+)?(?:market\s+)?average\b|\bon average\b"
    r"|\b(?:not|instead of|rather than|without)\s+(?:the\s+|an?\s+|just\s+)?(?:average|mean)\b"
    r"|\b(?:average|mean)(?:\s+of)?(?:\s+[\w-]+){0,4}?\s+medians\b"
    r"|\b(?:average|mean)\s+of\s+(?:the\s+|those\s+|these\s+|their\s+)?(?:\w+\s+)?median\b", re.I)
_MEAN_NOUN = (r"(?:sales?|selling|sold|purchase|transaction|property|home|market|annual|yearly|monthly|rental|"
              r"rents?|prices?|pricing|values?|costs?|psf|per|size|area|amount|figures?|rates?|statistics?|"
              r"sq\.?\s*ft|square|apartment|villa|studio)")
_MEAN = re.compile(
    rf"\bmean(?=\s+{_MEAN_NOUN}\b|\s*(?:,|/|&|\(|\)|\band\b|\bor\b|\bvs\.?\b|\bversus\b))"
    r"|(?:(?<=\bthe )|(?<=\ba )|(?<=\boverall )|(?<=\btotal )|(?<=\band )|(?<=\bor )|(?<=\bvs )|(?<=\bvs\. )"
    r"|(?<=\bversus )|(?<=\bwith )|(?<=& )|(?<=, )|(?<=/)|(?<=\())mean\b"
    r"|\bmean(?=\s+of\b)|^\s*mean\s*[?.!]*$", re.I)
_VERB_MEAN = re.compile(r"\b(?:i|you|we|they|to|does|do|did|would|will|could|can|should|might|may|must|that|this|"
                        r"it|which|what|really|actually|exactly|also|just)\s+mean\b"
                        r"|\b(?:does|do|did)\s+(?:[\w'-]+\s+){1,4}mean\b(?=\s*(?:[,?]|and\b|or\b|for\b|$))", re.I)

_PSF = re.compile(r"(?:per|/|a)\s*(?:sq|square)|\bpsf\b|\bsq\.?\s*ft\.?\s+(?:price|rate|rent|cost)|"
                  r"(?:price|rent|rate|cost)\s*\(?\s*sq", re.I)
_SIZE = re.compile(r"\b(?:size|sizes|built[\s-]?up|unit area|floor area|sq\.?\s*ft|sqft|square\s+f(?:oo|ee)t)\b", re.I)
_MONEY = re.compile(r"\b(?:prices?|pricing|rents?|rental|values?|costs?|amounts?|sales?|selling|sold|transactions?|"
                    r"worth)\b|कीमत|किराया|سعر|إيجار", re.I)
_OTHER = re.compile(r"\b(?:yields?|roi|returns?|growth|appreciation|delay|completion|complete|progress|interest|"
                    r"number of|count of|volume|days|months|holding|gain|service charges?|commute|rating)\b", re.I)
_FOLLOW_UP = re.compile(r"^\s*(?:and|also|what about|how about|(?:the\s+)?same|now (?:for|the same)|ok|okay|yes|sure|"
                        r"do (?:it|that|the same)|repeat|show (?:it|that|the same))\b", re.I)
OVERALL_ASK = re.compile(r"\b(?:overall|combined|aggregate|grand total|in total|across all|all (?:bedrooms|units|"
                         r"properties|homes) together)\b", re.I)


def _mean_spans(text: str) -> list[tuple[int, int]]:
    verbs = [m.span() for m in _VERB_MEAN.finditer(text)]
    return [m.span() for m in _MEAN.finditer(text) if not any(a <= m.start() < b for a, b in verbs)]


def _measure(span: str) -> str | None:
    """'value', 'psf' or 'size'; '' when the words name no measure; None for a measure records cannot average."""
    if _OTHER.search(span):
        return None
    if _PSF.search(span):
        return "psf"
    if _SIZE.search(span) and not re.search(r"\b(?:prices?|rents?|costs?|values?)\b", span, re.I):
        return "size"
    if _MONEY.search(span):
        return "value"
    return ""


def _measure_at(text: str, start: int, end: int) -> str | None:
    after = re.split(r"[;?!\n]|\.(?:\s|$)", text[end:end + 90])[0]
    # "average and median price per sq ft": the measure follows the other statistic.
    after = re.sub(r"^\s*(?:,|/|&|and|or|vs\.?|versus)?\s*(?:the\s+)?(?:median|average|avg|mean)s?\b", "", after,
                   flags=re.I)
    clause = after.split(",")[0]
    clause = re.split(r"\b(?:and|plus|along with|as well as|with)\s+(?:the\s+|its\s+)?(?:median|average|avg|mean|"
                      r"total|count|number)\b", clause, flags=re.I)[0]
    clause = re.split(r"\b(?:broken down|breakdown|grouped|split|by|for|in|across|over)\b", clause, flags=re.I)[0]
    found = _measure(clause)
    if found != "":
        return found
    before = re.split(r"[;?!\n,]|\.(?:\s|$)", text[max(0, start - 60):start])[-1]
    return _measure(before)


def requested(question: str, earlier: str = "") -> tuple[str, ...]:
    """The measures ('value', 'psf', 'size') this question wants as an arithmetic mean; () when none."""
    raw = str(question or "")
    text = _NOT_AVERAGE.sub(" ", raw)
    explicit = [m.span() for m in _EXPLICIT.finditer(text)]
    means = [s for s in _mean_spans(text) if not any(a <= s[0] < b for a, b in explicit)]
    averages = [m.span() for m in _AVERAGE.finditer(text) if not any(a <= m.start() < b for a, b in explicit)]
    short = len(raw.split()) <= 14
    paired = bool(_MEDIAN.search(text) or _NOT_MEDIAN.search(raw))
    if averages and not paired and earlier and short and _MEDIAN.search(earlier) \
            and (_FOLLOW_UP.search(raw) or len(raw.split()) <= 6):
        paired = True
    spans = explicit + means + (averages if paired else [])
    if not spans:
        if earlier and short and _FOLLOW_UP.search(raw) and not _MEDIAN.search(raw) and not averages:
            return requested(earlier)
        return ()
    found, unnamed = [], False
    for start, end in spans:
        measure = _measure_at(text, start, end)
        if measure == "":
            unnamed = True
        elif measure and measure not in found:
            found.append(measure)
    if unnamed and not found:
        whole = _measure(text)
        if whole is None and not re.search(r"\b(?:prices?|rents?)\b", text, re.I):
            return ()
        if whole is None:
            whole = _measure(_OTHER.sub(" ", text))
        if whole == "psf" and re.search(r"\b(?:prices?|rents?)\b(?!\s*(?:per|/))", text, re.I):
            whole = "value"
        found.append(whole or "value")
    return tuple(found)


def for_turn(ctx: dict) -> tuple[str, ...]:
    if "mean_measures" not in ctx:
        ctx["mean_measures"] = requested(ctx.get("question") or "", ctx.get("last_question") or "")
    return ctx["mean_measures"]


def fields_for(table: str, measures) -> list[str]:
    return [FIELDS[table][m] for m in measures if m in FIELDS.get(table, {})]


def with_metrics(metrics, fields, median: bool) -> list[dict]:
    """The query's own metrics first (so 'metric_1' ordering holds), then any missing median and mean."""
    out = [m for m in (metrics or []) if isinstance(m, dict)] or [{"fn": "count", "field": "none"}]
    have = {(m.get("fn"), m.get("field")) for m in out}
    for field in fields:
        for fn in (("median", "avg") if median else ("avg",)):
            if (fn, field) not in have:
                out.append({"fn": fn, "field": field})
                have.add((fn, field))
    return out


def _stat(row: dict, fn: str, field: str):
    names = {"avg": ("avg", "average"), "median": ("median",)}[fn]
    for key, value in row.items():
        key = str(key)
        if value is not None and any(key == f"{n}_{field}" or re.fullmatch(rf"metric_\d+_{n}_{field}", key)
                                     for n in names):
            return float(value)
    return None


def _count(row: dict):
    for key, value in row.items():
        if value is not None and (key == "records" or re.fullmatch(r"metric_\d+_count_\w+", str(key))):
            return int(value)
    return None


def _label(row: dict, place: str) -> str:
    bits = []
    for key, value in row.items():
        if str(key).startswith("metric_") or key in {"records", "few_records", "bedroom_label", "flag"} \
                or re.match(r"(?:median|average|avg|typical|previous|change)_", str(key)):
            continue
        if key == "bedrooms":
            if value == "all":
                continue
            try:
                n = int(float(value))
                bits.append("Studio" if n == 0 else f"{n}-bedroom")
            except (TypeError, ValueError):
                bits.append("Unknown bedrooms" if value in (None, "unknown") else str(value))
        elif value not in (None, ""):
            bits.append("Ready" if value == "Existing" else str(value))
    return ", ".join(bits) or place


def record(ctx: dict, query: int, rows, fields, *, scope: str, place: str, overall: bool = False,
           key: str = "mean_rows") -> None:
    for row in rows or []:
        for field in fields:
            mean = _stat(row, "avg", field)
            if mean is None:
                continue
            label = _label(row, place)
            if overall:
                label = f"Overall ({label})" if label != place else f"Overall, {place}"
            ctx.setdefault(key, []).append({
                "query": query, "label": label, "field": field, "avg": mean, "median": _stat(row, "median", field),
                "count": _count(row), "overall": overall, "scope": scope})


def shown(value: float, field: str) -> str:
    if field.endswith("per_sqft"):
        return f"AED {value:,.1f} per sq ft"
    whole = int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return f"{whole:,} sq ft" if field == "size_sqft" else f"AED {whole:,}"


_WRITTEN = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\d,]|\.\d|\s*%)\s*(k|mn|m|million|bn|billion|thousand)?"
                      r"(?![\w%])", re.I)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


def written(text: str) -> list[tuple[float, float]]:
    """(value, tolerance) for each number in the answer."""
    out = []
    for raw, unit in _WRITTEN.findall(text or ""):
        raw = raw.replace(",", "")
        value = float(raw)
        if unit:
            scale = _SCALE[unit.lower()]
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            out.append((value * scale, 0.5 * scale / 10 ** decimals + 1e-6))
        else:
            out.append((value, 0.5 + 1e-6))
    return out


def _has(numbers, target) -> bool:
    return target is not None and any(abs(v - target) <= tol for v, tol in numbers)


_SAYS_MEAN = re.compile(r"\b(?:averages?|avg|mean|averaged)\b|औसत|متوسط", re.I)


def missing(answer: str, ctx: dict) -> list[dict]:
    """Means the answer owes: one for every row whose median it shows, the overall one when asked for, and at
    least one in any case."""
    rows = ctx.get("mean_rows") or ctx.get("mean_rows_spare") or []
    if not rows:
        return []
    numbers = written(answer)
    labelled = bool(_SAYS_MEAN.search(answer or ""))

    def present(row):
        same = row["median"] is not None and abs(row["avg"] - row["median"]) <= 1
        return _has(numbers, row["avg"]) and (labelled or not same)

    groups: dict = {}
    for row in rows:
        anchor = row["median"] if row["median"] is not None else (row["count"] if (row["count"] or 0) > 31 else None)
        if anchor is not None and anchor > 31 and _has(numbers, anchor):
            groups.setdefault((row["field"], round(anchor)), []).append(row)
    owed = [group[0] for group in groups.values() if not any(present(r) for r in group)]
    used = {r["query"] for group in groups.values() for r in group} | {r["query"] for r in rows if present(r)}
    if OVERALL_ASK.search(str(ctx.get("question") or "")):
        for field in dict.fromkeys(r["field"] for r in rows):
            totals = [r for r in rows if r["overall"] and r["field"] == field and r["query"] in used]
            if totals and not any(present(r) for r in totals) and totals[0] not in owed:
                owed.append(totals[0])
    if not owed and not any(present(r) for r in rows):
        if not any(v > 31 for v, _ in numbers):
            return []  # a clarifying question or a text-only reply
        first = rows[0]["query"]
        pool = [r for r in rows if r["query"] == first]
        owed = [next((r for r in pool if r["overall"]), pool[0])]
    unique = {}
    for row in owed:
        unique.setdefault((row["field"], row["avg"]), row)
    return list(unique.values())[:12]


def problem(answer: str, ctx: dict) -> str | None:
    owed = missing(answer, ctx)
    if not owed:
        return None
    listed = "; ".join(f"{r['label']}: {shown(r['avg'], r['field'])}" for r in owed)
    return ("the user asked for the average (arithmetic mean) as its own figure, separate from the median. "
            f"Show these averages, labelled 'Average': {listed}")


_BLANK = re.compile(r"^[\s*_]*(?:[—–-]+|n/?a|none|null|not available|unavailable)?[\s*_]*$", re.I)


def fill(answer: str, ctx: dict) -> str:
    """Last resort after the rewrite: fill blank average cells, or add the missing averages below the answer."""
    owed = missing(answer, ctx)
    if not answer or not owed:
        return answer
    lines = answer.split("\n")
    column, width = None, 0
    for i, line in enumerate(lines):
        if not line.strip().startswith("|"):
            column = None
            continue
        cells = line.split("|")
        if i + 1 < len(lines) and re.fullmatch(r"[\s|:-]+", lines[i + 1]) and "-" in lines[i + 1]:
            hits = [j for j, c in enumerate(cells) if _SAYS_MEAN.search(c) and not _MEDIAN.search(c)]
            column, width = (hits[0] if len(hits) == 1 else None), len(cells)
            continue
        if column is None or len(cells) != width or not _BLANK.match(cells[column]):
            continue
        numbers = written(line)
        match = [r for r in owed if r["median"] is not None and _has(numbers, r["median"])]
        if len(match) > 1:
            match = [r for r in match if _has(numbers, r["count"])]
        if len(match) == 1:
            cells[column] = f" {shown(match[0]['avg'], match[0]['field'])} "
            lines[i] = "|".join(cells)
            owed.remove(match[0])
    answer = "\n".join(lines)
    if not owed:
        return answer
    names = {"price": "sale price", "annual_rent": "annual rent", "price_per_sqft": "price per sq ft",
             "rent_per_sqft": "rent per sq ft", "size_sqft": "size"}
    blocks = []
    for field, scope in dict.fromkeys((r["field"], r["scope"]) for r in owed):
        items = "; ".join(f"{r['label']}: {shown(r['avg'], field)}" for r in owed
                          if (r["field"], r["scope"]) == (field, scope))
        blocks.append(f"**Average {names.get(field, field)}** ({scope}): {items}.")
    return answer.rstrip() + "\n\n" + "\n\n".join(blocks)
