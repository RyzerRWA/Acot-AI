"""Validate explicit deliverables against the reply without a second model call."""
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from app.answers.finance_calc import _amount, _MONEY
from app.answers.intent_route import parse_bedrooms, parse_budget_aed
from app.answers.query_rewrite import has_exclusive_price_cap


KINDS = ("constraint", "comparison", "calculation", "source", "document", "scenario", "clarification")

_STOP = set("a an and are as at be by can could do for from give how i in is it me my of on or our please show tell that the their these this to was we were what when where which who will with would you your".split())
_LABELS = {
    "source": "Source detail pending for",
    "document": "Document detail pending for",
    "constraint": "Check this requirement",
    "comparison": "Comparison evidence needed for",
    "calculation": "Verified result unavailable for",
    "scenario": "Scenario still to assess",
    "clarification": "Report any missing details for",
}
_STABLE_REQUESTS = (
    ("scenario", re.compile(r"\b(?:downside|worst[- ]case) (?:case|scenario|stress test)\b", re.I)),
    ("document", re.compile(r"\b(?:floor[- ]plan|brochure|document)\s+(?:file or )?page\b", re.I)),
    ("clarification", re.compile(r"\bask (?:only )?what(?:'s| is) missing\b", re.I)),
)
_MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(https?://[^)]+\)", re.I)
_EVIDENCE_GAP = re.compile(r"\b(?:unverif\w*|unavailable|need(?:ed|s)?|missing|(?:can't|couldn't|cannot) (?:confirm|verify|establish|calculate)|unknown)\b", re.I)
_DOCUMENT_SUBJECT = re.compile(r"\b(?:brochure|floor[- ]?plan|file|document|page|dimensions?|phase|lease|permit|title deed)\b", re.I)
_IS_CONDITION = re.compile(r"\b(?:ignore|assuming|with no|without adding|using the same)\b", re.I)
_ISO_DAY = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_MONTH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b", re.I)
_PRICE_CAP = re.compile(r"\b(?:under|below|at most|up to|maximum|cap|all.in)\b", re.I)
_ALL_IN = re.compile(r"\ball[- ]in\b|including (?:closing |acquisition )?fees", re.I)
_SOLD = re.compile(r"\b(?:recorded|registered|completed)\s+(?:home |unit )?(?:sales|transactions|resales)\b", re.I)
_LEASE = re.compile(r"\b(?:registered|signed|recorded)\s+(?:rental )?(?:contracts|leases|rents)\b", re.I)
_DATE_REQUEST = re.compile(r"\b(?:dates?|dated|when|date each|period|start/end date)\b", re.I)
_RECORD_SOURCE_REQUEST = re.compile(
    r"(?:(?:with|give|include|cite|show) )?(?:(?:the|its) )?(?:date and )?source"
    r"(?: and (?:its |the )?(?:date|transaction (?:id|number)))?"
)
_CALC_REQUEST = re.compile(r"^(?:what\b|how much\b|calculat\w*\b|comput\w*\b|(?:give|show|estimate|work out)\b|"
                           r"(?:the )?(?:net yield|gross yield|return|interest rate|monthly payment|price for|median|average)\b)", re.I)
_CARD_COMPARISON = re.compile(
    r"(?:compare (?:them|(?:(?:all|both|these|those) )?(?:the )?"
    r"(?:shown |displayed )?(?:projects|properties|options|cards)|all|both)"
    r"|side by side(?: comparison)?"
    r"|put (?:the )?(?:options|projects|properties)(?: you (?:first )?(?:suggested|recommended|showed)"
    r"| from (?:your|the) last list)? side by side"
    r"|put (?:the )?(?:(?:two|three|four|five|\d+) )?(?:projects|properties|options) from (?:your|the) "
    r"(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)) (?:list|page|batch) side by side"
    r"|show (?:me )?how (?:they|these|those) (?:compare|stack up))"
)
_CARD_PICK = re.compile(
    r"(?:tell me |show me )?which(?: one| option| project| property)? "
    r"(?:is (?:the )?best|(?:you would|would you) (?:pick|choose|recommend)|looks strongest)"
)
_SELECTION = re.compile(
    r"(?:which|what|show me|give me) (?P<quantity>\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"(?: (?:ones|results|records|sales|transactions|examples|properties|projects))?"
    r"(?: (?:that )?(?:fit|match|meet|satisfy|qualify under)(?: (?:the|those|these|my|all|same)"
    r" (?:filters|conditions|criteria|requirements)){0,2})?"
)
_AVAILABILITY_PROOF = re.compile(
    r"(?:explain )?(?:whether|can|does|do|would|if) [\w ]{0,45}"
    r"(?:recorded|registered|previous|past|historical) (?:property )?(?:sales?|transactions?) "
    r"(?:alone )?(?:prove\w*|confirm\w*|establish\w*|show\w*|let me arrange) "
    r"(?:(?!\b(?:and|or|each|cite|link|date)\b)[\w ])*(?:viewings?|availab\w*|vacant possession)"
    r"(?: (?:today|now|currently))?"
)
_INPUT_REQUEST = re.compile(
    r"(?:what|which) (?:facts|figures|numbers|inputs|details|info(?:rmation)?|data|evidence) "
    r"(?:do (?:i|we|you) need|(?:is|are) needed|would (?:i|we|you) need|should (?:i|we) (?:get|collect|check))"
    r"(?: (?:before|to|for) (?:(?!\b(?:and|or|where|when|source|document|each)\b)[\w ]+))?"
)
_INPUT_CUE = re.compile(r"\b(?:to (?:estimate|calculate|work out|verify|assess)|before (?:estimating|calculating)|(?:you|we|i) (?:would )?need|inputs? (?:needed|required))\b", re.I)
_YIELD_INPUTS = (r"\b(?:purchase|buying|acquisition) price\b|\bprice paid\b", r"\b(?:annual|yearly|monthly|expected|collected) rent\b", r"\b(?:operating (?:costs|expenses)|service charges)\b")
_SALE_PRICE_MEASURE = re.compile(r"(?:(?:median|typical) )?(?:(?:actual|recorded|sale) )?(?:sales? )?prices?(?: (?:actually paid|paid|recorded))?")
_SALE_VOLUME_MEASURE = re.compile(r"(?:(?:recent|total|recorded) )?(?:sales? (?:count|counts|activity|volume)|transaction (?:count|counts|volumes?)|(?:count|number) of (?:recorded )?(?:sales|transactions))")


class Status(str, Enum):
    VERIFIED = "verified"
    DISCLOSED = "limitation_disclosed"
    ADDRESSED = "addressed_in_reply"
    UNVERIFIED = "unverified"
    CONFLICT = "evidence_conflicts"


@dataclass(frozen=True)
class RequirementResult:
    kind: str
    quote: str
    status: Status
    evidence: str = ""


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+", text))


def _terms(text):
    words = _normalize(text).split()
    return {word.removesuffix("s") for word in words if len(word) >= 3 and word not in _STOP}


def explicit_requirements(question, decision=None):
    """Accept only bounded spans copied from the latest user message."""
    normalized = _normalize(question)
    decision = decision or {}
    route = decision.get("route") or ""
    if route.startswith("brief_") or route in {"buyer_calculation", "conversation_recall", "buyer_statement"}:
        return ()  # These handlers validate and render their own typed requirements.
    candidates = list(decision.get("deliverables") or [])[:6]
    candidates.extend({"kind": kind, "quote": match[0]} for kind, pattern in _STABLE_REQUESTS if (match := pattern.search(question)))
    results = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        kind, quote = item.get("kind"), item.get("quote")
        if kind not in KINDS or not isinstance(quote, str) or not 4 <= len(quote) <= 120:
            continue
        if kind == "document" and not _DOCUMENT_SUBJECT.search(quote):
            continue
        if kind == "scenario" and _IS_CONDITION.search(quote):
            continue
        if kind == "calculation" and not _CALC_REQUEST.search(quote):
            continue
        key = _normalize(quote)
        if key and f" {key} " in f" {normalized} " and _terms(quote):
            results.setdefault((kind, key), (kind, " ".join(quote.split()).strip(" .?!")))
    return tuple(results.values())


def _numbers(resources):
    return {_amount(match) for match in re.finditer(_MONEY, resources, re.I)
            if re.search(r"AED|[,\.]|(?:k|m|million|thousand)$", match[0].strip(), re.I)}


def _delivered_primary_requirement(kind, quote, answer, prepared, sales):
    """Cover only a bounded restatement of evidence the selected executor actually delivered."""
    phrase = _normalize(quote)
    receipt = prepared.get("sale_selection") or {}
    if kind in {"comparison", "constraint"} and (selection := _SELECTION.fullmatch(phrase)):
        quantity = selection["quantity"]
        amount = int(quantity) if quantity.isdecimal() else 1 + "one two three four five six seven eight nine ten".split().index(quantity)
        unique = {row.get("transaction_id") for row in sales} - {None, ""}
        if amount == receipt.get("limit") == len(sales) == len(unique):
            return Status.VERIFIED, "The scoped query returned the requested number of distinct sale records."
    if (kind in {"source", "clarification"} and prepared.get("evidence_limitation_metric") == "unit_availability"
            and _AVAILABILITY_PROOF.fullmatch(phrase)
            and re.search(r"\b(?:dated confirmation|confirmation dated|dated unit.level confirmation)\b", answer, re.I)):
        return Status.DISCLOSED, "The answer explains the evidence gap and what would establish current availability."
    if (kind == "clarification" and _INPUT_REQUEST.fullmatch(phrase)
            and re.search(r"\bnet (?:rental )?yield\b", prepared.get("question") or "", re.I)):
        # Look for a checklist after a guidance cue. A formula alone does not tell the buyer what to collect.
        for match in _INPUT_CUE.finditer(answer):
            checklist = re.split(r"\bformula\s*:|\bnet yield\s*=", answer[match.end():], maxsplit=1, flags=re.I)[0][:550]
            if all(re.search(term, checklist, re.I) for term in _YIELD_INPUTS):
                return Status.ADDRESSED, "The reply identifies the price, rent and operating-cost inputs."
    return None


def _structured_status(kind, quote, answer, prepared):
    summary = prepared.get("structured_summary") or {}
    reasons = prepared.get("buyer_match_reasons") or []
    if (kind == "comparison" and reasons
            and re.fullmatch(r"(?:explain |show )?why (?:each|each project|each option) (?:is suitable|fits|matches)(?: (?:my|our|the) (?:requirements|criteria|brief))?", _normalize(quote))
            and "**Why these match your brief**" in answer
            and all(f"- **{name}**" in answer for name in reasons)):
        return Status.ADDRESSED, "The shortlist explains the recorded evidence for each returned project."
    cohort = prepared.get("project_market_comparison") or {}
    if len(cohort.get("projects") or ()) >= 2 and cohort.get("figures"):
        request = _normalize(quote)
        complete = all(row.get("count", 0) > 0 for row in cohort["figures"])
        supported = (
            cohort.get("leases") and kind in {"comparison", "constraint"} and re.search(
                r"\b(?:recorded rents?|registered leases?|rental contracts?|annual median|median annual rent)\b", request
            )
            or cohort.get("latest_sale") and kind in {"comparison", "source"} and re.search(
                r"\b(?:most recent(?: recorded)?(?: sale)?|latest (?:recorded )?(?:sale|date))\b", request
            )
            or cohort.get("addresses_income") and kind in {"scenario", "comparison"} and re.search(
                r"\b(?:rental income|change (?:the |your )?(?:ranking|conclusion))\b", request
            )
        )
        if supported:
            return (Status.VERIFIED if complete else Status.DISCLOSED), "The project-scoped comparison shows the requested figures or identifies gaps by project."
    if kind == "source" and _RECORD_SOURCE_REQUEST.fullmatch(_normalize(quote)):
        freshness = summary.get("data_freshness") or {}
        record = freshness.get("sale") or {}
        source = freshness.get("source")
        transaction_id = record.get("transaction_id")
        sale_date = freshness.get("latest_sale_date")
        if (source and transaction_id and sale_date and _normalize(source) in _normalize(answer)
                and str(transaction_id) in answer and str(sale_date) in answer):
            return Status.VERIFIED, "The reply names the recorded source and supplies the dated transaction ID."
    comparison = prepared.get("shown_comparison") or {}
    if summary.get("comparison") and comparison.get("compared_count", 0) >= 2:
        request = _normalize(quote)
        metrics = [part.removeprefix("the ") for part in re.split(
            r"\s+and\s+", re.sub(r"^(?:based on|using|with) ", "", request).removesuffix(" for each")
        )]
        if (kind == "comparison" and comparison.get("recorded_sales_basis") and len(metrics) == 2
                and any(_SALE_PRICE_MEASURE.fullmatch(part) for part in metrics)
                and any(_SALE_VOLUME_MEASURE.fullmatch(part) for part in metrics)):
            return Status.ADDRESSED, "The comparison reports recorded prices and sales counts or discloses missing evidence."
        if kind == "comparison" and _CARD_COMPARISON.fullmatch(request):
            return Status.VERIFIED, "The reply compares the displayed property cards side by side."
        if kind in {"comparison", "clarification", "scenario"} and comparison.get("has_recommendation") and _CARD_PICK.fullmatch(request):
            return Status.VERIFIED, "The reply identifies the leading option or a tie."
    sales = summary.get("transactions") or []
    leases = summary.get("listings") or []
    # Project and advertised prices can have a different basis. Only structured recorded sales
    # prove (or contradict) an amount paid, bedroom count, and transaction month.
    scope = summary.get("sales_scope") or {}
    if not isinstance(scope, dict):
        scope = {}
    confirmed = []
    if kind == "constraint":
        budget = parse_budget_aed(quote) if _PRICE_CAP.search(quote) else None
        beds = parse_bedrooms(quote)
        if sales and budget is not None and not _ALL_IN.search(quote):
            prices = [row.get("price") for row in sales]
            if any(type(price) in (int, float) and (price >= budget if has_exclusive_price_cap(quote) else price > budget) for price in prices):
                return Status.CONFLICT, "A returned recorded sale exceeds the requested price range."
            if all(type(price) in (int, float) for price in prices):
                confirmed.append("Each returned recorded sale was within the requested price range.")
        if len(beds) == 1:
            if sales and any(type(row.get("bedrooms")) is int and row["bedrooms"] != beds[0] for row in sales):
                return Status.CONFLICT, "A returned sale has a different bedroom count."
            if sales and all(row.get("bedrooms") == beds[0] for row in sales):
                confirmed.append("Returned sale records match the bedroom count.")

    if sales and (month := _MONTH.search(quote)):
        requested = datetime.strptime(f"{month[1]} {month[2]}", "%B %Y").strftime("%Y-%m")
        if any(row.get("date") and not str(row["date"]).startswith(requested) for row in sales):
            return Status.CONFLICT, "A returned sale falls outside the requested month."
        if all(str(row.get("date") or "").startswith(requested) for row in sales):
            confirmed.append("Each returned sale is dated within the requested month.")

    if _SOLD.search(quote):
        if sales:
            confirmed.append("The handler returned recorded sale evidence.")
        if leases:
            return Status.CONFLICT, "Rental evidence does not establish recorded sales."
    if _LEASE.search(quote) and sales and not leases and not _SOLD.search(quote):
        return Status.CONFLICT, "Sale evidence does not establish registered leases."

    expected, actual = prepared.get("requested_place"), summary.get("catalog_place")
    if expected and actual and _normalize(expected) in _normalize(quote):
        from app.retrieval.propai_catalog import known_dubai_label

        if _normalize(known_dubai_label(expected) or expected) != _normalize(known_dubai_label(actual) or actual):
            return Status.CONFLICT, "Results are scoped to a different area."
        confirmed.append("The reported scope matches the requested area.")

    if kind in {"source", "comparison", "constraint"} and _DATE_REQUEST.search(quote):
        dated_rows = [row.get("date") or row.get("contract_start") for row in (*sales, *leases)]
        if dated_rows and all(dated_rows):
            confirmed.append("Each returned record has a date.")
        elif _ISO_DAY.search(re.sub(r"https?://\S+", "", answer)) or (scope.get("start_date") and scope.get("end_date")):
            return Status.ADDRESSED, "The reply supplies explicit evidence dates."

    if kind == "calculation" and prepared.get("verified_calculation") and re.search(r"\d", answer):
        return Status.VERIFIED, "The result came from a deterministic calculation."
    if delivered := _delivered_primary_requirement(kind, quote, answer, prepared, sales):
        return delivered
    if confirmed:
        return Status.VERIFIED, " ".join(confirmed)
    if kind == "constraint":
        if budget is not None and budget in _numbers(answer):
            return Status.ADDRESSED, "The reply states the exact cap."
        if len(beds) == 1 and parse_bedrooms(answer) == beds:
            return Status.ADDRESSED, "The reply keeps the requested bedroom count."
    return None


def _covered(kind, quote, answer):
    if kind == "clarification" and "?" in answer and not _INPUT_REQUEST.fullmatch(_normalize(quote)):
        return True
    if kind == "scenario" and re.search(r"\b(?:downside|worst[- ]case|stress test|rent (?:falls|drops)|(?:lose|lost|loss of) (?:rent|income|car access))\b", answer, re.I):
        return True
    wanted = _terms(quote)
    if not wanted:
        return True
    for passage in re.split(r"\n\s*\n", answer):
        overlap = wanted & _terms(passage)
        if len(overlap) < max(1, (len(wanted) * 2 + 2) // 3):
            continue
        if kind == "source" and not (_MARKDOWN_LINK.search(passage) or _EVIDENCE_GAP.search(passage)
                                      or re.search(r"\b(?:records?|register|authority|report|archive|publication)\b", passage, re.I)):
            continue
        if kind == "calculation" and not (re.search(r"\d", passage) or _EVIDENCE_GAP.search(passage)):
            continue
        return True
    return False


def requirement_statuses(requirements, answer, prepared=None):
    for kind, quote in requirements:
        assessed = _structured_status(kind, quote, answer, prepared or {})
        if assessed is None:
            covered = _covered(kind, quote, answer)
            status = Status.UNVERIFIED
            if covered:
                status = Status.DISCLOSED if _EVIDENCE_GAP.search(answer) else Status.ADDRESSED
            assessed = status, ""
        yield RequirementResult(kind, quote, *assessed)


def coverage_note(requirements, answer, prepared=None):
    """Flag unaddressed components without certifying claims or changing results."""
    missing = [f"- {item.evidence} Check **{item.quote}**." if item.status == Status.CONFLICT else
               f"- {_LABELS[item.kind]} **{item.quote}**."
               for item in requirement_statuses(requirements, answer, prepared)
               if item.status in (Status.UNVERIFIED, Status.CONFLICT)]
    return "\n\n**Still to verify**\n" + "\n".join(dict.fromkeys(missing)) if missing else ""
