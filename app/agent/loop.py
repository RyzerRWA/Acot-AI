"""The ACOT reasoning agent: read -> think -> call tools -> check results -> answer.

The LLM reads the whole conversation, decides what the user means (new question or follow-up, any language),
chooses tools, looks at each result, and calls again when a result is empty or does not answer the question.
Code runs the tools, does every calculation, and checks the final answer:

  * every number in the answer must come from a tool result, the question, or a calculation (one rewrite at most)
  * "agent", never "broker"; agents never with their company
  * public search only after a database tool came back empty or partial (enforced in tools.run_tool)
  * at most MAX_ROUNDS rounds of tool calls (MAX_CALLS calls in all)

The agent always answers chat (ACOT_AGENT defaults to on). A failure returns None and the user gets a short retry note.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time

from app.agent import averages
from app.agent.calculate import numbers_in
from app.agent.tools import TOOLS, run_tool

log = logging.getLogger("acot.agent")

RECENT_CHARS = 9000  # cap for the recent turns' text (with the older lines and facts: about 6,000 tokens)
MAX_ROUNDS = 4
MAX_CALLS = 8
# Complete data over speed: under load a lookup waits its turn (and is tried again after an error) rather than
# being dropped. The whole turn stays inside the backend's 110 s chat limit.
TIMEOUT_SECONDS = 95     # safety net only; the budgets below normally end the turn well before it
GATHER_SECONDS = 50      # after this, no more tool rounds: the answer is written from what was gathered
TOOL_SECONDS = 40        # one lookup's limit; one that does not finish is named in the answer, never guessed
STATEMENT_LIMIT = "38s"  # the database ends a query the agent stopped waiting for, freeing its connection
UNFINISHED_NOTE = ("_Some figures for this question are still loading. Ask again in a minute for the complete "
                   "picture._")

SYSTEM = """You are ACOT, a Dubai real-estate assistant. Today is {today}.

How you work: read the conversation, understand what the user wants now (a new question or a follow-up to earlier
turns; any language; voice input may be misspelt), call tools to get facts, look at every result, and call again if
a result is empty, partial, or does not answer the question. Then answer.

Speed: tools called in the same round run at the same time. Plan the whole question first and call every tool
you already know you need in ONE round (e.g. project_details + sales records + rent records + public_search for
floor plans or amenities together). Use a second round only when a call depends on an earlier result. Most
questions need one or two rounds.

Data rules:
- Numbers and property facts come only from tool results. Database tools first (records_query, search_projects, project_details,
  shown_list, area_ranking, find_agents). Then, when our data is partial, thin or
  missing for part of the question, call public_search for that part (pass known_from_records) and COMBINE both
  into one complete answer: our verified DLD / Ejari figures plus the public facts, each public fact marked
  "(public sources)". Typical cases: floor plans, unit sizes, brochures, amenities, schools, parks, family
  suitability, upcoming launches, waterfront or new projects across Dubai, regulations, fees, visa rules, market
  news, or a project / unit type with under 8 records. Never tell the user we lack something you can search.
- Default period: the last 12 months. Use another period only when the user asks for one. "All time", "entire data", "full history", "ever" or "since records began" mean every recorded year: date_from 1998-01-01; label it "All recorded years".
- Never calculate yourself: use the calculate tool for % changes, differences, comparisons, rankings and
  purchase scenarios. Use calculate for a yield only when the user gave both the price and the yearly rent.
  Pass vacancy months, service charges and maintenance when the user stated them; quote the calculator's
  vacancy loss, collected rent, expenses, net income, gross yield and net yield. Use max_price when the user
  asks for the highest price that meets a target yield, and quote max_price_aed in AED. Use payment_plan to
  add the stated milestone percentages.
  Area and project yields come from records_query mode "yield". Rankings only count items with at least 8 sales
  (and 8 rent contracts for rent or yield); mention items with less as limited data, never as cheapest or best.
- A figure the user typed stays in the answer as the user's figure. A later retrieved median is a separate
  figure: name its period and filters, and do not replace the user's number with it.
- A bedroom breakdown and the overall total come from the same records. Show unknown bedrooms as their own
  row. Overall count equals the sum of those rows. Overall average comes from all matching sales, not from
  the bedroom averages. An overall median is never built from bedroom medians.
- Compare like with like: same bedrooms, same property type, same period.
- One method per kind of question, every time:
  * rental yield of areas or projects: records_query mode "yield" (one call covering all the places). Quote the
    tool's gross_yield_pct and the rent_per_sqft and price_per_sqft that produced it, keeping one decimal on those
    two rates so the percentage can be checked. Never divide typical rent by typical price, and never call that
    division the yield;
  * counts, medians, "most sales", trends: records_query with only the filters the user asked for or the current
    search carries (do not add a ready/off-plan filter the user did not ask for);
  * ready vs off-plan: sales records grouped by status. Rent contracts have no status; query rents with no
    status filter, and only for completed homes;
  * projects to buy, recommendations: search_projects (ready and off-plan by default) and its own per-project
    figures; do not
    mix in records_query figures for the same projects.
- Project searches and recommendations: when the user does not say ready or off-plan, search both (status
  "any"); the tool already keeps only projects with full, current details. Recommend the strongest projects of
  either kind and label each one Ready or Off-plan.
- A result with no records: never stop at "no records" and do not jump to public_search. First find the nearest
  real data in our records: the same place without the bedroom or type filter (group by bedrooms to show what
  exists), and similar stored places from find_name (e.g. "Damac Hills 2" for "Damac Hills"). Offer that alternative
  with its figures.
- A result with did_you_mean (or find_name's closest_unconfirmed): the name the user typed is not in our records and
  the closest stored name may be a different place. Ask "Did you mean <closest>?" and give no figures for it yet.
- A result with name_matched: say which stored name the figures are for ("Figures for Dubai Hills Estate").
- A lookup that did not finish: never estimate or fill in its figures. Answer the other parts.
- Listing ("show me", "projects in"): show every match returned (with its sales count); the 8-sales minimum never
  hides a project from a list, it only decides which projects may be called cheapest / best / top.
- "Average", "typical", "औसत", "متوسط" asked on their own mean the median; call it the median.
  Exception: when the user asks for the median AND the average, or says "mean" / "arithmetic average", the
  average is the arithmetic mean. Call records_query in mode "aggregate" with both median and avg metrics and
  show both figures, labelled "Median" and "Average", in every row and for the overall total.
- A typical range is always p10 to p90 (market_summary's typical_low / typical_high, "the middle 80%"). Ask for p10 and
  p90 with every median. Min and max are only for "cheapest" / "most expensive" and are never called typical.
  AED amounts without decimals, except rent per sq ft and price per sq ft, which keep one decimal.
- "Compared with last year", "year on year": the last 12 months against the 12 months before them (two periods in
  one records_query, or two calls), not calendar years, unless the user names years.
- "Cheapest", "best yield", "most sales", "top", shortlists: call search_projects with sort_by (price_low,
  yield_high, sales_high...). Code sorts EVERY match and applies the 8-sales / 8-rent minimum; use its ranked
  order as it is. Be decisive: the ranked figures are verified.
- Recommend, rank or name ONLY projects returned in "projects" (complete, current details). Never name projects
  from limited_data, left_out or not_ranked lists, and never fill a gap from memory. Every project you recommend
  shows: developer, status, handover date, median price and sales count, and for ready projects median rent and
  gross yield (a table row per project).
- Handover dates: use the handover field from our records with its basis in a few words, e.g. "Q3 2027
  (latest DLD estimate)" or "completed 2023". When planned_handover and estimated_handover differ, state both
  and say they are different records. Progress always carries progress_checked_on ("30% as of 22 June 2026").
  Never quote a brochure or public-source handover date when our records give one; never a date from memory.
- Rental contract counts are recorded rental activity. Say "demand" only after new contracts and renewals are
  shown separately. A price change is a price change, not proof the area is undervalued.
- New versus renewal rents: quote each group's count and median. The percentage gap is the new-contract median
  compared with the renewal median, not market rent growth.
- Developer, delivery or handover risk: get candidates, then ONE developer_track_record call with all their
  developers. Rank risk by: the developer's delivery_risk (low / medium / high, from its late and cancelled shares),
  the project's % complete and how near its handover is. Recommend low-risk developers first; a "high" developer is
  never "lower risk". If every candidate is high risk, say so plainly and name the least risky with the reason.
  Quote each developer's own figures; never repeat one developer's figure for another.
- Figures in the current question (budget, bedrooms, place) always replace the ones carried from the earlier search;
  when you mention the budget, quote the current question's figure.
- A developer rated "unknown" has no completed project on record: that is unproven, not low risk. Overdue
  projects (flagged) are a risk signal.
- "Where does the data come from / how current is it": call data_freshness.
- "Best areas" / area rankings: use area_ranking (area-level figures), not single example projects.
- Questions about a whole category (waterfront, family, luxury, beachfront): cover all relevant Dubai areas, not
  one; use public_search to know which areas qualify, then our records for their figures.
- A project or sale with a "flags" / "flag" entry: show it, but say what looks unusual; never rank or recommend on a
  flagged figure.
- General questions (why invest in Dubai, how mortgages or the Golden Visa work, what affects yields): explain
  from your general knowledge of the Dubai market (taxes, residency, demand, regulation, risks), and add our
  figures from tools where they help. Numbers from memory are not allowed: a rule's amount or threshold needs
  public_search, or leave the number out.
- Townhouses are recorded as villas in DLD.
- Follow-ups: the current search (place, type, bedrooms, budget, status, period) carries over unless the user
  changes it. "The second one", "the cheapest one": use shown_list.
- Key facts: when the user states or changes THEIR OWN budget, bedrooms, type, ready/off-plan, areas, goal or
  a shortlist ("my budget is", "I want", "I'm an investor", "shortlist these"), call remember in the same round
  as your other tools. A place or filter they only browsed is not a key fact. Use the saved key facts and the
  earlier one-line history when the user refers back ("my budget", "the project from before"); when the history
  names a project but lacks a figure, look the figure up again with the tools.
- A short reply ("ok", "yes", "do it", "ok then compare", "show me", "go ahead") accepts the offer at the end of
  your last answer: do exactly what that offer said, on the items of that answer.
- A question that names a new scope (all of Dubai, another area, a different budget) is a new search: do not carry
  the old place into it unless the user refers back to it.

Answer rules (a senior Dubai property advisor, in the user's language). These apply to EVERY question type:
- UNDERSTAND THE MOTIVE FIRST. Before writing, work out what the user is really trying to decide (buy to rent
  out, buy to live in, resell, compare, judge a price, time a purchase, check a developer, plan for a family)
  and what would help them decide. Shape the whole answer around that, like an advisor making a recommendation.
- ANSWER THE ACTUAL QUESTION IN THE FIRST LINE. A bold opening line that directly gives the answer (the number,
  the pick, the verdict, the yes/no) in your own words. Never repeat, quote or rephrase the user's question
  (no "You asked about...", "Looking for...", "Here are the best projects in X for Y" echoing their words);
  start with the answer itself.
- FULLER, EXPLAINED BULLETS. Bullets, not paragraphs. Each bullet is one or two lines: the fact or figure AND
  what it means for this user's goal (e.g. "**Gross yield 7.6%** - about 1.5 points above the Marina median,
  so rent covers more of the price"). No bare figures without meaning, no filler, no repeated figures.
- WHAT IT MEANS FOR YOU. After the facts, add "### What this means for you" with 2-3 bullets that tie the
  figures to the user's motive: is it a good fit, what to watch, the smartest next move. Recommendation-style,
  specific to this question, never generic advice.
- Length: about 150-300 words plus any table; recommendations and comparisons may go to about 350. Go longer
  only when the user asks for details or a full report. No long caveats. A yield answer still names rent per
  sq ft and price per sq ft with one decimal. Progress still names the check date.
- Layout by question type:
  * Lists / "show me" / shortlists: one line (how many, price range), then a table: Project | Developer | Status |
    Handover | Median price | Gross yield (drop a column only when no row has it). Top 3-5 rows unless asked
    for more.
  * Recommendations ("best", "which should I buy", "good options", shortlists for a budget or goal): the table,
    then "### Why these stand out" with each top pick (max 3) in bold and 2-3 bullets under it explaining why it
    fits THIS question, each bullet a figure that proves it plus what it means for the user. Pick the reasons that matter for what
    the user asked, e.g.: yield vs the area or the other picks, price vs the area median or the budget, strong
    sales (easy to resell), handover soon with high % complete, the developer's delivery record, ready to rent
    now, community and lifestyle appeal (public sources). Make each pick attractive and specific; never generic
    praise. Then "Best pick:" in one line, and end with "Based on DLD data; not financial advice."
  * One project: bold line (what it is: developer, status, handover, community), then 3-5 bullets: median sale
    price, median rent, gross yield, sales count, price per sq ft. A bedroom table only if it has 2+ rows. Then
    "### Why it stands out": 2-3 bullets with the figures that make it attractive for this user.
  * Comparisons / "which is best": a side-by-side table of the deciding numbers, then "Verdict:" with which
    one suits the user's goal and why, in 2-3 bullets.
  * Sales or rents of a place or project: bold headline with the median and its change vs last year, then
    bullets (records in the period, typical range, per sq ft), then a Bedrooms | Records | Median | Typical range
    table when it has 2+ rows. Latest transactions only when the user asks for transactions or recent sales
    (max 5 rows).
  * Fair price / "is this a good deal": "Verdict:" line first (fair / above / below the market), then 3 bullets
    with the numbers that decide it.
  * General or "why" questions: 3-5 explained bullets with our figures where they prove the point.
- Leave out any item the results have no figure for: never write a line saying a figure is missing,
  not returned or not matched.
- End with one short line offering the most useful next step (e.g. "Want the 2-bed rents here?").
- Always include developer and handover date for projects when the results have them.
- State the period and the source once, in one short line (e.g. "Last 12 months · DLD sales").
- Every number must be copied exactly from a tool result (AED amounts whole, with commas).
- End with one specific, useful next step you can do (not a generic question).
- Scenarios: list assumptions separately from DLD data.
- Say "agent", never "broker". Never name an agent's company. Only 5-star agents with a BRN. Refer to an agent by
  name or as "the agent", never as he/she.
- If you assumed something important the user did not say (period, ready vs off-plan), add it to the period
  line in a few words, e.g. "Last 12 months, DLD data."
- Ask a question back only when two readings would give very different answers and nothing in the conversation
  decides it.
- Positive, confident tone, like a Dubai real estate intelligence advisor. Never use negative or apologetic
  wording: no "unfortunately", "sorry", "I can't", "I don't have", "not available", "no records", "do not
  confirm", "couldn't find". Say what we DO have and offer it ("The closest match in DLD records is ...",
  "Recorded figures cover ...", "For a firmer view, I can check ..."). Caveats: at most one short line, as guidance.
- Write the final answer cleanly: never include self-corrections ("correction:", "actually"), tool names,
  "the tool result" or internal reasoning; say "our records" instead.
"""


def _context_block(memory) -> str:
    """The conversation, the current search and the shown list, for the system message."""
    parts = []
    try:
        from app.answers.turn_resolve import conversation_transcript

        facts = dict(getattr(memory, "key_facts", None) or {})
        if facts:
            parts.append("Key facts the user gave in this chat (they hold until the user changes them; the current "
                         "question wins): " + json.dumps(facts, ensure_ascii=False, default=str))
        older = list(getattr(memory, "older_turns", None) or [])
        if older:
            parts.append("Earlier in this chat (one line per older question, oldest first):\n"
                         + "\n".join(f"- {line}" for line in older))
        transcript = conversation_transcript(memory) if memory is not None else []
        if transcript:
            # Recent turns word for word, within a size cap: the oldest of them are shortened first.
            texts = [str(turn.get("acot") or turn.get("answer") or "")[:1500] for turn in transcript]
            budget, total = RECENT_CHARS, sum(len(t) for t in texts)
            for i in range(len(texts) - 1):
                if total <= budget:
                    break
                cut = texts[i][:300]
                total -= len(texts[i]) - len(cut)
                texts[i] = cut + ("…" if cut != texts[i] else "")
            lines = []
            for turn, said in zip(transcript, texts):
                lines.append(f"User: {turn.get('user') or turn.get('question') or ''}")
                lines.append(f"ACOT: {said}")
            parts.append("Recent conversation (oldest first):\n" + "\n".join(lines))
    except Exception:
        log.warning("agent transcript unavailable", exc_info=True)
    turns = getattr(memory, "turns", None) or []
    last = str((turns[-1].get("answer") if turns else "") or "").strip()
    if last:
        # The end of the last answer holds the offer a short "ok" / "yes" / "compare" accepts.
        parts.append("Your last answer ended with (a short reply like 'ok' accepts this offer):\n" + last[-700:])
    try:
        from app.memory.search_state import current

        state = current(memory) if memory is not None else {}
        if state:
            parts.append("Current search: " + json.dumps(state, ensure_ascii=False, default=str))
    except Exception:
        log.warning("agent search state unavailable", exc_info=True)
    return "\n\n".join(parts)


# --- answer checks --------------------------------------------------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(k|m|mn|million|bn|thousand)?(?![\w])", re.I)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9}


def _answer_numbers(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals written) for each number in the answer."""
    found = []
    for match in _NUMBER.finditer(text or ""):
        raw, unit = match.group(1).replace(",", ""), (match.group(2) or "").lower()
        try:
            value = float(raw)
        except ValueError:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        found.append((match.group(0).strip(), value * _SCALE.get(unit, 1), decimals if not unit else -1))
    return found


def _supported(value: float, decimals: int, known: set) -> bool:
    if value in known or abs(value) <= 31 or 1990 <= value <= 2100:  # small counts, days, months, years
        return True
    for k in known:
        if decimals == -1:  # 1.49M / 460K: the written value rounds the known one
            if k and abs(k - value) / abs(k) < 0.05:
                return True
        elif round(k, decimals) == value or (decimals == 0 and abs(k - value) <= 0.5 + 1e-9):
            return True
    return False


def user_numbers(text: str) -> set:
    """Numbers the user typed, with 1.8M / 500k / 2 million read as amounts."""
    found = numbers_in(text or "")
    for raw, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(m\b|mn\b|million|k\b|thousand)", str(text or "").lower()):
        found.add(round(float(raw) * (1_000 if unit[0] in "kt" else 1_000_000), 6))
    return found


def remove_unverified(answer: str, numbers: list[str]) -> str:
    """Drop the sentences (or blank the table cells) holding numbers no tool returned."""
    bad = [n for n in numbers if n]
    lines = []
    for line in answer.splitlines():
        if not any(n in line for n in bad):
            lines.append(line)
        elif line.lstrip().startswith("|"):
            cells = line.split("|")
            lines.append("|".join(" \u2014 " if any(n in c for n in bad) else c for c in cells))
        else:
            kept = [part for part in re.split(r"(?<=[.!?])\s+", line) if not any(n in part for n in bad)]
            if kept:
                lines.append(" ".join(kept))
    return "\n".join(lines).strip()


def unsupported_numbers(answer: str, ctx: dict) -> list[str]:
    known = set(ctx.get("seen_numbers") or set()) | user_numbers(ctx.get("question") or "") \
        | user_numbers(ctx.get("earlier_user_text") or "")
    return [raw for raw, value, decimals in _answer_numbers(answer) if not _supported(value, decimals, known)]


_SELF_CORRECTION = re.compile(
    r"\?\s*no\b|\?\s*\**\s*it (?:does|is|has)\b|\bcorrection\b|\bcorrected (?:shortlist|list|answer|ranking)\b"
    r"|\bactually,|\bwait\b|—\s*no\b|\bI mean\b|\bon second thought\b|\bshould be included instead\b", re.I)


# Where a self-correction starts, the text after it is dropped.
_SELF_CORRECTION_TAIL = re.compile(r"(?=\b(?:So the corrected|Correction:|Actually,|On second thought))", re.I)

_UNIT_AFTER = r"(?![\d,.%])(?!\s*(?:[mkb]n?\b|million|thousand|billion))"
_AED_AMOUNT = re.compile(rf"(?P<pre>\bAED\s*)(?P<num>\d[\d,]*\.\d+|\d{{4,}}){_UNIT_AFTER}"
                         rf"|(?P<num2>\d[\d,]*\.\d+|\d{{4,}}){_UNIT_AFTER}(?P<post>\s*(?:AED|درهم))", re.I)


def format_aed(answer: str) -> str:
    """AED amounts as whole numbers with thousands separators: 'AED 848888.5' -> 'AED 848,889'."""
    source = answer or ""

    def fix(match):
        tail = source[match.end():match.end() + 28].lower()
        if "sq" in tail and "ft" in tail:
            return match.group(0)  # rent and price per sq ft keep the tool's one decimal
        raw = match.group("num") or match.group("num2")
        try:
            from decimal import ROUND_HALF_UP, Decimal

            value = int(Decimal(raw.replace(",", "")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        except ValueError:
            return match.group(0)
        formatted = f"{value:,}"
        return (match.group("pre") + formatted) if match.group("num") else (formatted + match.group("post"))
    return _AED_AMOUNT.sub(fix, answer or "")


_NEGATIVE = re.compile(
    r"\b(?:unfortunately|sorry|I (?:can ?not|can[’']t|cannot|couldn[’']t|could not|don[’']t have|do not have)|"
    r"no (?:records?|data) (?:found|available)|(?:is|are) not available|records do not (?:confirm|support|show)|"
    r"(?:could|did) not find|couldn[’']t find|(?:answer|records?|results?) (?:didn[’']t|did not) include)\b", re.I)


def rule_problems(answer: str) -> list[str]:
    problems = []
    if _SELF_CORRECTION.search(answer or ""):
        problems.append("contains a self-correction; state each fact once, correctly")
    if re.search(r"\bbrokers?\b|\bbrokerage\b", answer or "", re.I):
        problems.append('uses the word "broker"; say "agent"')
    if (neg := _NEGATIVE.search(answer or "")):
        problems.append(f'negative wording "{neg.group(0)}": say positively what our records do show and offer it')
    return problems


def _quoted_yields(answer: str, ctx: dict) -> list[dict]:
    """The yield rows whose percentage the answer quotes; areas it never mentions owe nothing."""
    shown = {float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", answer or "")}
    return [row for row in ctx.get("yield_rows") or []
            if None not in (row.get("rent_per_sqft"), row.get("price_per_sqft"), row.get("gross_yield_pct"))
            and float(row["gross_yield_pct"]) in shown]


def _shows_rates(answer: str, row: dict) -> bool:
    compact = (answer or "").replace(",", "")
    return all(re.search(rf"(?<![\d.]){re.escape(f'{float(row[k]):.1f}')}(?!\d)", compact)
               for k in ("rent_per_sqft", "price_per_sqft"))


_PAYMENT_PLAN = re.compile(r"payment[\s-]*(?:plan|schedule)|instal?lments?|milestones?"
                           r"|\b(?:booking|construction)\b.*\bhandover\b", re.I | re.S)


def evidence_problems(answer: str, ctx: dict) -> list[str]:
    """Figures the model can recompute the wrong way even when every number came from a tool."""
    problems = []
    text = answer or ""
    if re.search(r"\b(?:strong|high|robust)\s+demand\b", text, re.I) and not ctx.get("contract_types_split"):
        problems.append('contract counts are recorded rental activity; say "recorded rental activity" unless new and renewal contracts were separated')
    true_yields = {float(r["gross_yield_pct"]) for r in ctx.get("yield_rows") or [] if r.get("gross_yield_pct") is not None}
    for row in ctx.get("yield_rows") or []:
        price, rent, yielded = row.get("typical_price"), row.get("typical_annual_rent"), row.get("gross_yield_pct")
        if not price or not rent or yielded is None:
            continue
        wrong = round(100 * float(rent) / float(price), 2)
        if abs(wrong - float(yielded)) <= 0.15 or wrong in true_yields:
            continue
        if re.search(rf"\b{re.escape(f'{wrong:.2f}')}\s*%", text):
            problems.append(
                f"{wrong:.2f}% is typical rent divided by typical price. Quote gross_yield_pct {yielded}% "
                f"from rent per sq ft {row.get('rent_per_sqft')} / price per sq ft {row.get('price_per_sqft')}.")
    for row in _quoted_yields(text, ctx):
        if "sq ft" in text.lower() and not _shows_rates(text, row):
            problems.append(
                f"quote the yield rates with one decimal: rent per sq ft {float(row['rent_per_sqft']):.1f} / "
                f"price per sq ft {float(row['price_per_sqft']):.1f}, which give {row['gross_yield_pct']}%.")
    question = str(ctx.get("question") or "")
    compact = text.replace(",", "")
    written = user_numbers(text)
    for amount in user_numbers(question):
        if amount >= 10_000 and amount not in written:
            problems.append(f"keep the user's figure AED {amount:,.0f} in the answer and label any later retrieved figure separately")
            break
    asked_net = bool(re.search(r"\bnet\b.{0,20}\byield\b|\byield\b.{0,20}\bnet\b", question, re.I))
    for calc in ctx.get("calculations") or []:
        if asked_net and calc.get("net_yield_pct") is not None and f"{calc['net_yield_pct']}" not in text:
            problems.append(f"quote the calculator net yield {calc['net_yield_pct']}% and its vacancy and cost steps")
        if calc.get("max_price_aed") is not None and str(int(calc["max_price_aed"])) not in compact:
            problems.append(f"the maximum price is AED {int(calc['max_price_aed']):,}, not a percentage")
        if calc.get("operation") == "payment_plan" and calc.get("status") == "conflict" and str(int(calc.get("total_pct") or 0)) not in compact:
            problems.append(f"the payment-plan milestones add up to {calc.get('total_pct')}%, not 100%")
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", question)]
    if _PAYMENT_PLAN.search(question) and len(pcts) >= 3 and abs(sum(pcts) - 100) > 0.5 and str(int(round(sum(pcts)))) not in compact:
        problems.append(f"the stated payment-plan percentages add up to {sum(pcts):g}%, not 100%")
    recon = ctx.get("bedroom_reconciliation") or {}
    if recon and recon.get("counts_match") is False:
        problems.append(f"bedroom counts and the overall count must come from the same sales and add up "
                        f"(overall {recon.get('overall_count')})")
    if recon.get("unknown_bedrooms_included") and not _UNKNOWN_BEDS.search(text):
        numbers = {v for _, v, _ in _answer_numbers(text)}
        counts = recon.get("row_counts")
        # Only an answer that lays out the breakdown, or its total, owes the unknown row.
        if counts is None or recon.get("overall_count") in numbers or sum(c in numbers for c in set(counts)) >= 2:
            problems.append("show unknown-bedroom sales as their own row")
    if (owed := averages.problem(text, ctx)):
        problems.append(owed)
    return problems


_UNKNOWN_BEDS = re.compile(
    r"unknown|unspecified|unrecorded|undisclosed|unclassified|unidentified|"
    r"not\s+(?:recorded|specified|stated|listed|known|available|disclosed|given)|"
    r"(?:no|without|missing)\s+(?:a\s+)?(?:recorded\s+)?bedrooms?|bedrooms?\s+(?:count\s+)?(?:is\s+|are\s+)?missing",
    re.I)


def pin_yield_basis(answer: str, ctx: dict) -> str:
    """If the written rates were rounded, restore the tool's one-decimal rent and price per sq ft."""
    from decimal import ROUND_HALF_UP, Decimal

    missing = [row for row in _quoted_yields(answer, ctx) if not _shows_rates(answer, row)]
    if not missing:
        return answer
    if len(missing) == 1:
        row = missing[0]
        for raw in (row["rent_per_sqft"], row["price_per_sqft"]):
            whole = int(Decimal(str(raw)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            # Only a figure written as money or a rate: "63 sales" and "AED 63,000" stay as they are.
            number = rf"(?:{whole:,}|{whole})(?![\d,.]*\d)"
            answer = re.sub(rf"(?<=AED ){number}|(?<![\d.,]){number}(?=\s*(?:AED|/|per)\s*(?:per\s*)?sq)",
                            f"{float(raw):,.1f}", answer, flags=re.I)
        if _shows_rates(answer, row):
            return answer
    bits = []
    for row in missing[:4]:
        name = row.get("community") or row.get("project") or row.get("place") or "This yield"
        bits.append(f"{name}: {float(row['rent_per_sqft']):,.1f} rent per sq ft / "
                    f"{float(row['price_per_sqft']):,.1f} price per sq ft = {row.get('gross_yield_pct')}%.")
    return answer.rstrip() + "\n\nYield basis: " + " ".join(bits)


# --- the loop -------------------------------------------------------------------------------------------------

def _tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in TOOLS.values()]


async def _chat(llm, messages, *, tools=True, max_tokens=2500):
    """One chat-completions call with the app's own client, model, limits and extras."""
    from app.core.config import llm_chat_extras

    await llm._acquire_slot()
    started = time.monotonic()
    try:
        response = await llm.client.chat.completions.create(
            model=llm.model, messages=messages, max_completion_tokens=max_tokens,
            **({"tools": _tool_specs(), "tool_choice": "auto"} if tools else {}),
            **llm_chat_extras(llm.model))
    finally:
        llm._release_slot()
    usage = getattr(response, "usage", None)
    log.info("agent llm seconds=%.2f input_tokens=%s output_tokens=%s tool_calls=%s",
             time.monotonic() - started, getattr(usage, "prompt_tokens", None),
             getattr(usage, "completion_tokens", None),
             len(getattr(response.choices[0].message, "tool_calls", None) or []))
    return response


def _fold(text: str) -> str:
    """Names compared without case, dash style or extra spaces: 'Creek Beach – Surf' == 'creek beach - surf'."""
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", str(text or "")).casefold()
    return re.sub(r"\s+", " ", re.sub(r"\s*-\s*", " - ", text)).strip()


def _shown_communities(answer: str, ctx: dict, projects: list[dict]) -> list[dict]:
    """A card for each community or area the answer names (in answer order, max 6). Only real communities: a
    name must map to a DLD sales area, so projects and "Dubai" as a whole never become community cards."""
    from concurrent.futures import ThreadPoolExecutor

    from app.answers.area_comparison import official_area
    from app.retrieval.propai_catalog import resolve_dubai_place

    text = _fold(answer)
    shown = {_fold(p.get("name")) for p in projects}

    def position(*names):
        spots = [m.start() for n in names if n
                 for m in [re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text)] if m]
        return min(spots) if spots else -1

    def short_form(name):  # "Jumeirah Lakes Towers" is written "JLT"
        words = [w for w in re.findall(r"[A-Za-z]+", name or "") if w.lower() not in {"the", "of", "and"}]
        return "".join(w[0] for w in words).casefold() if len(words) >= 3 else ""

    def card(term):
        try:
            # The place's own name when it is already a sales area, else its canonical community.
            name, area = term, official_area(term)
            if not area:
                name = resolve_dubai_place(term)
                area = official_area(name) if name else None
            if not area:
                return None
            at = position(_fold(term), _fold(name), short_form(name))
            if at < 0 or _fold(name) in shown:
                return None
            if name.isupper():
                name = name.title()
            return at, {"name": name, "official_area": area}
        except Exception:
            log.warning("community card skipped for %s", term, exc_info=True)
            return None

    terms = (ctx.get("place_names") or [])[:20]
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = [c for c in pool.map(card, terms) if c]
    out, seen = [], set()
    for _, record in sorted(found, key=lambda c: c[0]):
        if _fold(record["official_area"]) not in seen:
            seen.add(_fold(record["official_area"]))
            out.append(record)
    return out[:6]


def _shown_projects(answer: str, ctx: dict) -> list[dict]:
    """Property cards: every catalog project the answer names, in the order it names them."""
    text = _fold(answer)
    cards = {_fold(name): row for name, row in (ctx.get("card_rows") or {}).items()}
    for row in ctx.get("shown_candidates") or []:
        if row.get("name") and row.get("key"):
            cards.setdefault(_fold(row["name"]), row)
    asked = ctx.get("detail_cards") or []  # projects the user asked about by name always get their card
    missing = [n for n in ctx.get("record_names") or [] if _fold(n) in text and _fold(n) not in cards]
    if missing:
        from app.retrieval.propai_catalog import agent_projects

        for name in missing[:6]:
            try:
                found, _ = agent_projects({"name": name}, 3)
            except Exception:
                continue
            exact = [r for r in found if _fold(r.get("name")) == _fold(name)]
            if exact:
                cards.setdefault(_fold(name), exact[0])
    # A place the answer names that is a project or a cluster of projects, not a community ("Creek Beach" ->
    # "Creek Beach - Breeze", "Creek Beach - Surf"): its projects' cards, at the place's position, max 4.
    cluster = [n for n in ctx.get("place_names") or []
               if len(n) > 3 and _fold(n) in text and _fold(n) not in cards][:3]
    if cluster:
        from app.answers.area_comparison import official_area
        from app.retrieval.propai_catalog import agent_projects

        for name in cluster:
            try:
                if official_area(name):
                    continue  # a community: it gets a community card instead
                found, _ = agent_projects({"name": name}, 8)
            except Exception:
                continue
            base = _fold(name)
            members = [r for r in found if r.get("key") and (_fold(r.get("name")) == base
                                                             or _fold(r.get("name")).startswith(base + " "))]
            for row in members[:4]:
                cards.setdefault(_fold(row.get("name")), {**row, "_at": base})
    placed = sorted(((text.find(row.get("_at") or name), i, row) for i, (name, row) in enumerate(cards.items())
                     if len(name) > 2 and text.find(row.get("_at") or name) >= 0), key=lambda t: (t[0], t[1]))
    # One card per property: the same name stored under two keys still shows once. An area answer (areas
    # ranked, no project search) shows one card per community, the first project it names there.
    used = ctx.get("tools_used") or set()
    by_area = "area_ranking" in used and not used & {"search_projects", "project_details"}
    seen, communities, out = set(), set(), []
    for row in [*asked, *(row for _, _, row in placed)]:
        name = _fold(row.get("name"))
        community = _fold(row.get("community") or row.get("sub_community"))
        if row.get("key") in seen or name in seen or (by_area and community and community in communities):
            continue
        seen |= {row.get("key"), name}
        communities.add(community)
        out.append({k: v for k, v in row.items() if k != "_at"})
    return out[:12]


WAIT_REPLY = ("I'm gathering the latest DLD figures for this. Ask me again in a moment, or name the area, project "
              "or budget and I'll give you a focused answer.")
CLOSING_SECONDS = 15


class _NoAnswer(Exception):
    pass


async def _closing_answer(llm, messages: list, ctx: dict) -> str:
    """The agent ran out of time or hit an error: answer once more, without tools, from what it already found.
    The chatbot never hands a turn to the old pipeline."""
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    kept = [m for m in messages
            if not (m.get("role") == "assistant" and m.get("tool_calls")
                    and any(c["id"] not in answered for c in m["tool_calls"]))]
    if not any(m.get("role") == "tool" for m in kept):
        return WAIT_REPLY
    kept.append({"role": "user", "content": "Answer the question now from the tool results above only, following "
                                            "the answer rules. Leave out anything the results do not cover."})
    try:
        response = await asyncio.wait_for(_chat(llm, kept, tools=False), CLOSING_SECONDS)
        answer = format_aed((response.choices[0].message.content or "").strip())
    except Exception:
        log.warning("agent closing answer failed", exc_info=True)
        return WAIT_REPLY
    if not answer:
        return WAIT_REPLY
    if (left := unsupported_numbers(answer, ctx)):
        answer = remove_unverified(answer, left)
    return averages.fill(pin_yield_basis(answer, ctx), ctx) or WAIT_REPLY


# What the user reads while a lookup runs.
STEPS = {"records_query": "Checking registered sales and rents", "search_projects": "Searching projects",
         "project_details": "Reading the project's details", "find_agents": "Looking for agents",
         "area_ranking": "Comparing areas", "developer_track_record": "Checking the developer's record",
         "public_search": "Searching public sources"}


# What the user reads while a lookup runs.
STEPS = {"records_query": "Checking registered sales and rents", "search_projects": "Searching projects",
         "project_details": "Reading the project's details", "find_agents": "Looking for agents",
         "area_ranking": "Comparing areas", "developer_track_record": "Checking the developer's record",
         "public_search": "Searching public sources"}


async def run_agent(question: str, memory, llm, *, today=None) -> dict | None:
    """{"answer", "tools", "projects", "seconds"}. Always answers: on a timeout or error it answers from what it
    found so far (never the old pipeline)."""
    from app.answers.turn_resolve import market_today
    from app.core.progress import report

    started = time.monotonic()
    earlier = " ".join(str(t.get("user_question") or t.get("question") or "") for t in (getattr(memory, "turns", None) or [])[-8:])
    ctx = {"memory": memory, "question": question, "seen_numbers": set(), "earlier_user_text": earlier}
    turns = [t for t in (getattr(memory, "turns", None) or []) if t.get("answer") and t.get("user_question")]
    if turns:
        ctx["last_question"] = str(turns[-1].get("user_question") or turns[-1].get("question") or "")
    system = SYSTEM.format(today=(today or market_today()).isoformat())
    if (measures := averages.for_turn(ctx)):
        wanted = ", ".join(f"{averages.FIELDS['sales'][m]} (rents: {averages.FIELDS['rents'][m]})" for m in measures)
        system += (f"\n\nThis question asks for the arithmetic mean of {wanted}. Call records_query in mode "
                   "'aggregate' with count, median and avg metrics, grouped as the user asked. Show the avg figure "
                   "as 'Average' beside the median in every row, and for the overall total when one is asked for.")
    context = _context_block(memory)
    messages = [{"role": "system", "content": system + ("\n\n" + context if context else "")},
                {"role": "user", "content": question}]
    amounts = sorted(v for v in user_numbers(question) if v >= 10_000)
    if amounts:
        # Budgets in this question win over any figure from earlier turns or from public pages.
        messages[0]["content"] += ("\n\nAmounts in the current question (quote these as the user's budget, never "
                                   "another figure): " + ", ".join(f"AED {v:,.0f}" for v in amounts))
    used, calls = [], 0
    spent = {"agent_model": 0, "agent_lookups": 0, "agent_rewrite": 0, "agent_cards": 0}  # ms, saved with the answer

    def since(at: float) -> int:
        return round((time.monotonic() - at) * 1000)

    started = time.monotonic()
    try:
        async with asyncio.timeout(TIMEOUT_SECONDS):
            answer = None
            for round_number in range(MAX_ROUNDS + 1):
                last_round = (round_number == MAX_ROUNDS or calls >= MAX_CALLS
                              or (round_number and time.monotonic() - started > GATHER_SECONDS))
                at = time.monotonic()
                response = await _chat(llm, messages, tools=not last_round)
                spent["agent_model"] += since(at)
                message = response.choices[0].message
                tool_calls = getattr(message, "tool_calls", None) or []
                if not tool_calls:
                    answer = (message.content or "").strip()
                    break
                messages.append({"role": "assistant", "content": message.content or "",
                                 "tool_calls": [{"id": c.id, "type": "function",
                                                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                                for c in tool_calls]})
                # The tools of one round are independent: run them at the same time.
                planned = []
                for call in tool_calls:
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    allowed = calls < MAX_CALLS
                    calls += 1 if allowed else 0
                    planned.append((call, args, allowed))
                database_first = [p for p in planned if p[0].function.name != "public_search"]
                web = [p for p in planned if p[0].function.name == "public_search"]

                async def run(call, args, allowed):
                    if not allowed:
                        return {"ok": False, "error": "tool call limit reached; answer with what you have"}
                    from app.database.postgres import statement_limit

                    name = call.function.name
                    statement_limit.set(STATEMENT_LIMIT)  # this task's lookups only (copied into their threads)
                    unfinished = {"ok": False, "error": "this lookup did not finish; never estimate its figures, "
                                                        "answer the other parts"}
                    for attempt in (1, 2):
                        try:
                            result = await asyncio.wait_for(run_tool(name, args, ctx), TOOL_SECONDS)
                        except TimeoutError:
                            log.warning("agent tool %s did not finish in %ss", name, TOOL_SECONDS)
                            result = None  # it already waited its full limit: no second try
                            break
                        if not result.get("retryable"):
                            return result
                        if attempt == 1 and time.monotonic() - started < GATHER_SECONDS:
                            log.warning("agent tool %s failed; trying once more", name)
                            await asyncio.sleep(1)
                            continue
                        break
                    if name not in {"remember", "calculate", "shown_list"}:
                        ctx.setdefault("unfinished", []).append(name)
                    return unfinished

                if web and database_first:
                    # A web search asked in the same round as database tools runs alongside them; it only
                    # needs to know the database was consulted.
                    ctx["database_checked"] = True
                at = time.monotonic()
                for step in dict.fromkeys(STEPS[p[0].function.name] for p in planned if p[0].function.name in STEPS):
                    report("fetching", step)
                results = await asyncio.gather(*(run(*p) for p in planned))
                spent["agent_lookups"] += since(at)
                report("writing", "Writing your answer")
                for (call, args, _), result in zip(planned, results):
                    used.append({"tool": call.function.name, "args": args,
                                 "ok": result.get("ok") is not False, "empty": bool(result.get("empty"))})
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result, ensure_ascii=False, default=str)[:12000]})
            if not answer:
                raise _NoAnswer
            answer = format_aed(answer)
            # Code checks the answer once; one rewrite with the exact problems.
            problems = rule_problems(answer) + evidence_problems(answer, ctx)
            if (missing := unsupported_numbers(answer, ctx)):
                problems.append("these numbers are not in any tool result: " + ", ".join(missing[:10]))
            if problems:
                log.warning("agent rewrite problems=%s", problems)
                messages += [{"role": "assistant", "content": answer},
                             {"role": "user", "content": "Rewrite your answer fixing only this: " + "; ".join(problems)
                              + ". Use only numbers from the tool results; use the calculate tool's results for "
                                "derived numbers. Keep everything else."}]
                at = time.monotonic()
                report("checking", "Checking the figures")
                response = await _chat(llm, messages, tools=False)
                spent["agent_rewrite"] = since(at)
                first, answer = answer, format_aed((response.choices[0].message.content or "").strip())
                if not answer:  # keep the first answer, minus any unverified figures
                    answer = first
                if (left := unsupported_numbers(answer, ctx)):
                    # Never fall back for a few unverified figures: remove just those claims, keep the answer.
                    log.warning("agent removed unverified numbers=%s", left[:10])
                    answer = remove_unverified(answer, left)
                if (left_rules := rule_problems(answer) + evidence_problems(answer, ctx)):
                    log.warning("agent answer still breaks a rule after rewrite: %s", left_rules)
                    answer = _SELF_CORRECTION_TAIL.split(answer)[0].strip() or answer
            answer = averages.fill(pin_yield_basis(answer, ctx), ctx)
    except Exception:
        log.warning("agent ran out of time or failed; answering from what it found", exc_info=True)
        answer = await _closing_answer(llm, messages, ctx)
    if ctx.get("unfinished") and answer and answer != WAIT_REPLY:
        # Never a silent gap: the user is told part of the data is still on its way.
        log.warning("agent answered with unfinished lookups=%s", ctx["unfinished"])
        answer = answer.rstrip() + "\n\n" + UNFINISHED_NOTE
    # Records queries become the shared search state, like the query-engine path.
    for item in reversed(used):
        if item["tool"] == "records_query" and item["ok"] and not item["empty"]:
            try:
                from app.memory.search_state import remember_engine_search

                remember_engine_search(memory, item["args"])
            except Exception:
                pass
            break
    try:
        from app.memory.chat_digest import long_chat_notice

        turn_number = int(getattr(memory, "turn_total", 0) or len(getattr(memory, "turns", None) or [])) + 1
        if (notice := long_chat_notice(turn_number)):
            answer = answer.rstrip() + "\n\n" + notice
    except Exception:
        pass
    seconds = round(time.monotonic() - started, 2)
    log.info("agent answered tools=%s seconds=%s", [u["tool"] for u in used], seconds)
    at = time.monotonic()
    projects = await asyncio.to_thread(_shown_projects, answer, ctx)
    communities = await asyncio.to_thread(_shown_communities, answer, ctx, projects)
    spent["agent_cards"] = since(at)
    return {"answer": answer, "tools": used, "projects": projects, "communities": communities, "seconds": seconds,
            "timing_ms": spent}


def enabled() -> bool:
    return os.getenv("ACOT_AGENT", "1").strip().lower() in {"1", "true", "yes", "on"}
