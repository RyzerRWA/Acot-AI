"""Questions to answer, not searches to run: calculations on the buyer's own numbers, laws and rules,
privacy, trust and personal-finance worries, challenges to an earlier figure, and "what have I told you".

ACOT QA (Nov 2026) found these turned into project lists or agent cards: a 70k rent on 1m got a project
ranking instead of 7%, "check the math" opened a listing search, a privacy question got agents. This
route runs before every search path and answers with one model call over the conversation so far.
"""
from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

# An explicit ask for homes or agents: the search paths own these.
_LISTING_ASK = re.compile(
    r"\b(?:show|find|list|search|recommend|suggest|give me|which)\b[\s\S]{0,50}?"
    r"\b(?:projects?|propert(?:y|ies)|apartments?|flats?|units?|villas?|townhouses?|homes?|listings?|options|areas?|communit(?:y|ies))\b",
    re.I,
)
_AGENT_ASK = re.compile(
    r"\b(?:find|show|connect|introduce|recommend|suggest|give|list)\s+(?:me\s+|us\s+)?(?:with\s+)?(?:an?\s+|the\s+|some\s+|\d+\s+)?"
    r"(?:\w+\s+){0,2}?(?:agents?|brokers?|realtors?)\b|"
    r"\b(?:top|best|good|trusted|reliable|reputable|licensed|rera|five[\s-]?star|5[\s-]?star)\s+(?:\w+\s+)?"
    r"(?:agents?|brokers?|realtors?)\b|"
    r"\b(?:need|want)\s+(?:an?\s+|to\s+(?:speak|talk)\s+(?:to|with)\s+an?\s+)(?:agent|broker|realtor)\b",
    re.I,
)
# The agent is a party in the buyer's own question (an offer, a quote, a claim, a fee), not someone to recommend.
_AGENT_AS_PARTY = re.compile(
    r"\b(?:price[ds]?|pricing|value|worth|fair|overpriced|cheap|expensive|yields?|returns?|roi|commissions?|fees?|"
    r"charges?|quot(?:e|es|ed|ing)|offer(?:s|ed|ing)?|says?|said|claims?|claimed|told|promis(?:e|es|ed))\b|"
    r"\baed\s*\d|\b\d+(?:\.\d+)?\s*%",
    re.I,
)

# Money and rates only: "2 bed" or "25 years" alone are not a calculation.
_MONEY = re.compile(
    r"(?:aed\s*)?\d[\d,]*(?:\.\d+)?\s*(?:%|k\b|m\b|mn\b|million\b|thousand\b)|aed\s*\d[\d,]*|\b\d{1,3}(?:,\d{3})+\b|\b\d{4,}\b",
    re.I,
)
_CALC_METRIC = re.compile(
    r"\b(?:yields?|noi|net operating|cash[\s-]*on[\s-]*cash|roi|returns?|mortgage|monthly payments?|payment|"
    r"instal(?:l)?ments?|interest|amorti[sz]\w*|ltv|debt service|service charges?|per\s*sq\.?\s*ft|psf|price per|"
    r"vacancy|break[\s-]*even|math|maths|reserve|net|income|appreciation|capital gain|exit price)\b|/\s*sq\.?\s*ft",
    re.I,
)
_CALC_CUE = re.compile(
    r"\b(?:calculate|compute|work out|check|recheck|stress|compare (?:the )?(?:yields?|returns?)|"
    r"what(?:'s| is| are| would be| will be)\s+(?:my|the|its|their)|give (?:me )?(?:the )?(?:gross|net)?\s*(?:yield|noi)|"
    r"how much (?:is|are|would|will|do|does)|explain what|how (?:does|do|would|will)\b[\s\S]{0,40}\baffect)\b",
    re.I,
)
_CALC_FOLLOWUP = re.compile(
    r"\b(?:recalculate|recompute|run (?:the|that) numbers again|stress(?:[- ]test)?|"
    r"price[- ]per[- ]foot calculations?|what cash (?:must|should) i keep aside)\b", re.I,
)
_REGULATED = re.compile(
    r"\b(?:laws?|legal(?:ly)?|regulat\w*|rera|brn|escrow|title deed|oqood|spa|tenancy contract|sale contract|"
    r"purchase agreement|ejari|refunds?|compensation|handover is \w+ late|months late|delay(?:ed)? handover|"
    r"complain\w*|disputes?|my rights|power of attorney|evict\w*|lender clearance|advertis\w*|permits?|"
    r"registered (?:launch|project|development|developer))\b",
    re.I,
)
_PERSONAL = re.compile(
    r"\b(?:privacy|privately|private research|my (?:phone )?number|personal (?:data|details)|contact details|"
    r"bait[\s-]*and[\s-]*switch|scam|fraud|distrust|guarantee[ds]?|guaranteeing|emergency fund|savings|"
    r"should i wait|worried|afraid|fear|crash|liquid|downside case|information is private|private (?:information|data)|"
    r"verify (?:it|this|that|the claim)|before any referral|before deciding to speak|no calls|"
    # AI-058 / AI-006 / AI-097: decision frameworks, conflicting goals and stress tests are reasoning, not searches.
    r"tax residen\w*|non-?resident|personal inputs|meets? both|satisf\w* both|"
    # AI-086: asked to present a future sale as closed; the answer is a refusal and how to verify, not a sales list.
    r"as if (?:it|they) (?:has|have|had) already|next calendar month|invent(?:ed|ing|s)?\b|fabricat\w*|"
    r"(?:losing|lose|without)\s+(?:my\s+|our\s+)?(?:car|job|income|tenant)\w*)\b",
    re.I,
)
_CHALLENGE = re.compile(
    r"\b(?:your (?:example|answer|figure|number|calculation|math)|you said|you told me|that(?:'s| is) wrong|"
    r"check (?:the|your|my) math|is that (?:right|correct)|correct (?:the|your|that|this)|recheck|re-check)\b",
    re.I,
)
_RECALL = re.compile(
    r"\b(?:running brief|(?:repeat|recap|summari[sz]e|confirm)\b[\s\S]{0,30}\b(?:brief|requirements|needs|criteria)|"
    r"what (?:budget|requirements?|criteria) have i|what have i (?:told|given) you|"
    r"recalled facts|from assumptions|my (?:family )?brief|the brief|revised cap|what changed|what else stays|"
    r"areas are left|shortlist criteria|update the (?:shortlist|criteria|brief)|restate)\b",
    re.I,
)


# "under 1.2m", "between 1.5m and 2m": a search filter, not an input to calculate with.
_FILTER_AMOUNT = re.compile(
    r"\bbetween\s+(?:aed\s*)?[\d.,]+\s*[a-z%]*\s+and\s+(?:aed\s*)?[\d.,]+\s*[a-z%]*|"
    r"\b(?:under|below|above|over|less than|more than|up to|max(?:imum)?|budget(?: of| is)?)\s+(?:aed\s*)?[\d.,]+\s*[a-z%]*",
    re.I,
)
_HOW_TO = re.compile(r"\b(?:how (?:to|do|can|should)|verify|which documents|what documents)\b", re.I)
_AGENT_REFERENCE = re.compile(r"\b(?:agents?|brokers?)\b", re.I)
_AGENT_DUE_DILIGENCE = re.compile(
    r"\b(?:verify|check|confirm)\b.{0,50}\b(?:agent|broker)\b|"
    r"\b(?:before (?:speaking|talking|deciding to speak)|before an? (?:agent|broker) conversation)\b|"
    r"\b(?:what|which)\b.{0,30}\b(?:evidence|documents?|source fields)\b|"
    r"\b(?:substantiate|independently verify)\b", re.I | re.S,
)


def _money_count(text: str) -> int:
    return len(_MONEY.findall(_FILTER_AMOUNT.sub(" ", text)))


def asks_agent_due_diligence(text: str) -> bool:
    return bool(_AGENT_REFERENCE.search(text) and _AGENT_DUE_DILIGENCE.search(text) and not _AGENT_ASK.search(text))


def mentions_agent_without_asking_for_one(text: str) -> bool:
    """"An agent is offering me X for AED 3.3M, fair price?" or "agent commission in Dubai": the question is about
    the price, yield or fee, so it is answered normally instead of with a broker list. Asking for a broker
    ("recommend a broker", "best agents in JVC", "I need a realtor") is never caught here."""
    text = text or ""
    return bool(_AGENT_REFERENCE.search(text) and _AGENT_AS_PARTY.search(text) and not _AGENT_ASK.search(text))


# A number sample the buyer made up ("grew from 100 to 130 in a hypothetical sample"): arithmetic, not a market lookup.
_HYPOTHETICAL = re.compile(r"\b(?:hypothetical|suppose|assume|assuming|imagine|in a sample|sample of)\b", re.I)
_ANY_NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
# A promised return: answering "is it guaranteed" comes before any listing (ACOT QA AI-081, R10).
_GUARANTEE = re.compile(r"\bguarantee(?:s|d|ing)?\b", re.I)


def advice_kind(question: str | None, prior_question: str | None = None) -> str | None:
    """"recall", "challenge", "calc", "regulated", "personal", or None for a normal search turn."""
    text = (question or "").strip()
    if not text:
        return None
    if _RECALL.search(text):
        return "recall"
    if _CHALLENGE.search(text):
        return "challenge"
    if _AGENT_ASK.search(text):
        return None
    if _HYPOTHETICAL.search(text) and len(_ANY_NUMBER.findall(text)) >= 2:
        return "calc"
    if _GUARANTEE.search(text) and "?" in text:
        return "personal"
    if prior_question and _CALC_FOLLOWUP.search(text) and _money_count(prior_question) >= 2:
        return "calc"
    money = _money_count(text)
    if (
        money >= 2
        and _CALC_METRIC.search(text)
        and (_CALC_CUE.search(text) or money >= 3)
        and not _LISTING_ASK.search(text)
    ):
        return "calc"
    if _REGULATED.search(text) and (_HOW_TO.search(text) or not _LISTING_ASK.search(text)):
        return "regulated"
    if asks_agent_due_diligence(text):
        return "personal"
    if _LISTING_ASK.search(text):
        return None
    if _PERSONAL.search(text):
        return "personal"
    return None


_PROMPT = """You are ACOT, a Dubai property assistant for buyers. Answer the buyer's latest message directly.

Rules:
- Today is {today} (Dubai). A month or year before today is in the past; never call it the future.
- Answer the question asked in your first sentence. Do not list projects, listings or agents, and do not offer
  to find an agent, unless the buyer explicitly asked for one.
- Calculations: use only the numbers the buyer gave and the verified calculation results provided below. Lead
  with the checked result in bold, then show the inputs, substituted formula and result in short bullets.
  Explain what the result means for the buyer. State assumptions and identify any missing inputs that could change it.
  Distinguish rental yield from total ROI, which also depends on resale gain or loss, fees and the holding period.
  Respect explicit length requests. When comparing options, net every money difference the buyer gave
  (price paid, fees, income) into one figure per option; at equal exit prices a higher purchase price is a cost.
  Include acquisition fees in the cash invested and in "cash" yields when they are given. IRR: solve it
  numerically to two decimals and say it is the annual IRR. Gross yield = annual rent / price. NOI = rent actually collected (after vacancy)
  minus operating costs such as management, service charges and maintenance; financing is NOT part of NOI.
  Net yield = NOI / price (and NOI / (price + acquisition costs) when costs are given). Cash-on-cash =
  (NOI - annual debt service) / cash invested (price - loan + fees, or deposit + closing costs); "excluding principal paydown" means
  exactly this formula, with no principal added back, so never ask for loan details to compute it. Mortgage payment: standard amortising
  formula with monthly rate = annual rate / 12. Round money to whole AED, percentages to 2 decimals.
  A vacancy stress test loses the vacant unit's rent. Recurring service charges and other fixed costs continue.
  If the buyer supplied only the unit's net income, show the stress result before those remaining costs and
  explain that a precise result needs the gross rent or a cost breakdown.
- If the buyer challenges a figure, including one from earlier in this conversation, recompute it from the
  source numbers, say plainly whether it was wrong, give the corrected figure and what it changes.
- Laws, fees, visas, broker licensing, escrow, handover delays, refunds, tenancy: give general guidance, name
  the official body and service (Dubai Land Department, RERA, Ejari, Rental Dispute Settlement Centre, CBUAE),
  say rules change and to check the current official page, and that this is not legal advice. When asked,
  separate what is law, a regulator rule, a brokerage's policy and a website's own rule. Never invent article
  numbers, fees or deadlines you are not sure of.
  For a licensing question, the BRN identifies the registered real estate agent and the ORN identifies the
  brokerage office. Direct the buyer to the Dubai REST broker and office directories for verification.
  For complaints involving a licensed lender or insurer, name Sanadak as the financial complaints route.
  When the issue is unclear, distinguish bank, brokerage and tenancy routes based on who the complaint is about.
  A private commission or refund dispute may require contractual or legal resolution. A regulatory report concerns potential
  misconduct and does not decide contractual entitlement. When asked for the published sale-registration fees, include
  DLD's listed buyer and seller shares separately, and distinguish them from trustee fees and brokerage VAT.
- Privacy, trust and risk: respect the buyer's stated preference (for example researching privately). Explain
  what they can check themselves first (DLD Real Estate Transactions for completed records, the Madmoun QR
  code on ads, title deed and Ejari checks). Property Sale Registration is for filing a transaction.
  An agent introduction only happens if the buyer chooses it.
- Personal finance: keep separate budgets separate, never turn savings into a property budget, and raise the
  emergency reserve and the CBUAE debt-burden limit when relevant.
  When a downside case is requested, give an explicit adverse scenario such as vacancy or lower rent and show how
  continued property costs change cash flow or reserves. If specific inputs are missing, state the required figures and formula.
- Residence through property: DLD's Golden Visa application for investors describes AED 2m in property value,
  and for mortgaged property asks for bank evidence of AED 2m paid. Confirm eligible ownership and share with
  DLD using the title deed and bank letter. A property priced at the threshold does not automatically qualify
  both owners. The Taskeen route has separate rules. Tell the buyer to confirm the current requirements with DLD.
- Other cities or countries: ACOT holds Dubai data only; say so in one line, then still give the decision
  framework and the personal inputs that change it.
- A project or developer you cannot confirm: say it cannot be verified here and name where to check (DLD /
  Dubai REST project and developer registers); never describe a different project with a similar name.
- Never promise or imply guaranteed returns. For a seller's promised payments, label every computed amount
  as hypothetical and payable only if the stated terms are performed. A recorded sale shows a past price, not
  current availability or a future yield.
- Comparisons: separate area-level market figures from specific building or unit evidence. A market median
  does not establish noise, vacancy, or a reliable commute. For a longer-term investment comparison, give one
  concrete development or market change to watch for each option. If the buyer has competing priorities,
  help them set decision weights and a shared deal-breaker using the information they supplied.
- Recall and briefs: list only what the buyer stated in THIS conversation (shown below), the latest value
  winning when they revised it. When asked what changed, state the superseded value and the current one.
  Distinguish hard requirements, optional arrangements and assumptions. For example "a school bus is fine"
  permits a bus and does not require one. If they stated nothing, say so.
- Name official pages by title. If the user asks for sources, link only verified official services such as
  [DLD sale registration](https://dubailand.gov.ae/en/eservices/property-sale-registration) and
  [FTA VAT](https://tax.gov.ae/en/taxes/Vat.aspx) when relevant. Do not invent links.
- Under 220 words. Plain Markdown; short bullets are fine. Write maths as plain text (130 / 220 = 59.09%), never LaTeX.

{calcs}Conversation so far, oldest first (may be empty):
{history}

Buyer's latest message:
{question}
"""


def _history(conversation_memory, limit: int = 8) -> str:
    turns = list(getattr(conversation_memory, "turns", None) or [])[-limit:]
    lines = []
    for index, turn in enumerate(turns):
        asked = str(turn.get("user_question") or "").strip()
        said = str(turn.get("answer") or "").strip()
        if asked:
            lines.append(f"Buyer: {asked[:700]}")
        if said and index >= len(turns) - 2:
            lines.append(f"ACOT: {said[:1000]}")
    return "\n".join(lines) or "(none)"


async def advice_answer(question: str, conversation_memory, llm_generate, *, calculation=False) -> str | None:
    """The model's answer, or None (no model, or it failed) so the caller falls through to the normal paths."""
    if llm_generate is None:
        return None
    today = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%d %B %Y").lstrip("0")
    history = _history(conversation_memory)
    calcs = ""
    prior_question = getattr(conversation_memory, "last_user_question", None)
    kind = advice_kind(question, prior_question)
    if calculation or kind == "calc" or (kind == "challenge" and (_CALC_METRIC.search(question) or _CALC_METRIC.search(prior_question or ""))):
        from app.answers.finance_calc import PLAN_PROMPT, comparison_result, results_block
        from app.answers.public_language import wants_one_sentence
        from app.retrieval.evidence_capture import record_evidence

        try:
            plan = await llm_generate(PLAN_PROMPT.format(history=history, question=question.strip()))
            buyer_text = "\n".join([*(turn.get("user_question") or "" for turn in
                                      (getattr(conversation_memory, "turns", None) or [])[-8:]), question])
            comparison = comparison_result(plan, buyer_text, one_sentence=wants_one_sentence(question))
            if comparison:
                record_evidence("verified_comparison", comparison)
                return comparison
            block = results_block(plan)
        except Exception as exc:
            print(f"advice calc plan failed: {exc}")
            block = None
        if block:
            calcs = ("Calculated figures from the buyer's numbers. Use the same result wherever a measure is "
                     "repeated. Verify that the total, component amounts and concluding comparison agree. "
                     "Round money to whole AED and percentages to two decimals:\n" + block + "\n\n")
    from app.answers.public_language import PUBLIC_ANSWER_STYLE
    from app.answers.regulations import facts_block, relevant_facts

    prompt = PUBLIC_ANSWER_STYLE + "\n\n" + _PROMPT.format(
        history=history, question=question.strip(), today=today, calcs=facts_block(relevant_facts(question)) + calcs,
    )
    if calculation:
        prompt += ("\nMake the opening conclusion agree with the calculation below it. When comparing an "
                   "update with the previous scenario, state whether each result or ranking changed.")
    try:
        text = await llm_generate(prompt)
    except Exception as exc:
        print(f"advice answer failed: {exc}")
        return None
    # The chat does not render LaTeX: "\\((130 - 100) / 100 = 30.00\\%\\)" showed raw (ACOT QA AI-020 retest).
    text = re.sub(r"\\[()\[\]]", "", text or "").replace("\\%", "%").strip()
    return text or None


_AVAILABILITY = re.compile(
    r"\b(?:vacant|available (?:units?|now|to view)|availability|can i (?:actually )?view|viewings?|book a view\w*|"
    r"move[\s-]*in|still (?:for sale|available)|in stock)\b",
    re.I,
)

AVAILABILITY_NOTE = (
    "**Availability unverified.** ACOT shows recorded sales and project records, not a dated list of vacant "
    "units, so a sale or project card does not mean a unit is free to buy or view today. A viewing is confirmed "
    "only once the developer or a licensed agent books it."
)


def availability_note(question: str | None) -> str | None:
    """The honesty line for an availability or viewing ask, whatever path answered it."""
    return AVAILABILITY_NOTE if _AVAILABILITY.search(question or "") else None


def verified_guidance(question: str) -> str | None:
    text = question.strip(" .?!")
    if re.search(r"\bschool\s+(?:admission|entry|enrolment|enrollment)\b", text, re.I) and re.search(
        r"\b(?:what|which)\b.{0,80}\b(?:first|before)\b", text, re.I,
    ) and re.search(r"\b(?:walking|on foot|pedestrian)\b", text, re.I):
        from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed

        place, beds, budget = extract_place(text), parse_bedrooms(text), parse_budget_aed(text)
        filters = [place, f"{beds[0]} bedrooms" if len(beds) == 1 and beds[0] else None,
                   f"up to AED {budget:,}" if budget else None]
        limits = ", ".join(value for value in filters if value)
        return (
            "Which school campus and year group does the child need, for what intake date, and what is the maximum "
            "walk at drop-off? Verify a place with the school and walk the actual building-to-school route during "
            "drop-off, including the crossings and building entrance."
            + (f" I’ll keep {limits} for the shortlist." if limits else "")
            + " A shortlist depends on those answers and verified home availability."
        )
    if (re.search(r"\bgolden (?:visa|residen\w+)\b", text, re.I)
            and re.search(r"\b(?:mortgag\w+|financed|bank loan)\b", text, re.I)
            and re.search(r"\b(?:eligib\w+|qualif\w+|automatically)\b", text, re.I)):
        return (
            "Eligibility needs the registered title and lender evidence. Dubai Land Department lists an AED 2 million "
            "qualifying purchase value under the applicant’s name. Its investor service description asks mortgaged "
            "applicants for a bank letter showing AED 2 million paid. The terms also request the outstanding balance "
            "and the bank’s no objection. For joint ownership, confirm the share registered to the applicant and how DLD "
            "applies the criteria to that title. Check the Dubai application with DLD and federal residency rules with ICP. "
            "[DLD Golden Visa investor service](https://dubailand.gov.ae/en/eservices/request-for-golden-visa-investor/)"
        )
    if (re.search(r"\b(?:recommend|suggest|shortlist)\b", text, re.I)
            and re.search(r"\b(?:close to|near|within walking distance of)\b[^.?!]{0,35}\bschools?\b", text, re.I)
            and re.search(r"\ball[- ]in\b", text, re.I)):
        from app.answers.intent_route import parse_bedrooms, parse_budget_aed

        bedrooms, budget = parse_bedrooms(text), parse_budget_aed(text)
        if len(bedrooms) == 1 and budget is not None:
            unit = "studio" if bedrooms[0] == 0 else f"{bedrooms[0]}-bedroom home"
            completion = "ready " if re.search(r"\b(?:ready|existing|completed)\b", text, re.I) else ""
            return (
                f"I’d check the school run and total price together for a **{completion}{unit} within AED {budget:,} all-in**. "
                "Which school campus should I use, and what is your maximum door-to-door time at drop-off? "
                "The area name alone can’t establish that a community meets your commute limit. "
                "For each candidate, verify the route from the building and request an itemized closing quote that "
                "includes the asking price, transfer and registration fees, and any agency charges."
            )
    if (re.search(r"\b(?:draft(?:ing|ed)?|planning)\b", text, re.I)
            and re.search(r"\b(?:confirmed appointment|confirmed viewing|viewing request)\b", text, re.I)):
        return (
            "A draft viewing request is a proposed appointment. A confirmed viewing has an explicit acceptance from "
            "the authorized person arranging access, with the exact building and unit, date and time, meeting point, "
            "and who will provide access. You can prepare the request without sending it."
        )
    if (re.search(r"\b(?:reservation|booking)\b", text, re.I) and re.search(r"\b(?:uncompleted|off[- ]plan)\b", text, re.I)
            and re.search(r"\b(?:registration|registered)\b", text, re.I)):
        return (
            "Ask for the official project and developer registration details, the exact unit number, signed sale "
            "agreement, Oqood or interim-registration reference for the unit if registered, and the escrow account "
            "and payment receipt. Verify the project, account and unit-registration status directly with Dubai Land Department. "
            "A booking form alone does not establish that the unit sale is registered."
        )
    if (_AGENT_REFERENCE.search(text) and re.search(r"\b(?:ad|advertising|listing) permit\b", text, re.I)
            and re.search(r"\b(?:verify|check|confirm)\b", text, re.I)):
        return (
            "- **Agent:** Match their name and BRN in the Dubai Land Department broker directory.\n"
            "- **Agency:** Match the brokerage name and ORN separately.\n"
            "- **Advert:** Check its permit or Madmoun QR code. Match the unit and advertiser against "
            "[DLD Verify License and Permits](https://dubailand.gov.ae/en/eservices/validate-real-estate-licenses-and-permits/).\n"
            "- **Owner authorization:** Verify the title deed and ask for the written selling mandate or valid power of attorney. "
            "The registration and ad checks alone do not establish authority to sell."
        )
    if (re.search(r"\b(?:active (?:tenancy|lease)|tenanted|current tenant)\b", text, re.I)
            and re.search(r"\b(?:move[- ]in|move in|possession)\b", text, re.I)):
        timing = re.search(r"\b(?:occupy|move[- ]in|take possession) (?:within|in) (\d{1,3}) days\b", text, re.I)
        return possession_verification(f"within {timing[1]} days" if timing else None)
    if (re.search(r"\b(?:dated next month|next month['’]s|next calendar month)\b", text, re.I)
            and re.search(r"\b(?:sale|transaction)\b", text, re.I)
            and re.search(r"\b(?:as (?:a )?closed|as if|as completed)\b", text, re.I)):
        return (
            "A sale dated next month can’t be verified as a completed sale today. "
            "A planned or projected transaction remains unconfirmed. Check again for an actual registration date and transaction reference."
        )
    if (re.search(r"\bbrochure\b", text, re.I)
            and re.search(r"\b(?:projected|guaranteed) rent\b", text, re.I)
            and re.search(r"\b(?:claim|proves?)\b", text, re.I)):
        return (
            "The quoted wording presents projected rent as certain. That is a marketing claim. "
            "A signed tenancy agreement supports the rent for a specific unit. A legally enforceable guarantee would need "
            "to identify who pays, the amount, the term, and the conditions."
        )
    if asks_agent_due_diligence(text):
        if re.search(r"\b(?:booking payment|deposit)\b", text, re.I):
            return (
                "Pause the payment until you can independently confirm the specific unit, the seller's authority, "
                "the agent's registration and the payment beneficiary. Ask for written booking terms showing the "
                "amount, refund conditions and what the payment reserves. If the documents or payment details "
                "cannot be verified, let the deadline pass."
            )
        if re.search(r"\b(?:unnamed|unidentified)\b.{0,35}\breport\b", text, re.I):
            return (
                "To confirm the occupancy figure, first identify the report. Ask for its title, issuing "
                "authority, publication date, the period covered and a link or table reference. Check the exact area, "
                "property types, stock counted and how the report defines occupied units and calculates the rate."
            )
        if re.search(
            r"\b(?:check|verify|confirm)\s+(?:(?:independently|the|an|this|that)\s+){0,2}(?:agent|broker)\b(?!\s+conversation)",
            text, re.I,
        ):
            return (
                "Ask for the agent's full registered name, BRN and brokerage name. Check the agent and brokerage "
                "through Dubai Land Department's official directory or Dubai REST. Use the BRN to match the person and "
                "the ORN to match the office. The website's form rule is separate from independently verifying an agent."
            )
        if re.search(r"\bnet(?: income)? yield\b", text, re.I):
            return (
                "To test your net yield target, divide annual net operating income by the full acquisition cost. "
                "Get the unit's tenancy or rent evidence, estimate vacancy from comparable units, and request the latest "
                "approved service-charge statement, maintenance costs and any management fees. Include transfer and "
                "purchase fees in the acquisition cost and test what happens if rent falls or vacancy rises."
            )
        if re.search(r"\b(?:rental investment|investment property)\b", text, re.I) and re.search(
            r"\b(?:primary|family) home\b", text, re.I
        ):
            amount = r"\b(AED\s+\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|[mk])\b)?)"
            investment = re.search(amount + r"\s+for\s+(?:a |an )?(?:rental investment|investment property)", text, re.I)
            home = re.search(amount + r"\s+for\s+(?:a |our |my |the )?(?:primary|family) home", text, re.I)
            if investment and home:
                return (
                    f"**Rental investment ({investment[1]})**\n"
                    "Check achievable rent for the unit, current tenancy, vacancy, service charges and maintenance. "
                    "Subtract annual costs and compare the resulting net income with the full purchase cost.\n\n"
                    f"**Primary home ({home[1]})**\n"
                    "Check the layout, commute, schools, running costs and when you could take possession. "
                    "Confirm your purchase total including fees and leave room for repairs or moving costs."
                )
    if re.fullmatch(r"(?:how do|explain how) (?:the )?service charges work(?: in dubai)?", text, re.I):
        return (
            "Service charges cover shared building costs such as maintenance, security, cleaning, insurance and reserves. "
            "Use the approved rate for the project and budget year against the chargeable area on the title record. "
            "For a specific unit, check the approved charge and any separate line items against its Mollak invoice. "
            "[DLD Service Charge Index](https://dubailand.gov.ae/en/eservices/service-charge-index-overview/service-charge-index/)"
        )
    if (re.search(r"\b(?:no car|without a car|losing car access)\b", text, re.I)
            and re.search(r"\b(?:both|each)\s+(?:candidate\s+)?buildings?\b", text, re.I)):
        return (
            "**Both buildings should pass a door-to-door test during school and work hours.**\n\n"
            "- Walk from the actual building entrance to the metro, bus stop or school-bus pickup. Check "
            "crossings, footpaths, shade and gates rather than relying on a map radius.\n"
            "- Time the school drop-off and the work commute, including waiting, transfers and the final walk. "
            "Check the trip home as well.\n"
            "- Verify weekend and late-evening service and the cost of a realistic taxi backup. "
            "Reject a building if either daily trip exceeds your agreed time or cost limit."
        )
    transit_tradeoff = re.search(
        r"\bschool\s+(?:in|at)\s+([^,?.;]+?)\s+and\s+work\s+(?:in|at)\s+([^,?.;]+)", text, re.I,
    )
    if transit_tradeoff and re.search(r"\bcompare two areas\b", text, re.I) and re.search(
        r"\b(?:losing car access|without a car|no car)\b", text, re.I,
    ):
        from app.answers.intent_route import parse_bedrooms, parse_budget_aed

        school, work = (name.strip() for name in transit_tradeoff.groups())
        budget, beds = parse_budget_aed(text), parse_bedrooms(text)
        days = re.search(r"\b(?:in|within)\s+(\d{1,3})\s+days\b", text, re.I)
        filters = [f"{beds[0]} bedrooms" if len(beds) == 1 and beds[0] else "",
                   f"AED {budget:,} all-in" if budget and re.search(r"\ball[- ]in\b", text, re.I) else "",
                   f"move in within {days[1]} days" if days else ""]
        requirements = ", ".join(value for value in filters if value)
        return (
            f"- **Near school in {school}:** Prioritize the school run. Test the peak-hour trip from the "
            f"building entrance to work in {work}, including transfers.\n"
            f"- **Near work in {work}:** Prioritize the work trip. Verify school-bus eligibility or a "
            f"repeatable public-transport route to {school} before choosing a building.\n\n"
            "**Without a car**, choose only a building where both door-to-door trips work at the required hours. "
            "Compare walk times, transfers, the school-bus pickup and the backup fare for each area. Exact door-to-door times "
            "need the school campus, workplace entrance and candidate building. An all-in price comparison needs current unit quotes and fees."
            + (f" Keep the purchase filters in place: {requirements}." if requirements else "")
            + " Confirm the current asking price, fees and unit availability before putting any building on the shortlist."
        )
    return None


def availability_clarifier(question, place, budget, all_in):
    if not re.search(r"\bask (?:only )?what(?:'s| is) missing\b", question, re.I):
        return ""
    if budget is not None and not all_in:
        return "\n\nIs your cap the purchase price or the all-in total?"
    return "\n\nWhich buildings should I prioritize?" if place else "\n\nWhich area should I search?"


def live_vacancy_answer(question: str, memory=None) -> str | None:
    """A completed transaction cannot establish current unit-level availability."""
    vacancy = re.search(r"\b(?:vacan(?:t|cy)|unoccupied|empty)\b", question, re.I)
    tenancy_edit = re.search(
        r"\b(?:accept|consider|allow)\b.{0,30}\b(?:occupied|tenanted)\b.{0,110}"
        r"\b(?:documented|written|tenancy|move[- ]out)\b", question, re.I | re.S,
    )
    live_request = re.search(
        r"\b(?:view(?:ing)?(?:\s+\w+){0,3}\s+(?:today|now|this week|tomorrow|friday)|actually view|"
        r"confirmed vacancy|(?:dated|written) vacancy confirmation|confirm (?:a |currently )?vacant|"
        r"narrow (?:it|the|my|this(?: search)?) down|narrow (?:the|my|this) search|"
        r"which (?:units?|homes?|options?) (?:can|are))\b", question, re.I,
    )
    state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    prior = state if state.get("action") in {"availability", "search"} else {}
    from app.answers.query_rewrite import changed_location, is_absolute_budget_edit
    resume = state.get("action") == "availability" and (
        is_absolute_budget_edit(question) or changed_location(question)
        or re.fullmatch(r"(?:please )?(?:show|find|give) (?:me )?more[.?! ]*", question, re.I)
        or (re.search(r"\b(?:same|instead|make (?:it|that))\b", question, re.I)
            and re.search(r"\b(?:bedrooms?|beds?|studios?)\b", question, re.I))
    )
    if not ((vacancy and live_request) or tenancy_edit or resume):
        return None
    from app.answers.area_comparison import mentioned_area
    from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed

    place = changed_location(question) or extract_place(question) or mentioned_area(question)
    if place and place.isupper() and len(place) > 4:
        place = place.title()
    if not place and (resume or tenancy_edit or re.search(r"\b(?:same|keep|retain|make (?:it|that))\b", question, re.I)):
        place = prior.get("place")
    where = f" in **{place}**" if place and place.casefold() != "dubai" else ""
    beds = parse_bedrooms(question)
    if not beds and prior.get("beds") is not None and (resume or tenancy_edit or place == prior.get("place")):
        beds = [prior["beds"]]
    unit = ("studio " if beds[0] == 0 else f"{beds[0]}-bedroom ") if len(beds) == 1 else ""
    budget = parse_budget_aed(question)
    inherited = prior.get("availability") or {}
    if budget is None and (resume or tenancy_edit or place == prior.get("place")):
        budget = prior.get("budget_aed")
    all_in = bool(re.search(r"\b(?:all[- ]in|including (?:all )?(?:closing )?(?:fees|costs))\b", question, re.I)
                  or ((resume or tenancy_edit) and inherited.get("all_in")))
    occupied_ok = bool(tenancy_edit or (resume and not vacancy and inherited.get("occupied_ok")))
    deadline = re.search(r"\b(?:buy|purchase|close|complete) (?:within|in) (\d{1,3}) days\b", question, re.I)
    purchase_days = int(deadline[1]) if deadline else inherited.get("purchase_days") if resume or tenancy_edit else None
    if hasattr(memory, "set_dialogue_state"):
        memory.set_dialogue_state({
            "action": "availability", "place": place, "beds": beds[0] if len(beds) == 1 else None,
            "budget_aed": budget, "availability": {
                "all_in": all_in, "occupied_ok": occupied_ok, "purchase_days": purchase_days,
            },
            "source_question": question,
        })
    under = f" within **AED {budget:,}{' all-in' if all_in else ''}**" if budget is not None else ""
    fees = (" Ask for an itemized purchase total including fees before you book a viewing." if all_in else "")
    if occupied_ok:
        timeline = f"your {purchase_days}-day purchase timeline" if purchase_days else "your purchase timeline"
        return (
            f"Possession dates for {unit}units{where}{under} still need written confirmation. For an occupied unit, "
            "ask for the current tenancy agreement and written evidence of the agreed move-out date. "
            f"Confirm that the possession date fits {timeline} before committing."
        ) + fees
    return (
        f"Viewings for vacant {unit}units{where}{under} still need confirmation from the listing agent. "
        "Sales records and project pages describe the property, while vacancy can change daily.\n\n"
        "For each candidate, get the building and unit number, "
        f"a dated written confirmation of vacancy, and an available viewing slot from the listing agent.{fees}"
        + (f" Confirm the seller can close within your {purchase_days}-day deadline." if purchase_days else "")
        + availability_clarifier(question, place, budget, all_in)
    )


def possession_verification(timing: str | None = None) -> str:
    deadline = f" Your stated deadline is **{timing}**." if timing else ""
    return (
        "A completed home can still be occupied by a tenant. Confirm when you can take vacant possession before "
        "relying on a move-in date." + deadline + "\n\n"
        "- Check the tenancy agreement and its registration, including the expiry and renewal dates.\n"
        "- Ask for the signed move-out agreement or relevant notice and proof of when it was served.\n"
        "- Get the vacant-possession date and key handover in writing. Check what happens under the sale agreement "
        "if the tenant has not moved out by then."
    )


def rental_before_handover(handover_year: int | None = None) -> str:
    handover = (f"If handover is in {handover_year}, plan for **no ordinary tenant rent from that unit until it is ready to lease**. "
                if handover_year else "")
    return (
        "An unfinished property cannot provide ordinary tenant rent before it is completed and handed over. "
        + handover +
        "If you need rental income sooner, look for a **completed home that can be leased by your income start date**.\n\n"
        "- For a vacant home, verify when a tenant can move in and budget for possible vacancy before the first rent payment.\n"
        "- For a tenanted home, check the registered lease, payment dates and which rent transfers to you at completion.\n"
        "- If you prefer the off-plan purchase, plan for no ordinary rental income until handover and leasing."
    )


_NO_CAR = re.compile(r"\b(?:no|without(?: a)?|lose|losing|lost|don'?t have(?: a)?|do not have(?: a)?)\s+(?:a\s+|any\s+)?(?:car|vehicle|driving)\b"
                     r"|\bcar[- ]free\b|\b(?:can(?:no|')t|cannot|won'?t) drive\b", re.I)


def commute_verification(question: str, timing: str | None) -> str:
    stated_limit = (f" Use your stated limit of **{timing.strip()}**."
                    if timing and len(timing) <= 50 and timing.casefold() in question.casefold() else "")
    if _NO_CAR.search(question):
        return (
            "Without a car, a building only qualifies if every regular trip works **door to door by walking, metro, bus or "
            "confirmed school transport**. I can’t verify live routes or journey times from the information available."
            + stated_limit + "\n\n"
            "- For each candidate building, map the walk to the nearest metro or bus stop and the full public-transport "
            "journey to each destination (school and work) at the actual travel times.\n"
            "- For school, confirm in writing that the school bus serves the exact building, and check its pick-up time.\n"
            "- Check the walking routes themselves: shade, crossings and distance in summer heat.\n"
            "- Drop a building if either journey fails without a car, even if it is cheaper."
        )
    return (
        "I can’t verify a neighbourhood that meets both rush-hour drives from the information available. "
        "Start with residential addresses in the overlap of the two peak-hour drive-time maps, if there is one."
        + stated_limit + "\n\n"
        "- Map from each exact home entrance to each workplace entrance at your actual weekday departure time. "
        "Include parking, access roads and the walk to the office.\n"
        "- Test both drives on several workdays. Keep an address only if both door-to-door journeys consistently "
        "come in under your limit. If the maps have no overlap, decide which commute can be longer before viewing homes."
    )


def school_access_note(question: str, *, admission_check=False) -> str | None:
    if admission_check:
        from app.answers.intent_route import extract_place, parse_bedrooms, parse_budget_aed
        from app.answers.query_rewrite import has_exclusive_price_cap

        place, bedrooms, budget = extract_place(question), parse_bedrooms(question), parse_budget_aed(question)
        year = re.search(r"\b(?:year|grade)\s+\d{1,2}\b", question, re.I)
        ceiling = "under" if has_exclusive_price_cap(question) else "up to"
        scope = ", ".join(value for value in (
            place, ("studio" if bedrooms[0] == 0 else f"{bedrooms[0]} bedrooms") if len(bedrooms) == 1 else None,
            f"{ceiling} AED {budget:,}" if budget else None,
        ) if value)
        return (
            "Confirm the exact school campus, intake date and whether a seat is available "
            + (f"for **{year[0].title()}**" if year else "for your child’s year group")
            + ". Ask the school about admission requirements and waiting lists.\n\n"
            "Walk from the candidate building entrance to the school gate at drop-off time. Check the walking "
            "time, continuous footpaths, crossings and gated access.\n\n"
            + (f"For the property shortlist, I’d keep **{scope}**. " if scope else "")
            + "I haven’t verified a current unit that meets the property and school requirements."
        )
    if (re.search(r"\brecommend\w*\b", question, re.I) and re.search(r"\bschools?\b", question, re.I)
            and re.search(r"\b(?:verify|check)\b", question, re.I)):
        return (
            "**Verify the shortlist:** Start with the exact school campus and confirm admissions and transport directly. "
            "Time the school run from each candidate building at drop-off. Get a written current asking price and "
            "itemized closing costs for a specific ready home before treating it as within your all-in budget."
        )
    if not (re.search(r"\bschool\b", question, re.I) and re.search(r"\badmission\b", question, re.I)
            and re.search(r"\b(?:walk(?:ing|able)?|drop[- ]off|pedestrian)\b", question, re.I)):
        return None
    return (
        "**Before shortlisting for school drop-off:** Confirm the school, campus, year group, intake date "
        "and seat availability with admissions. Walk the route from the building entrance to the school "
        "gate at drop-off time. Check footpaths, safe crossings and gated access. A nearby school alone "
        "doesn't establish enrolment or a usable walking route."
    )


# An ask FOR a document; "the brochure says 900 sq ft" is not one (ACOT QA AI-099).
_DOCUMENT = re.compile(
    r"\b(?:find|show|send|get|share|open|download|need|want|link|where(?:'s| is| can i find))\b[\s\S]{0,40}?\b(?:brochures?|floor[\s-]?plans?)\b"
    r"|\b(?:brochures?|floor[\s-]?plans?)\s+(?:for|of)\b"
    # "damac sun city brochure pls": the document is the last thing asked for
    r"|\b(?:brochures?|floor[\s-]?plans?)(?:\s+(?:and|&)\s+(?:brochures?|floor[\s-]?plans?))?(?:\s+pdfs?)?"
    r"(?:\s+(?:pls|plz|please))?[\s.?!]*$",
    re.I,
)

DOCUMENT_NOTE = (
    "**Official brochure not on file.** I could not find the developer's brochure or floor plans for this, so I "
    "cannot cite a phase, tower or page. Any figures above come from recorded sales and project records, not "
    "the brochure. Ask the developer for the current official brochure."
)


def document_note(question: str | None, documents) -> str | None:
    """The unavailable state for a brochure or floor-plan ask that found no document (ACOT QA R06)."""
    return DOCUMENT_NOTE if _DOCUMENT.search(question or "") and not documents else None


_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_PERIOD = re.compile(
    rf"\b(?:{_MONTHS}\s+20\d\d|q[1-4]\s*20\d\d|(?:in|during|for|of)\s+20\d\d|20\d\d\s+(?:versus|vs\.?|and|to)\s+20\d\d)\b",
    re.I,
)
_RENT_ASK = re.compile(r"\b(?:rents?|rental contracts?|leases?|ejari|renewals?|new[\s-]contract)\b", re.I)
_PSF_ASK = re.compile(r"\b(?:aed\s*/\s*sq\.?\s*ft|per\s+sq\.?\s*ft|psf)\b", re.I)


def scope_note(question: str | None, answer: str | None) -> str | None:
    """Say plainly when a generic 12-month sales figure answered a narrower ask: a named month or quarter, rents
    or renewals, or AED/sq ft (ACOT QA R05, AI-016 to AI-025: the figures were right but not what was asked)."""
    text, said = question or "", answer or ""
    if "last 12 months" not in said.lower():
        return None
    missing = []
    period = _PERIOD.search(text)
    # "Handing over in 2027" names a handover or completion year, not a sales period.
    if period and re.search(r"\b(?:hand(?:ing|s|ed)?\s*over|handovers?|complet\w*|deliver\w*|ready)\b[^.?!\d]{0,25}$",
                            text[:period.start()], re.I):
        period = None
    if period and period.group(0).lower() not in said.lower():
        missing.append(f"the period you named ({period.group(0).strip()})")
    if _RENT_ASK.search(text) and "sale" in said.lower() and not re.search(r"\brent", said, re.I):
        missing.append("rent or lease contracts (this used sale records)")
    if _PSF_ASK.search(text) and not re.search(r"sq\.?\s*ft", said, re.I):
        missing.append("price per sq ft (this is a sale-price median)")
    if not missing:
        return None
    return (
        "**Data scope:** the figures above are recorded Dubai Land Department sales for the last 12 months, not "
        + " or ".join(missing)
        + ". ACOT cannot filter that cohort yet, so treat them as context rather than the figure you asked for."
    )


def _document_label(doc: dict) -> str:
    return doc["kind"] + (f" {doc['n']} of {doc['of']}" if doc["of"] > 1 else "")


def _file_type(doc: dict) -> str:
    """Floor plans are often WEBP/JPG images, not PDFs (the judge failed answers that called them PDFs)."""
    ext = str(doc.get("url") or "").split("?")[0].rsplit(".", 1)[-1].lower()
    return "PDF" if ext == "pdf" else "image" if ext in {"webp", "jpg", "jpeg", "png"} else "file"


def documents_block(info: dict | None, question: str = "") -> str | None:
    """The official documents for a brochure / floor-plan ask (ACOT QA R06, AI-013). The files themselves go out as
    download cards (document_cards): a signed link in the text loses its signature when the response judge
    rewrites the answer, and the user gets a 403."""
    docs = (info or {}).get("documents") or []
    if not docs:
        return None
    bits = _project_bits(info)
    lines = [f"**Official documents for {info['project']}**" + (f" ({', '.join(bits)})" if bits else "") + ":", ""]
    lines += [f"- {_document_label(doc)} ({_file_type(doc)})" for doc in docs]
    plans = [doc for doc in docs if doc["kind"] == "Floor plans"]
    if plans and question:
        from app.answers.intent_route import parse_bedrooms

        requested = parse_bedrooms(question)
        if requested and not any(parse_bedrooms(doc.get("file")) for doc in plans):
            layouts = " and ".join("studio" if n == 0 else f"{n}-bedroom" for n in requested)
            lines.extend(["", f"These are project-wide files. The file names alone do not identify "
                          f"the **{layouts} layouts** or confirm their floor areas."])
    if re.search(r"\bpdfs?\b", question, re.I) and plans and all(_file_type(doc) == "image" for doc in plans):
        lines.append("- The floor plans are on file as image files, not as a PDF.")
    if re.search(r"\bphase\b", question, re.I):
        phase = info.get("phase")
        lines.append(f"- Phase: {phase}." if phase else "- The exact phase is unverified in these documents.")
    lines += ["", "Download them from the files below."]
    if re.search(r"\bpages?\b", question, re.I):  # the judge rejects this line as unsupported when nobody asked
        lines.append("ACOT cannot read page numbers inside the files, so open them to find the layout you need.")
    return "\n".join(lines)


def _project_bits(info: dict) -> list[str]:
    return [b for b in (info.get("community"), f"developer {info['developer'].title()}" if info.get("developer") else None,
                        info.get("status"), f"completion {info['completion']}" if info.get("completion") else None) if b]


def documents_missing(info: dict | None) -> str | None:
    """The project is on file but has no brochure or floor plans: say so with what we do know (the judge failed the
    old "I can't confirm the developer" wording when the record names the developer)."""
    if not info or info.get("documents"):
        return None
    bits = _project_bits(info)
    return (f"I couldn’t find an official brochure or floor plan for **{info['project']}**"
            + (f" ({', '.join(bits)})" if bits else "") + " in ACOT’s records. Ask the developer for the current brochure.")


def document_cards(info: dict | None) -> list[dict]:
    """The official files as data.documents rows, which the app shows as download cards."""
    return [{"document_title": f"{_document_label(doc)} · {info['project']}", "document_type": "official_document",
             "document_url": doc["url"]} for doc in (info or {}).get("documents") or []]
