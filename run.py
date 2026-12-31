import asyncio
from collections import Counter
import os
import re
import io
import time
import json
import logging
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from dotenv import load_dotenv

# =========================================================
# ENVIRONMENT
# =========================================================

load_dotenv()

from app.listings.router import is_rent_browse
from app.listings.tools import _find_projects, top_areas_by_sales
from app.answers.intent_route import (
    extract_place,
    is_incomplete_home_browse,
    is_no_preference_reply,
    is_show_more,
    parse_bedrooms,
    parse_budget_aed,
    prior_anchor_question,
    reuse_last_search,
    wants_more_results,
)
from app.listings.agent import EARLIER_NAME, ListingAgent, ListingsUnavailable, _ID_TAG as _AGENT_TAG
from app.llm.client import LLMQueueTimeoutError
from app.answers.query_rewrite import OVER
from app.answers.spoken import start_spoken_reply
from app.answers.public_language import PublicAnswerStream, public_answer_text, public_summary_text, review_text
from app.answers.chat_language import HINDI_CLARIFY, english_search_question, hindi_answer, reply_language
from app.subscription.token_usage import add_tokens
from app.listings import session_store
from app.retrieval.hybrid.listing_turns import should_use_structured_listing_comparison
from app.retrieval.evidence_capture import record_evidence


# =========================================================
# POSTGRES STRUCTURED RETRIEVER
# =========================================================

from app.retrieval.postgres.structured_retriever import (
    StructuredRetriever
)


# =========================================================
# POSTGRES PGVECTOR RETRIEVER
# =========================================================

from app.retrieval.postgres.pgvector_retriever import (
    PGVectorRetriever
)


# =========================================================
# QUERY PLANNER
# =========================================================

from app.retrieval.hybrid.query_planner import (
    QueryPlanner
)


# =========================================================
# ENTITY RESOLVER
# =========================================================

from app.retrieval.hybrid.entity_resolver import (
    EntityResolver
)
from app.retrieval.hybrid.question_text import (
    asks_for_listings,
    collapse_stretched_letters,
    is_group_attribute_question,
    prepare_user_question,
    repair_typed_question,
)


# =========================================================
# HYBRID RETRIEVER
# =========================================================

from app.retrieval.hybrid.hybrid_retriever import (
    HybridRetriever
)


# =========================================================
# CONTEXT BUILDER
# =========================================================

from app.retrieval.hybrid.context_builder import (
    HybridContextBuilder
)


# =========================================================
# INVESTMENT ANALYZER
# =========================================================

from app.intelligence.investment_analyzer import (
    InvestmentAnalyzer
)


# =========================================================
# RAG CHAIN
# =========================================================

from app.rag.chains.hybrid_rag_chain import (
    HybridRAGChain
)


# =========================================================
# CONVERSATIONAL MEMORY
# =========================================================

from app.memory.conversation_memory import (
    ConversationMemory
)


# =========================================================
# INITIALIZE ACOT
# =========================================================

def _warm_name_matching():
    """Load the name-matching model in the background at startup, so the first questions do not wait for it."""
    try:
        from app.retrieval.propai_vector_search import _model

        _model()
    except Exception as exc:  # it then loads on first use, as before
        print(f"Name-matching model not preloaded: {exc}")


def initialize_acot():
    import threading

    threading.Thread(target=_warm_name_matching, name="warm-name-matching", daemon=True).start()

    structured_retriever = StructuredRetriever()

    query_planner = QueryPlanner()

    entity_resolver = EntityResolver(
        structured_retriever
    )

    pgvector_retriever = PGVectorRetriever(
        match_threshold=0.5,
        match_count=5
    )

    hybrid_retriever = HybridRetriever(
        structured_retriever=structured_retriever,
        document_retriever=None,
        pgvector_retriever=pgvector_retriever,
        query_planner=query_planner,
        entity_resolver=entity_resolver
    )

    context_builder = HybridContextBuilder()

    investment_analyzer = InvestmentAnalyzer()

    rag_chain = HybridRAGChain()

    conversation_memory = ConversationMemory(
        llm_client=query_planner._llm_client
    )

    # Rental listings (scraped data in PostgreSQL) have their own agent; if it cannot start,
    # the rest of ACOT still works and rental questions fall back to the normal pipeline.
    try:
        # The agent answers project and rental questions with tools. It shares the brochure retriever.
        listing_agent = ListingAgent(pgvector=pgvector_retriever)
    except Exception as exc:
        print(f"Listings agent unavailable: {exc}")
        listing_agent = None

    return {
        "listing_agent": listing_agent,
        "structured_retriever": structured_retriever,
        "query_planner": query_planner,
        "entity_resolver": entity_resolver,
        "pgvector_retriever": pgvector_retriever,
        "hybrid_retriever": hybrid_retriever,
        "context_builder": context_builder,
        "investment_analyzer": investment_analyzer,
        "rag_chain": rag_chain,
        "conversation_memory": conversation_memory
    }


# =========================================================
# PRINT STRUCTURED POSTGRES DATA
# =========================================================


# =========================================================
# PRINT PGVECTOR DATA
# =========================================================


# =========================================================
# PRINT EXACT LLM CONTEXT
# =========================================================


# =========================================================
# PRINT QUERY PLAN
# =========================================================


# =========================================================
# PRINT ENTITY RESOLUTION
# =========================================================


# =========================================================
# FRONTEND-READY RESPONSE FORMATTER
# =========================================================

from app.answers.area_comparison import build_area_comparison, looks_like_comparison, market_signals, mentioned_area, official_area, parse_area_comparison
from app.answers.structured_answer import (
    _SMALL_TALK_KINDS,
    _STARTER_CHIPS,
    _build_comparison,
    _build_fast_structured_answer,
    _detect_response_type,
    _is_fast_structured_question,
    _normalize_chat_text,
    build_frontend_response,
)




# A greeting, thanks, or goodbye followed by nothing but filler is still
# small talk: "hey, how are you today?", "thanks a lot", "hello acot".
# Any other word ("hi, show me projects") means a real request, so the
# message goes through the normal pipeline.
_SMALL_TALK_LEADS = (
    (
        re.compile(
            r"^(?:hi+|hey+|hel+o+|hiya|hai|yo|greetings|howdy|sup|namaste|gm|"
            r"good|morning|mornin|afternoon|evening|"
            r"salam|salaam|assalam|assalamu|assalamualaikum|salamualaikum)$"
        ),
        "greeting",
    ),
    (re.compile(r"^(?:thanks?|thx|ty|thank|cheers)$"), "thanks"),
    (re.compile(r"^(?:bye+|goodbye)$"), "bye"),
)

_SMALL_TALK_FILLER = {
    "there", "how", "are", "you", "u", "doing", "today", "is", "it",
    "going", "what's", "whats", "up", "acot", "assistant", "bot",
    "buddy", "friend", "bro", "sir", "madam", "dear", "again", "so",
    "much", "a", "lot", "very", "for", "your", "the", "help", "all",
    "everyone", "team", "good", "morning", "afternoon", "evening",
    "night", "hi", "hello", "hey", "thanks", "thank", "bye", "nice",
    "to", "meet", "see", "later", "take", "care", "and", "i", "am",
    "fine", "well", "great", "mornin", "alaikum", "alaykum", "aleikum",
    "wa", "everybody", "folks", "guys",
    # Spoken false starts must stay small-talk, not full hybrid RAG.
    "uh", "um", "erm", "ah", "oh", "hmm", "hmmm", "like", "just",
    "please", "can", "could", "would", "will", "me", "my", "name",
    "is", "this", "that", "here", "okay", "ok", "yeah", "yep", "yes",
}
_SMALL_TALK_REAL_ASK = re.compile(
    r"\b(?:show|find|list|search|projects?|propert(?:y|ies)|apartments?|"
    r"villas?|townhouses?|listings?|agents?|brokers?|price|prices|budget|"
    r"bedrooms?|handover|invest|buy|rent|compare|rera|escrow|marina|jvc|"
    r"jlt|downtown|palm|bay)\b",
    re.I,
)


_TRANSACTION = re.compile(
    r"\b(?:"
    r"transactions?|transcations?|trancations?|transctions?|"
    r"sale history|sales history|"
    # Demo wording: "recent sales", "last 5 sales", "were sold in November"
    r"(?:recent|latest|last|newest|recorded|past)\s+sales?|"
    r"sales?\s+(?:in|of|for|from|under|over|between|with)|"
    r"last\s+\d+\s+sales?|"
    r"how many\b[\s\S]{0,60}?\bsold\b|"
    r"\bsold\b[\s\S]{0,40}?\b(?:in|during|this|last|november|october|september|august|july|june|may|april|march|february|january|20\d{2})"
    r")\b",
    re.I,
)
_TRANSACTION_BROWSE = re.compile(
    r"\b(?:show|list|find|give|tell|latest|recent|last|newest|more|how many|sold)\b",
    re.I,
)
_TRANSACTION_FILLER = re.compile(
    r"\b(?:show|me|tell|find|list|give|the|top|best|latest|recent|last|newest|"
    r"recorded|please|can|you|could|what|are|is|any|all|how|many|"
    r"transactions?|transcations?|trancations?|transctions?|sales?|sold|"
    r"sale history|sales history|details?|info|information|about|"
    r"for|in|at|of|dubai|apartments?|bedroom|bedrooms?|studio|studios?)\b",
    re.I,
)
_MORE_TRANSACTIONS = re.compile(
    r"\b(?:more|another|next|additional|further)\b",
    re.I,
)
_TRANSACTION_PAGE_SIZE = 5
_MORE_TRANSACTION_FOLLOWUP = "Can you show me more transactions"
_SALE_QUANTITIES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_LAST_N_SALES = re.compile(
    r"\b(?:last|latest|most recent)\s+(\d{1,2}|" + "|".join(_SALE_QUANTITIES) + r")\s+(?:sales?|transactions?)\b",
    re.I,
)
_REQUESTED_SALE_ROWS = re.compile(
    r"\b(?:show|give|list|pull|get)(?:\s+(?:me|us))?\s+(\d{1,2}|"
    + "|".join(_SALE_QUANTITIES) + r")\s+(?:(?:[A-Za-z-]+)\s+){0,4}(?:sales?|transactions?|deals?)\b",
    re.I,
)
_REQUESTED_PROJECT_ROWS = re.compile(
    r"\b(?:show|give|list|find|see|looking for)(?:\s+(?:me|us))?\s+(\d{1,2}|"
    + "|".join(_SALE_QUANTITIES) + r")\s+(?:(?:[A-Za-z-]+)\s+){0,5}projects?\b",
    re.I,
)
_PAGE_QUANTITY = r"(?:\d{1,2}|" + "|".join(_SALE_QUANTITIES) + r")"
_PAGE_CARDINAL = rf"\b(?:(?:next|another|following)\s+(?P<leading>{_PAGE_QUANTITY})|(?P<trailing>{_PAGE_QUANTITY})\s+(?:more|additional))"
_PAGE_SIZE = re.compile(
    _PAGE_CARDINAL +
    r"(?=\s+(?:sales?|transactions?|deals?|records?|entries|projects?|developments?)\b|\s*[,.;!?]|\s*$)", re.I,
)
_CATALOG_PAGE_SIZE = re.compile(_PAGE_CARDINAL + r"(?=\s+(?:within|with|in|from|under|at|for|without|using)\b)", re.I)
# Bedroom-only / "same but 2 beds" after an active sales task (no "sales" word needed).
_SALES_SLOT_TWEAK = re.compile(
    r"\b(?:same|again|instead|also|but|now|what about|how about)\b|"
    r"\b(?:\d+|one|two|three|four|five|studio)\s*-?\s*bed(?:room)?s?\b|"
    r"\bstudio\b",
    re.I,
)


def _parse_sale_limit(question: str | None) -> int | None:
    """'last 5 sales' → 5; None when the user did not ask for a fixed last-N."""
    match = _LAST_N_SALES.search(question or "")
    if not match:
        return None
    count = match[1].casefold()
    return max(1, min(int(count) if count.isdecimal() else _SALE_QUANTITIES[count], 15))


def _explicit_page_size(question, *, catalog=False):
    """Read a cardinal quantity only for an already validated continuation."""
    sizes = set()
    for pattern in ((_PAGE_SIZE, _CATALOG_PAGE_SIZE) if catalog else (_PAGE_SIZE,)):
        for match in pattern.finditer(question or ""):
            value = (match["leading"] or match["trailing"]).casefold()
            size = int(value) if value.isdecimal() else _SALE_QUANTITIES[value]
            if size > 0:
                sizes.add(min(size, 15))
    return next(iter(sizes)) if len(sizes) == 1 else None


def _sale_list_limit(question: str | None = None, state: dict | None = None) -> int:
    """Prefer explicit last-N, then carried dialogue_state.limit, else default 8."""
    from_q = _parse_sale_limit(question)
    if from_q is not None:
        return from_q
    if isinstance(state, dict) and state.get("limit") is not None:
        try:
            return max(1, min(int(state["limit"]), 15))
        except (OverflowError, TypeError, ValueError):
            pass
    prior = None
    if isinstance(state, dict):
        prior = state.get("source_question")
    from_prior = _parse_sale_limit(prior)
    if from_prior is not None:
        return from_prior
    return 8
_SALE_COUNT_ASK = re.compile(r"\bhow many\b[\s\S]{0,80}\bsold\b", re.I)
# Extreme class only — whether this is a sales aggregate comes from
# turn understanding + dialogue context, not from synonym lists.
_CHEAPEST_SALE_ASK = re.compile(
    r"\b(?:cheapest|lowest|least\s+expensive)\b",
    re.I,
)
_HIGHEST_SALE_ASK = re.compile(
    r"\b(?:highest|most\s+expensive|priciest|maximum)\b",
    re.I,
)
_AVERAGE_SALE_ASK = re.compile(
    r"\b(?:average|median|mean)\b",
    re.I,
)
_WHICH_AMONG_SHOWN = re.compile(
    r"\b(?:which\s+one|which\s+(?:project|of\s+(?:these|those|them))|"
    r"among\s+(?:these|those)|(?:of|from)\s+(?:these|those|them))\b",
    re.I,
)
_PROJECT_COUNT_ASK = re.compile(
    r"\bhow many\b[\s\S]{0,40}\b(?:residential\s+)?projects?\b",
    re.I,
)
_DEVELOPER_RANK_ASK = re.compile(
    r"\b(?:which|top|best)\b[\s\S]{0,50}\bdevelopers?\b|"
    r"\bdevelopers?\b[\s\S]{0,60}\b(?:highest|most|top|largest)\b[\s\S]{0,40}"
    r"\b(?:sales?|value|volume|revenue)\b",
    re.I,
)
# Strict wording for the early route: a ranking of developers by sales value, citywide. The wider pattern above stays
# as the late safety net.
_DEVELOPER_VALUE_RANK = re.compile(
    r"\b(?:top|leading|biggest|largest)\s+(?:\d{1,2}\s+)?developers?\b|"
    r"\bdevelopers?\b[\s\S]{0,60}\b(?:highest|most|largest|biggest|top)\b[\s\S]{0,40}\b(?:sales?|value|volume|revenue|sold)\b",
    re.I,
)
# "Best investment properties under AED 2M with high rental yield": projects ranked by gross yield.
_YIELD_RANK_ASK = re.compile(r"\b(?:yield(?:s|ing)?|roi|rental\s+returns?|return\s+on\s+investment)\b", re.I)
_YIELD_RANK_NOUN = re.compile(r"\b(?:propert(?:y|ies)|projects?|apartments?|flats?|buildings?|towers?|units?)\b", re.I)
_YIELD_RANK_WORDS = re.compile(r"\b(?:best|top|highest|high|good|great|strong|better|most)\b", re.I)
# "Show me in a bar chart": draw the numbers of the projects the last answer showed.
_CHART_ASK = re.compile(
    r"\b(?:bar\s*-?\s*(?:chart|chat|graph)|chart|graph|diagram|visuali[sz]e|visuali[sz]ation|visual\s+representation)\b"
    r"|^\s*(?:please\s+)?plot\b|\b(?:can|could|would)\s+you\s+plot\b",
    re.I,
)
# "Separate developer projects from resale" (ACOT QA AI-012, R07)
_SPLIT_ASK = re.compile(r"\b(?:separate|split|launch(?:es)?|resale|primary|secondary market)\b", re.I)
_CONSTRAINT_ASK = re.compile(r"\b(?:constraints?|retain\w*|carr(?:y|ied) over|keeping|(?:which|what are my) (?:search )?(?:filters|criteria))\b", re.I)
_VILLA_ASK = re.compile(r"\bvillas?\b", re.I)
_TOWNHOUSE_ASK = re.compile(r"\btown\s*houses?\b", re.I)


def _browse_home_types(question):
    return [label for pattern, label in ((_VILLA_ASK, "villa"), (_TOWNHOUSE_ASK, "townhouse"))
            if pattern.search(question or "")]
_OFF_PLAN_ASK = re.compile(r"\b(?:off[- ]?plan|under construction)\b", re.I)
_READY_ONLY_ASK = re.compile(
    r"\b(?:ready(?:\s+only)?|only\s+ready|completed\s+only|only\s+completed)\b",
    re.I,
)
_PRICE_FLOOR_ASK = re.compile(
    rf"\b(?:above|{OVER}|starting\s+(?:above|from|at)|greater\s+than|more\s+than)\b",
    re.I,
)
# "near that budget", "around AED 1M": show prices closest to the cap first, not the cheapest.
_NEAR_BUDGET_ASK = re.compile(
    r"\b(?:near|around|close to|about)\s+(?:(?:that|this|my|the|a)\s+)?(?:budget|price|(?:aed\s*)?\d[\d,.]*\s*(?:k|m|million)\b)", re.I,
)
_PRICE_CEILING_ASK = re.compile(
    r"\b(?:under|below|up\s+to|max(?:imum)?|no\s+more\s+than|less\s+than)\b",
    re.I,
)
# After a count/sales answer: "ok show me", "yes show", "show them", "list those sales"
_SHOW_PRIOR_SALES = re.compile(
    r"^\s*(?:(?:ok|okay|alright|sure|yes|yep|yeah|please|pls|then|and)\s+){0,3}"
    r"(?:"
    r"show(?:\s+me)?(?:\s+(?:them|those|it|the(?:\s+\w+){0,3}))?|"
    r"list(?:\s+(?:them|those|it|the(?:\s+\w+){0,3}))?|"
    r"see(?:\s+(?:them|those|it|the(?:\s+\w+){0,3}))?|"
    r"(?:the\s+)?(?:sales?|transactions?|details?|list)"
    r")"
    r"\s*[.!]?\s*$",
    re.I,
)


def _transaction_place(question):
    """Area or project named in a transaction ask, after stripping show/latest/transactions."""
    asked = (question or "").strip()
    match = _BROKER_PLACE.search(asked)
    if match:
        place = match.group(1).strip(" .?")
        place = re.split(
            r"\b(?:and tell|tell me|please)\b",
            place,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" .?")
        place = " ".join(_TRANSACTION_FILLER.sub(" ", place).split()).strip(" .?")
        if place:
            return place
    leftover = " ".join(_TRANSACTION_FILLER.sub(" ", asked).split()).strip(" .?")
    return leftover or None


_TX_DEIXIS = re.compile(
    r"\b(?:these|those|them|this\s+(?:list|properties|projects)|the projects|the ones|on screen)\b",
    re.I,
)
# Soft follow-ups that keep project cards "live" for a later sales ask.
_TX_SOFT_FOLLOWUP = re.compile(
    r"\b(?:more|handover|developer|bedroom|bedrooms|price|prices|"
    r"amenities|size|compare|which of|transaction|transactions|"
    r"sales?|sold|details?)\b",
    re.I,
)
# Hard topic changes — after two of these, bare "transaction details" must clarify.
_TX_TOPIC_BREAK = re.compile(
    r"\b(?:rent|rental|listings?|agents?|brokers?|famil(?:y|ies)|"
    r"best (?:areas?|communities)|yield|roi|invest(?:ment|ing)?|"
    r"where should i buy|show me (?:projects?|apartments?|villas?)\b)",
    re.I,
)


def _dialogue_action_name(conversation_memory) -> str:
    if conversation_memory is None:
        return ""
    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state() or {}
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    return str((state or {}).get("action") or "").strip().lower()


def _project_card_context_is_live(question, conversation_memory) -> bool:
    """True when on-screen project cards are still a safe subject for sales.

    Users can ask anything anytime. Cards stay live for deixis, an active sales
    thread, or at most one hard topic-break since the cards were shown. After
    two+ unrelated asks (rent / agents / new browse / …), bare transaction
    asks must clarify which community or project — not invent sticky cards.
    """
    if _TX_DEIXIS.search(question or ""):
        return True
    action = _dialogue_action_name(conversation_memory)
    if action in {"sales_list", "sales_count"}:
        return True
    items = getattr(conversation_memory, "active_candidates", None) or []
    projects = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("entity_type") or "project").lower() == "project"
        and item.get("name")
    ]
    if not projects:
        return False
    names = {
        str(item.get("name") or "").strip().lower()
        for item in projects
        if item.get("name")
    }
    turns = getattr(conversation_memory, "turns", None) or []
    last_card_idx = -1
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        cands = turn.get("candidate_names") or []
        hits = sum(1 for name in cands if str(name or "").strip().lower() in names)
        if hits >= min(2, len(names)) or (
            len(names) == 1 and hits == 1
        ):
            last_card_idx = index
    if last_card_idx < 0:
        # Cards exist but not yet mirrored into turns — still search/recommend.
        return action in {"search", "recommend", ""}
    breaks = 0
    for turn in turns[last_card_idx + 1 :]:
        if not isinstance(turn, dict):
            continue
        user_q = str(turn.get("user_question") or "")
        if not user_q.strip():
            continue
        lower = user_q.lower()
        if any(name and name in lower for name in names):
            continue
        if _TRANSACTION.search(user_q) or _TX_SOFT_FOLLOWUP.search(user_q):
            # Attribute / sales follow-ups about the same shortlist stay soft
            # unless they clearly open a new topic (rent/agents/new browse).
            if not _TX_TOPIC_BREAK.search(user_q):
                continue
        if _TX_TOPIC_BREAK.search(user_q):
            breaks += 1
        elif len(user_q.split()) >= 4:
            breaks += 1
        if breaks >= 2:
            return False
    return True


def _last_turn_project_stub(question, conversation_memory):
    """The single project the last answer was about, when cards were not mirrored.

    Agent answers (e.g. "What is the starting price of X?") can show one project
    card without leaving it in active_candidates; "show me the recent transaction
    details" must still mean that project, not a place-less clarify.
    """
    if conversation_memory is None:
        return None
    # A named place is its own ask ("sales in Business Bay").
    try:
        from app.retrieval.propai_catalog import place_named
        from app.answers.turn_resolve import sales_place_from_text

        if place_named(question) or sales_place_from_text(question):
            return None
    except Exception:
        pass
    entities = getattr(conversation_memory, "active_entities", None) or {}
    name = str(entities.get("project") or "").strip()
    turns = getattr(conversation_memory, "turns", None) or []
    last = turns[-1] if turns and isinstance(turns[-1], dict) else {}
    if not name:
        names = [str(n).strip() for n in (last.get("candidate_names") or []) if str(n or "").strip()]
        if len(names) == 1:
            name = names[0]
    if not name:
        # The last ask itself named one project ("starting price of Serenz by Danube").
        last_q = str(last.get("user_question") or "").strip()
        if last_q:
            try:
                from app.retrieval.propai_catalog import project_named_in_question

                hit = str(project_named_in_question(last_q) or "").strip()
                if hit and hit.lower() in last_q.lower():
                    name = hit
            except Exception:
                name = ""
    if not name:
        return None
    return [{
        "name": name,
        "entity_type": "project",
        "community": entities.get("community"),
        "developer_name": entities.get("developer"),
    }]


def _transaction_subject(question, conversation_memory):
    """Projects a transaction follow-up refers to, or None so the agent does not run."""
    if not _TRANSACTION.search(question or ""):
        return None
    items = getattr(conversation_memory, "active_candidates", None) or []
    projects = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("entity_type") or "project").lower() == "project"
        and item.get("name")
    ]
    if not projects:
        # Bare "recent transaction details" right after a single-project answer.
        stub = _last_turn_project_stub(question, conversation_memory)
        if stub:
            return stub
    asked = (question or "").lower()
    named = [project for project in projects if str(project["name"]).lower() in asked]
    if named:
        return named[:8]
    # A named area ("sales in Business Bay") must use area-wide latest_sales,
    # not eight random projects from that area. Only on-screen projects apply
    # when the ask does not name a different place.
    from app.retrieval.propai_catalog import place_named
    from app.answers.turn_resolve import sales_place_from_text

    place = place_named(question) or sales_place_from_text(question)
    if place:
        on_screen_same_place = any(
            place.lower() in " ".join(
                str(project.get(k) or "") for k in ("community", "sub_community", "area", "name")
            ).lower()
            for project in projects
        )
        if not on_screen_same_place:
            return None
    if not _project_card_context_is_live(question, conversation_memory):
        return None
    return projects[:8] or None


def _sale_line(sale) -> str:
    parts = []
    if sale.get("price") is not None:
        parts.append(f"AED {int(sale['price']):,}")
    beds = sale.get("bedrooms")
    if sale.get("property_type") == "Building":
        parts.append("whole building")
    if beds == 0:
        parts.append("studio")
    elif beds == 99:  # DLD's code for a penthouse
        parts.append("penthouse")
    elif beds is not None:
        parts.append("1 bedroom" if int(beds) == 1 else f"{int(beds)} bedrooms")
    if sale.get("size_sqft"):
        parts.append(f"{int(sale['size_sqft']):,} sqft")
    detail = ", ".join(parts)
    date = str(sale.get("date") or "")[:10]
    if date:
        return f"- **{date}**: {detail}" if detail else f"- **{date}**"
    return f"- {detail}"


def _status_bit(state) -> str:
    """Words naming the off-plan / ready filter, so the answer shows the scope it applied."""
    return {"Off-Plan": "off-plan ", "Existing": "ready-property "}.get((state.get("sales_scope") or {}).get("status"), "")


def _sale_entries(sales) -> str:
    """Present the supplied rows in order, using only figures already on the records."""
    if len(sales) == 1:
        sale = sales[0]
        entries = [f"{_sale_line(sale)} · **{sale.get('project') or 'Project name unavailable'}**"]
        if (price_per_sqft := sale.get("price_per_sqft")) is not None:
            value = price_per_sqft if isinstance(price_per_sqft, str) else f"{price_per_sqft:,}"
            entries.append(f"- **Price per sq ft:** AED {value}")
    else:
        show_psf = any(row.get("price_per_sqft") is not None for row in sales)
        entries = ["| Recorded date | Project | Sale price | Bedrooms | Size (sq ft) |"
                   + (" AED per sq ft |" if show_psf else ""),
                   "|---|---|---:|---|---:|" + ("---:|" if show_psf else "")]
        for sale in sales:
            date = str(sale.get("date") or "")[:10] or "Not recorded"
            project = str(sale.get("project") or "Project name unavailable").replace("|", "/")
            price = f"**AED {int(sale['price']):,}**" if sale.get("price") is not None else "Not recorded"
            beds = sale.get("bedrooms")
            bedroom_type = ("Studio" if beds == 0 else "Penthouse" if beds == 99 else "1 bedroom" if beds == 1
                            else f"{int(beds)} bedrooms" if beds is not None
                            else "Whole building" if sale.get("property_type") == "Building" else "Not recorded")
            size = f"{int(sale['size_sqft']):,}" if sale.get("size_sqft") else "Not recorded"
            price_per_sqft = sale.get("price_per_sqft")
            cells = [date, f"**{project}**", price, bedroom_type, size]
            if show_psf:
                value = price_per_sqft if isinstance(price_per_sqft, str) else (
                    f"{price_per_sqft:,}" if price_per_sqft is not None else "Not recorded"
                )
                cells.append(value)
            entries.append("| " + " | ".join(cells) + " |")
    bedroom_counts = {sale["bedrooms"] for sale in sales if sale.get("bedrooms") is not None}
    if len(bedroom_counts) > 1:
        entries.extend(["", "For a fair comparison, start with sales for the same number of bedrooms. "
                        "Price per sq ft helps you compare differently sized homes when the figure is available."])
    entries.extend(["", "Use recorded sale prices as a guide and confirm the unit’s current asking price separately. "
                    "The sales shown are a sample, not the total market volume for the selected period."])
    return "\n".join(entries)


def _format_transactions(name, payload, label=None, more=False) -> str:
    sales = payload.get("sales") or []
    names = [name] if isinstance(name, str) else list(name or [])
    intro = label or (names[0] if len(names) == 1 else "these projects")
    if not sales:
        if more:
            return f"I found no more recorded sales for {intro} with these filters."
        return f"I found no recorded sales for {intro} with these filters."
    noun = "sale" if len(sales) == 1 else "sales"
    lead = f"{'Next' if more else 'Latest'} **{len(sales)} recorded {noun}** for {intro}, newest first."
    return lead + "\n\n" + _sale_entries(sorted(sales, key=lambda row: str(row.get("date") or ""), reverse=True))


def _remember_sale_projects(conversation_memory, sales) -> list[dict]:
    """Keep unique project stubs from a sales answer for 'developer of these' follow-ups."""
    stubs: list[dict] = []
    seen: set[str] = set()
    for sale in sales or []:
        name = str((sale or {}).get("project") or "").strip()
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        stubs.append({"name": name, "entity_type": "project"})
    if conversation_memory is not None:
        conversation_memory.last_sale_projects = stubs
    return stubs


def _hydrate_projects_with_developers(projects: list[dict]) -> list[dict]:
    """Fill developer_name from Prop-AI when stubs only have a project name."""
    if not projects:
        return []
    from app.retrieval.propai_catalog import agent_projects

    hydrated = []
    for project in projects:
        if not isinstance(project, dict):
            continue
        name = str(project.get("name") or "").strip()
        if not name:
            continue
        row = dict(project)
        if not str(row.get("developer_name") or row.get("developer") or "").strip():
            try:
                matches, _ = agent_projects({"name": name}, limit=1)
            except Exception:
                matches = []
            if matches:
                match = matches[0]
                row["developer_name"] = match.get("developer_name") or match.get("developer")
                row.setdefault("community", match.get("community"))
                row.setdefault("id", match.get("id"))
        row["entity_type"] = "project"
        hydrated.append(row)
    return hydrated


def _transaction_reply(question, answer, sales=None, followup=True, conversation_memory=None):
    summary = _empty_structured_summary()
    if followup:
        summary["transaction_followup"] = True
    # The sales themselves, so the app can show them by unit type and over time (data.transactions).
    summary["transactions"] = sales or []
    projects = _remember_sale_projects(conversation_memory, sales)
    state = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
            "_displayed_sale_projects": {"place": state.get("place"), "projects": projects} if projects else None,
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _bed_label(bed) -> str:
    if bed == 0:
        return "studio"
    if bed is None:
        return "homes"
    if int(bed) == 99:  # DLD's code for a penthouse
        return "penthouse"
    return "1-bedroom" if int(bed) == 1 else f"{int(bed)}-bedroom"


def _sale_query_from_question(question) -> dict | None:
    """Place / beds / month filters from a sales or sale-count ask."""
    from app.retrieval.propai_catalog import (
        parse_sale_month_year,
        place_named,
        resolve_dubai_place,
    )

    place = (
        extract_place(question)
        or place_named(question)
        or _transaction_place(question)
    )
    resolved = resolve_dubai_place(place) if place else None
    place = resolved or place
    beds = parse_bedrooms(question)
    bed = beds[0] if beds else None
    month, year = parse_sale_month_year(question)
    if not place and bed is None and year is None:
        return None
    return {
        "place": place,
        "bedrooms": bed,
        "year": year,
        "month": month,
        "source_question": question,
    }


def _set_dialogue_state(
    conversation_memory,
    updates: dict | None,
    *,
    replace: bool = False,
) -> dict | None:
    """Write task slots onto session memory (Phase 1 dialogue state)."""
    if conversation_memory is None or not updates:
        return None
    from app.memory.dialogue_state import (
        normalize_dialogue_state,
        patch_dialogue_state,
        sale_filters_from_state,
    )

    if replace:
        state = normalize_dialogue_state(updates)
        if hasattr(conversation_memory, "set_dialogue_state"):
            return conversation_memory.set_dialogue_state(state)
        conversation_memory.dialogue_state = state
        conversation_memory.sale_query = sale_filters_from_state(state)
        return state
    if hasattr(conversation_memory, "patch_dialogue_state"):
        return conversation_memory.patch_dialogue_state(updates)
    current = getattr(conversation_memory, "dialogue_state", None)
    state = patch_dialogue_state(current, updates)
    conversation_memory.dialogue_state = state
    conversation_memory.sale_query = sale_filters_from_state(state)
    return state


def _remember_sale_query(conversation_memory, query: dict | None, *, replace: bool = True) -> None:
    """Persist sales filters into dialogue_state (and legacy sale_query mirror)."""
    if conversation_memory is None or not query:
        return
    action = "sales_count" if query.get("count") is not None and not query.get("listed") else "sales_list"
    if query.get("action") in {"sales_count", "sales_list"}:
        action = query["action"]
    updates = {
        "action": action,
        "place": query.get("place"),
        "beds": query.get("bedrooms") if "bedrooms" in query else query.get("beds"),
        "month": query.get("month"),
        "year": query.get("year"),
        "source_question": query.get("source_question"),
        "offset": int(query.get("offset") or 0),
        "budget_aed": query.get("budget_aed"),
        "strict_budget": bool(query.get("strict_budget")),
        "ready_only": False,
        "prefer_cheaper": False,
        "goal": None,
        "exclude_names": [],
    }
    if query.get("limit") is not None:
        updates["limit"] = query.get("limit")
    elif query.get("source_question"):
        parsed_limit = _parse_sale_limit(query.get("source_question"))
        if parsed_limit is not None:
            updates["limit"] = parsed_limit
    if query.get("count") is not None:
        updates["last_result"] = {"count": query.get("count")}
    if "sales_scope" in query:
        updates["sales_scope"] = query["sales_scope"]
    if "sales_window" in query:
        updates["sales_window"] = query["sales_window"]
    # Follow-up list after a count: keep prior last_result count when replace=False.
    _set_dialogue_state(conversation_memory, updates, replace=replace)


def _prior_sale_query(conversation_memory) -> dict | None:
    if conversation_memory is None:
        return None
    from app.memory.dialogue_state import sale_filters_from_state

    if hasattr(conversation_memory, "get_dialogue_state"):
        from_state = sale_filters_from_state(conversation_memory.get_dialogue_state())
        if from_state and (
            from_state.get("place")
            or from_state.get("bedrooms") is not None
            or from_state.get("year") is not None
        ):
            return from_state
    stored = getattr(conversation_memory, "sale_query", None)
    if isinstance(stored, dict) and stored:
        return stored
    # Plain test doubles may only have dialogue_state.
    from_state = sale_filters_from_state(getattr(conversation_memory, "dialogue_state", None))
    if from_state and (
        from_state.get("place")
        or from_state.get("bedrooms") is not None
        or from_state.get("year") is not None
    ):
        return from_state
    prior = (
        getattr(conversation_memory, "last_user_question", None)
        or getattr(conversation_memory, "last_standalone_question", None)
    )
    if not prior:
        return None
    if _SALE_COUNT_ASK.search(prior) or _TRANSACTION.search(prior):
        return _sale_query_from_question(prior)
    return None


def _dialogue_action(conversation_memory) -> str | None:
    if conversation_memory is None:
        return None
    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state()
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    action = (state or {}).get("action")
    return str(action) if action else None


def _sales_fingerprint(place=None, bed=None, year=None, month=None) -> str:
    """Stable paging key for sales count/list follow-ups."""
    return (
        f"SALES|{(place or 'Dubai').strip().upper()}"
        + (f"|B{bed}" if bed is not None else "")
        + (f"|{year}-{int(month):02d}" if year and month else "")
    )


def _is_show_prior_sales_ask(question, conversation_memory=None) -> bool:
    text = (question or "").strip()
    if not text:
        return False
    # A fresh place/budget ask is not "show the previous sales".
    if parse_budget_aed(text):
        return False
    place = extract_place(text)
    if place and place.lower() not in {"dubai"}:
        return False
    if _SHOW_PRIOR_SALES.search(text):
        return True
    # After a sales answer, plain "show me more" continues that sales list
    # from dialogue_state — do not rewrite it into a project-name search.
    if _dialogue_action(conversation_memory) in {"sales_count", "sales_list"}:
        if is_show_more(text) or wants_more_results(text):
            return True
        if _MORE_TRANSACTIONS.search(text) and len(text.split()) <= 8:
            return True
    return False


def _sale_count_turn(question, conversation_memory=None):
    """How many X were sold in Month Year — a count, not a sales list."""
    if not _SALE_COUNT_ASK.search(question or ""):
        return None
    from app.retrieval.propai_catalog import count_sales

    query = _sale_query_from_question(question) or {}
    place = query.get("place")
    bed = query.get("bedrooms")
    month = query.get("month")
    year = query.get("year")
    stats = count_sales(place=place, bedrooms=bed, year=year, month=month)
    n = int(stats.get("count") or 0)
    where = place or "Dubai"
    bed_bit = f"{_bed_label(bed)} " if bed is not None else ""
    when = ""
    if month and year:
        when = f" in {datetime(year, month, 1).strftime('%B %Y')}"
    elif year:
        when = f" in {year}"
    if n == 0:
        answer = (
            f"I found no recorded {bed_bit}sales in {where}{when}."
        )
    else:
        answer = (
            f"There were **{n:,}** recorded {bed_bit}sales in {where}{when}. "
            "Say **show me** if you want the list."
        )
    _remember_sale_query(
        conversation_memory,
        {
            **query,
            "action": "sales_count",
            "bedrooms": bed,
            "count": n,
            "source_question": question,
            "offset": 0,
        },
    )
    # Keep transaction paging ready for the follow-up list.
    if conversation_memory is not None:
        conversation_memory.transaction_names = _sales_fingerprint(
            place, bed, year, month
        )
        conversation_memory.transaction_offset = 0
    return _transaction_reply(question, answer, followup=True)


def _execute_sales_from_state(question, conversation_memory, *, more: bool = False, strict_scope=False, statistic=None, statistics=(),
                              page_size=None, cursor=None):
    """Run a sales list or aggregate using its normalized sale scope."""
    from app.retrieval.propai_catalog import count_sales, latest_sales

    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state()
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    # Plain test doubles / legacy sale_query mirror.
    prior = {} if strict_scope and state.get("action") in {"sales_list", "sales_count", "sales_stat"} else (_prior_sale_query(conversation_memory) or {})
    action = state.get("action") or (
        "sales_list" if prior else None
    )
    place = state.get("place") or prior.get("place")
    bed = state.get("beds")
    if bed is None:
        bed = prior.get("bedrooms")
    year = state.get("year") if state.get("year") is not None else prior.get("year")
    month = state.get("month") if state.get("month") is not None else prior.get("month")
    from app.answers.sales_window import sales_window, window_note
    from app.answers.plan_scope import exact_period_note
    period_note = exact_period_note(state.get("sales_scope"))

    window = state.get("sales_window")
    if window is None:
        window = sales_window(state.get("source_question") or question)
    window = dict(window)
    if year is not None or any((state.get("sales_scope") or {}).get(key) for key in ("date_from", "date_to")):
        window = {}
    window_args = {"months": window["months"]} if window.get("months") else {}
    scope_args = {"sales_scope": state["sales_scope"]} if state.get("sales_scope") else {}
    level = state.get("catalog_place_level")
    max_price = state.get("budget_aed")
    typed_scope = {
        **({"catalog_place_level": level} if level else {}),
        **({"project_key": state["sale_project_key"]} if state.get("sale_project_key") else {}),
        **({"property_type": state["sale_property_type"]} if state.get("sale_property_type") else {}),
        **({"max_price": max_price, "exclusive_max_price": state.get("strict_budget", False)} if max_price else {}),
    }
    price_extreme = statistic if statistic in {"cheapest", "highest"} else None
    if (statistic and not price_extreme and not window and year is None and not scope_args
            and not re.search(r"\b(?:all[- ]time|full history|entire history|all historical|ever)\b",
                              f"{state.get('source_question') or ''} {question}", re.I)):
        # A typical price with no period named means today's market, not every sale since 2007.
        window, window_args = {"months": 12}, {"months": 12}
    if statistic and not price_extreme:
        stats = latest_sales(place=place, bedrooms=bed, year=year, month=month, statistic=statistic,
                             **({"statistics": statistics} if statistics else {}),
                             **scope_args, **window_args, **typed_scope)
        name = "median" if statistic == "median" else "average"
        subset = " ".join(filter(None, (_bed_label(bed) if bed is not None else "", state.get("sale_property_type"))))
        subject = " ".join(filter(None, (subset, "sales")))
        period = f" in {datetime(year, month, 1):%B %Y}" if year and month else f" in {year}" if year else ""
        where = f" in {place or 'Dubai'}{period}"
        value = stats.get("value")
        reply = (f"The {name} recorded sale price was **AED {value:,.0f}** across "
                 f"**{stats['count']:,}** matching {subject}{where}." if value is not None else
                 f"I found no matching recorded {subject}{where} to calculate the {name} sale price.")
        if value is not None:
            for measure, amount in (stats.get("statistics") or {}).items():
                if amount is not None:
                    label = "median" if measure == "median" else "average"
                    reply += f" The {label} recorded price in that same cohort was **AED {amount:,.0f}**."
        if max_price:
            comparison = "below" if state.get("strict_budget") else "at or below"
            reply += f" The calculation covers prices {comparison} AED {max_price:,}."
        if (state.get("sales_scope") or {}).get("repeat_sales") is True:
            reply += " Scope: recorded repeat sales (a recorded earlier sale and at least two sales in the history), not all resales or current listings."
        if _status_bit(state):
            reply += f" Scope: {_status_bit(state).replace('-property', '').strip()} sales only (DLD registration status)."
        record_evidence("scoped_sales_statistic", {"statistic": statistic, "place": place, "bedrooms": bed,
                                                   "year": year, "month": month, **typed_scope,
                                                   **scope_args, **window, **stats})
        return {**_transaction_reply(question, reply + window_note(window) + period_note), "action_status": "verified"}
    if action == "sales_count" and not more:
        reader = latest_sales if strict_scope else count_sales
        stats = reader(place=place, bedrooms=bed, year=year, month=month, **scope_args, **window_args,
                       **({**typed_scope, "count_only": True} if strict_scope else {}))
        n = int(stats.get("count") or 0)
        where = place or "Dubai"
        bed_bit = (f"{_bed_label(bed)} " if bed is not None else "") + _status_bit(state)
        when = ""
        if month and year:
            when = f" in {datetime(year, month, 1).strftime('%B %Y')}"
        elif year:
            when = f" in {year}"
        answer = (
            f"There were **{n:,}** recorded {bed_bit}sales in {where}{when}."
            + ("" if strict_scope else " Say **show me** if you want the list.")
            if n else
            f"I found no recorded {bed_bit}sales in {where}{when}."
        )
        _remember_sale_query(
            conversation_memory,
            {
                "action": "sales_count",
                "place": place,
                "bedrooms": bed,
                "month": month,
                "year": year,
                "count": n,
                "source_question": state.get("source_question") or question,
                "offset": 0,
                **scope_args,
                "sales_window": window,
            },
            replace=not strict_scope,
        )
        if conversation_memory is not None:
            conversation_memory.transaction_names = _sales_fingerprint(
                place, bed, year, month
            )
            conversation_memory.transaction_offset = 0
        if strict_scope:
            _set_dialogue_state(conversation_memory, {
                "catalog_place_level": level, "sale_property_type": state.get("sale_property_type"),
                "budget_aed": max_price, "strict_budget": state.get("strict_budget"),
            }, replace=False)
            record_evidence("scoped_sales_count", {
                "place": place, "bedrooms": bed, **typed_scope, **scope_args, **window,
                "year": year, "month": month, **stats,
            })
            answer += window_note(window) + period_note
            if max_price:
                relation = "below" if state.get("strict_budget") else "at or below"
                answer += f" The count covers prices {relation} AED {max_price:,}."
            if state.get("sale_property_type"):
                answer += f" Property type: **{state['sale_property_type']}**."
        if (state.get("sales_scope") or {}).get("repeat_sales") is True:
            answer += " Scope: recorded repeat sales only; this is not a complete count of owner resales."
        turn = _transaction_reply(question, answer, followup=True)
        if strict_scope:
            turn["action_status"] = "verified"
        return turn

    fingerprint = _sales_fingerprint(place, bed, year, month)
    prev_fp = getattr(conversation_memory, "transaction_names", None)
    prev_offset = int(getattr(conversation_memory, "transaction_offset", 0) or 0)
    offset = (cursor if cursor is not None else prev_offset if prev_fp == fingerprint else 0) if more else 0
    limit = page_size or _sale_list_limit(question, state)
    shown_order = (state.get("displayed_sales") or {}).get("order") if more else None
    order = shown_order or state.get("sale_order") or "newest"
    price_order = price_extreme or {"price_asc": "cheapest", "price_desc": "highest"}.get(order)
    payload = latest_sales(
        place=place,
        limit=(page_size or 1) if price_extreme else limit,
        offset=offset,
        bedrooms=bed,
        year=year,
        month=month,
        **({"include_record_identity": True} if strict_scope else {}),
        **({"price_extreme": price_extreme} if price_extreme else {"order": order} if order != "newest" else {}),
        **typed_scope,
        **scope_args,
        **window_args,
    )
    record_evidence("recorded_sales_page_scope", {
        "place": place, "bedrooms": bed, "year": year, "month": month,
        "order": order, "offset": offset, "displayed_count": len(payload.get("sales") or []),
        **typed_scope, **scope_args, **window_args,
    })
    names = list(dict.fromkeys(
        str(sale.get("project") or "").strip()
        for sale in (payload.get("sales") or [])
        if sale.get("project")
    ))
    intro = place or "Dubai"
    if bed == 0:
        intro = f"studio sales in {intro}"
    elif bed is not None:
        intro = f"{bed}-bedroom sales in {intro}"
    if year:
        period = datetime(year, month, 1).strftime("%B %Y") if month else str(year)
        intro = f"{intro} in {period}"
    if not strict_scope and (state.get("limit") or _parse_sale_limit(question) or _parse_sale_limit(
        state.get("source_question")
    )):
        intro = f"the last {limit} {intro}"
    if max_price:
        relation = "below" if state.get("strict_budget") else "at or below"
        intro += f" {relation} AED {max_price:,}"
    if price_extreme:
        rows = payload.get("sales") or []
        title = "lowest-priced" if price_extreme == "cheapest" else "highest-priced"
        if len(rows) > 1:
            reply = f"The {len(rows)} {title} recorded matches for {intro}:\n\n" + _sale_entries(rows)
        elif rows:
            row = rows[0]
            reply = f"The {title} recorded match for {intro} was **{row.get('project') or 'an unnamed project'}**.\n\n{_sale_line(row)}"
        else:
            reply = f"I found no matching recorded sales for {intro}."
        reply += window_note(window) + period_note
        if state.get("sale_property_type"):
            reply += f" Property type: **{state['sale_property_type']}**."
        turn = _transaction_reply(question, reply, rows, conversation_memory=conversation_memory)
        turn["action_status"] = "verified"
        return turn
    if conversation_memory is not None:
        conversation_memory.transaction_names = fingerprint
        next_offset = offset + len(payload.get("sales") or [])
        conversation_memory.transaction_offset = next_offset
        count = None
        if isinstance(state.get("last_result"), dict):
            count = state["last_result"].get("count")
        _remember_sale_query(
            conversation_memory,
            {
                "action": "sales_list",
                "listed": True,
                "place": place,
                "bedrooms": bed,
                "month": month,
                "year": year,
                "limit": limit,
                "source_question": state.get("source_question") or question,
                "offset": next_offset,
                "count": count,
                "sales_window": window,
                "budget_aed": max_price,
                "strict_budget": state.get("strict_budget", False),
            },
            replace=False,
        )
    if more and offset > 0 and not (payload.get("sales") or []):
        return _transaction_reply(
            question,
            f"I found no more recorded sales for {intro} with these filters." + window_note(window) + period_note,
            followup=False,
            conversation_memory=conversation_memory,
        )
    rows = payload.get("sales") or []
    _set_dialogue_state(conversation_memory, {"displayed_sales": {
        "place": place, "records": rows[:15], "window": window, "year": year, "month": month,
        "bedrooms": bed, **typed_scope, **scope_args,
        "order": order,
        "next_offset": offset + len(rows),
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }}, replace=False)
    if price_order and rows:
        title = "lowest" if price_order == "cheapest" else "highest"
        position = "next " if more and offset > 0 else ""
        text = f"Here are the {position}{len(rows)} recorded matches for {intro}, ordered from {title} price:\n\n" + _sale_entries(rows)
    else:
        text = _format_transactions(names, payload, label=intro, more=more and offset > 0)
    turn = _transaction_reply(
        question,
        text + window_note(window) + period_note
        + (f" Property type: **{state['sale_property_type']}**." if strict_scope and state.get("sale_property_type") else "")
        + (" Scope: recorded repeat sales only; not live owner listings." if (state.get("sales_scope") or {}).get("repeat_sales") is True else "")
        + (f" Scope: {_status_bit(state).replace('-property', '').strip()} sales only (DLD registration status)." if _status_bit(state) else ""),
        rows,
        conversation_memory=conversation_memory,
    )
    if strict_scope:
        turn["sale_selection"] = {"limit": limit}
    # Only plain, newest-first pages can be localized directly from the rows.
    # Preserve the full translation path for extra filters, analysis and caveats.
    if (rows and place and intro == place and order == "newest" and not price_order
            and turn["fast_answer"] == text + window_note(window)):
        turn["_plain_sales_page"] = {
            "place": place, "months": window.get("months"), "more": more and offset > 0,
            "answer": turn["fast_answer"],
        }
    return turn


def _applied_filters(payload, beds, place):
    """The filters a project search actually used, in words (ACOT QA R07)."""
    return [b for b in (
        "ready only" if payload.get("ready_only") else None,
        "off-plan" if payload.get("offplan_only") else None,
        _bed_label(beds) if beds is not None else None,
        " or ".join(payload.get("property_types") or []),
        ("developer " + " or ".join(d.title() for d in payload["developers"])) if payload.get("developers") else None,
        f"in {place}" if place and str(place).strip().lower() != "dubai" else None,
        f"{'under' if payload.get('exclusive_max_price') else 'at or below'} AED {int(payload['max_price']):,}" if payload.get("max_price") is not None else None,
        f"above AED {int(payload['min_price']):,}" if payload.get("min_price") is not None else None,
        _handover_label(payload.get("handover_year_min"), payload.get("handover_year_max")),
    ) if b]


def _handover_label(first, last):
    if first and last:
        return f"handover in {first}" if first == last else f"handover {first} to {last}"
    return f"handover from {first}" if first else f"handover by {last}" if last else None


def _all_in_budget_turn(question, memory=None, decision=None):
    """Run an affordability screen and keep the exact search open for follow-ups."""
    from app.answers.advice_turn import verified_guidance
    from app.answers.query_rewrite import changed_location
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS, browse_projects_near_budget, exact_catalog_area

    if decision is None:
        if not (re.search(r"\b(?:all[- ]in|including (?:all )?fees|fees included)\b", question, re.I)
                and re.search(r"\b(?:one|single)\s+(?:constraint|filter|requirement)\b", question, re.I)):
            return None
        decision = {"single_relaxation": True}
    state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    continuing = state.get("action") == "affordability" and decision.get("scope") == "continue"
    constraints = decision.get("constraints") or []
    semantic_all_in = any(
        item.get("field") == "all_in" and item.get("value") == "true" and item.get("operation") == "set"
        for item in constraints
    )
    if not continuing and not semantic_all_in and not re.search(
        r"\b(?:all[- ]in|including (?:all )?(?:(?:closing|purchase|transaction) )?(?:fees|costs)|"
        r"(?:full|total) (?:acquisition|purchase|closing) cost|fees included|with (?:all )?fees)\b",
        question, re.I,
    ):
        return None
    if not continuing and (verified_guidance(question) or decision.get("route") == "guidance"):
        return None
    prior = state if continuing else {}
    saved = prior.get("affordability") or {}
    edit = changed_location(question)
    if not edit and continuing:
        replacement = re.search(r"\bin\s+([^.!?;,]{2,75}?)\s+instead\b", question, re.I)
        edit = replacement[1].strip() if replacement else None
    area_name = edit or extract_place(question) or decision.get("place") or prior.get("place")
    cap = parse_budget_aed(question) or decision.get("budget_aed") or prior.get("budget_aed")
    beds_found = parse_bedrooms(question)
    beds = beds_found[0] if len(beds_found) == 1 else decision.get("beds")
    if beds is None:
        beds = prior.get("beds")
    area = exact_catalog_area(area_name) if area_name else None
    if not area or type(cap) is not int or cap <= 0 or len(beds_found) > 1:
        if decision.get("route") == "all_in_search":
            return _fast_answer(question, "Which Dubai area and total purchase budget should I use?")
        return None
    if beds is not None and (type(beds) is not int or not 0 <= beds <= 20):
        return _fast_answer(question, "Which bedroom count should I use for the search?")

    ready = decision.get("ready")
    if ready is None:
        ready = bool(prior.get("ready_only") or _READY_ONLY_ASK.search(question))
    new_qualifiers = [
        value for value in (decision.get("qualifiers") or [])
        if isinstance(value, str) and 0 < len(value.split()) <= 8 and value.casefold() in question.casefold()
    ]
    qualifiers = list(dict.fromkeys([*(saved.get("qualifiers") or []), *new_qualifiers]))
    single_relaxation = decision.get("single_relaxation") or saved.get("single_relaxation")
    types = _browse_home_types(question)
    types = types or saved.get("property_types")
    if types:
        qualifiers = [value for value in qualifiers if value.casefold() not in types]
    # This is a provisional ceiling if the DLD published buyer share applies.
    from app.answers.regulations import BUYER_DLD_FEE_PCT

    estimate = cap * 100 // (100 + BUYER_DLD_FEE_PCT)
    filters = {
        "communities": [area[0]], "catalog_place_level": area[1], "bedrooms": beds,
        "max_price": estimate, "ready_only": ready, "strict_budget": True,
    }
    if types:
        filters["property_types"] = types
    if memory is not None:
        _reset_market_references(memory, area[0])
        _set_dialogue_state(memory, {
            "action": "affordability", "place": area[0], "catalog_place_level": area[1],
            "beds": beds, "budget_aed": cap, "ready_only": ready, "source_question": question,
            "affordability": {"qualifiers": qualifiers, "single_relaxation": single_relaxation, "property_types": types},
        }, replace=True)

    try:
        rows, match_count, _ = browse_projects_near_budget(filters, limit=1, sort="cheapest")
    except Exception:
        result = _fast_answer(question, f"I couldn’t check the requested records for **{area[0]}** right now. Please try again.")
        result["timing_ms"] = {"evidence_lookup_error": True}
        return result

    fee_source = "https://dubailand.gov.ae/en/eservices/property-sale-registration"
    record_evidence("all_in_price_screen", {
        "lookup_completed": True, "area": area[0], "bedrooms": beds, "ready_only": ready,
        "all_in_budget_aed": cap, "provisional_purchase_ceiling_aed": estimate,
        "buyer_registration_share_pct": BUYER_DLD_FEE_PCT, "includes_other_costs": False, "fee_source": fee_source,
        "price_basis": "project median of recorded sales", "sales_window_months": RECENT_SALE_MONTHS,
        "matching_projects": match_count, "live_availability_checked": False,
        "qualifiers_not_checked": qualifiers,
    })
    unit = " ".join(piece.strip() for piece in ("ready" if ready else "", _bed_label(beds) if beds is not None else "",
                                        "/".join(types or ()), "home" if not types else "") if piece)
    headline = f"I can’t confirm a **{unit}** in **{area[0]}** within **AED {cap:,} all-in**."
    coverage = (
        f"If you pay the full {BUYER_DLD_FEE_PCT}% DLD registration fee, as buyers usually do, AED {estimate:,} is the "
        "purchase-price ceiling before any other fees. Confirm the split in the sale contract and the itemized closing costs. "
        f"[DLD sale registration]({fee_source})"
    )
    if qualifiers:
        coverage += f" Required features still to verify for a specific unit: {', '.join(qualifiers)}."
    else:
        coverage += " Any additional unit or building features still need direct verification."
    if rows:
        note = "The price screen found historical evidence within the provisional ceiling. Current availability and all-in cost remain unverified."
    else:
        note = (f"No projects passed the {RECENT_SALE_MONTHS}-month recorded-sale price screen "
                "with the applied filters. The screen uses project-level median prices and does not check live availability.")
        if single_relaxation and not continuing:
            availability_requirements = ", ".join(qualifiers)
            features = f", and the requirement for {availability_requirements}" if qualifiers else ""
            note += (f" **Change the location first.** Keep the AED {cap:,} all-in limit, the {unit} requirement"
                     f"{features}. A different location could have a lower entry price. Check the exact unit before relying on it.")
    turn = _fast_answer(question, f"{headline}\n\n{coverage}\n\n{note}")
    turn["advice_kind"] = "all_in_price_screen"
    return turn


def _relax_offer(payload, beds, place):
    """When filters exclude everything, name the ones that can be relaxed instead of a dead end (ACOT QA R07)."""
    options = [opt for cond, opt in (
        (payload.get("developers"), "include other developers"),
        (payload.get("property_types"), "include other property types"),
        (beds is not None, "change the number of bedrooms"),
        (payload.get("max_price") is not None, "raise the budget"),
        (payload.get("ready_only"), "include off-plan"),
        (place and str(place).strip().lower() != "dubai", "look in nearby communities"),
    ) if cond]
    if not options:
        return ""
    joined = options[0] if len(options) == 1 else ", ".join(options[:-1]) + " or " + options[-1]
    return f"\n\nTo widen the search I can relax one filter: {joined}. Which would you like me to change?"


_HANDOVER_BOUND = re.compile(
    r"\b(?:hand(?:ing|s|ed)?\s*over|handovers?|complet(?:es|ing|ion)|deliver(?:y|s|ed|ing))\b[^.?!\d]{0,25}?"
    r"\b(no later than|on or before|in or before|later than|earlier than|after|beyond|before|by|until|from|in|during)\s+(20\d\d)\b", re.I)
# One year, "hand over in 2027" or "2027 handover". Ranges ("2027 or 2028", "2027 onwards") are left alone.
_HANDOVER_YEAR = re.compile(
    r"\b(?:hand(?:ing|s|ed)?[\s-]*over|handovers?|complet(?:e|es|ing|ion)|deliver(?:y|s|ed|ing)?)"
    r"(?:\s+(?:dates?|year|is|are|due|expected|planned|scheduled|in|during|of|for|early|mid|late))*\s+(20\d\d)\b"
    r"(?!\s*(?:or|and|to|-|–|onwards?|\+))|\b(?<!or )(?<!and )(?<!to )(?<!-)(20\d\d)\s+(?:handovers?|completion|delivery)\b", re.I)
_REMOVE_ASK = re.compile(r"\b(?:remove|exclude|drop|hide|without|filter out|take out|skip|get rid of)\b", re.I)


def _handover_bound(text: str) -> dict | None:
    """Handover-year range a search follow-up asks for: "remove the ones handing over after 2027" -> {"max": 2027}."""
    match = _HANDOVER_BOUND.search(text or "")
    if not match:
        exact = _HANDOVER_YEAR.search(text or "")
        if not exact or _REMOVE_ASK.search(text[:exact.start()]) or re.search(r"\bnot\s+$", text[:exact.start()], re.I):
            return None
        year = int(exact.group(1) or exact.group(2))
        return {"min": year, "max": year}
    word, year = match.group(1).lower(), int(match.group(2))
    later = word in {"after", "later than", "beyond"}
    from_year = word == "from"
    before = word in {"before", "earlier than"}
    if word in {"in", "during"}:  # "handing over in 2027": that year only, never a range or a negation
        if (_REMOVE_ASK.search(text[:match.start()]) or re.search(r"\bnot\s+(?:\S+\s+){0,2}$", text[:match.start()], re.I)
                or re.match(r"\s*(?:or|and|to|-|–|onwards?|\+)", text[match.end():], re.I)):
            return None
        return {"min": year, "max": year}
    if _REMOVE_ASK.search(text[:match.start()]):  # removing a range keeps its complement
        return {"max": year} if later else {"max": year - 1} if from_year else {"min": year} if before else {"min": year + 1}
    return {"min": year + 1} if later else {"min": year} if from_year else {"max": year - 1} if before else {"max": year}


def _villa_community_alternatives(payload, place):
    """Change only geography, and keep alternative evidence out of the requested page."""
    from app.answers.plan_scope import candidate_cap_rows
    from app.retrieval.propai_catalog import agent_projects, known_dubai_label, RECENT_SALE_MONTHS

    def canonical(value):
        return (known_dubai_label(value) or value).strip().casefold()

    filters = {k: v for k, v in payload.items()
               if k not in {"communities", "catalog_place_level", "catalog_area_targets"}}
    filters.update(strict_budget=True, verify_recommendation_scope=True)
    rows, _ = agent_projects(filters, limit=200, sort="cheapest")
    seen = {canonical(area) for area in payload.get("communities") or [place]}
    picks = []
    for row in candidate_cap_rows(rows, filters["max_price"], bool(filters.get("exclusive_max_price"))):
        area = str(row.get("community") or "").strip()
        if (not area or canonical(area) in seen or not row.get("location_key")
                or row.get("price_kind") != "recent_sale" or not row.get("sale_evidence_scoped")
                or not row.get("name") or not (row.get("last_sold_on") or row.get("last_sale"))):
            continue
        seen.add(canonical(area))
        picks.append({field: row.get(field) for field in (
            "community", "name", "location_key", "price", "price_kind", "last_sold_on", "last_sale")})
        if len(picks) == 3:
            break
    record_evidence("villa_alternative_communities", {
        "outside_requested_area": place, "filters": filters, "sales_window_months": RECENT_SALE_MONTHS,
        "measure": "median recorded villa sale price per example project", "alternatives": picks})
    return picks


def _execute_search_from_state(question, conversation_memory, *, more: bool = False, constraint_note=None,
                               page_size=None, preserve_browse=False):
    """Re-run project browse from dialogue_state slots."""
    from app.answers.query_rewrite import (
        PRICE_ABOVE, has_exclusive_price_cap, is_fresh_filtered_browse, requires_developer_match,
    )
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS, browse_projects_near_budget

    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state()
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    place = state.get("place")
    if place and not state.get("catalog_areas") and os.getenv("ACOT_VECTOR_NAMES", "1").strip().lower() not in {"0", "false", "no"}:
        try:  # "Arabian Ranch 3" saved from the question becomes its stored label (pgvector, checked by spelling)
            from app.retrieval.name_resolver import resolve

            if fixed := resolve(place):
                place = fixed["name"]
                if hasattr(conversation_memory, "dialogue_state") and isinstance(conversation_memory.dialogue_state, dict):
                    conversation_memory.dialogue_state["place"] = place
        except Exception:
            logging.getLogger("acot.validation").warning("search place correction failed", exc_info=True)
    beds = state.get("beds")
    budget = state.get("budget_aed")
    payload: dict = {}
    browse = getattr(conversation_memory, "project_browse", None) if more or preserve_browse else None
    saved_scope = (browse or {}).get("scope") or {}
    catalog_areas = state.get("catalog_areas") or ()
    if not catalog_areas and more and state.get("action") == "search" and place == saved_scope.get("place"):
        catalog_areas = saved_scope.get("catalog_areas") or ()
    pages = (browse or {}).get("pages") or []
    cursor_start = (browse or {}).get("cursor_start", 0) if more else len(pages)
    if catalog_areas:
        payload.update(communities=[name for name, _ in catalog_areas],
                       catalog_area_targets=catalog_areas, verify_recommendation_scope=True)
    elif place and str(place).strip().lower() != "dubai":
        payload["communities"] = [place]
        if state.get("catalog_place_level"):
            payload["catalog_place_level"] = state["catalog_place_level"]
    if beds is not None:
        payload["bedrooms"] = beds
    from app.retrieval.propai_catalog import developers_in_question

    source = state.get("source_question") or question
    if not state.get("handover_years") and (years := _handover_bound(source)):
        state = {**state, "handover_years": years}  # saved with the search, so later pages keep it
    filters_question = source if more else question
    preferences = state.get("search_preferences") or {}
    for key in ("waterfront", "metro", "near_area"):
        if preferences.get(key):
            payload[key] = preferences[key]
    developers = [] if "developer" in preferences else (
        state.get("search_developers") or (
            [] if catalog_areas else developers_in_question(filters_question) or developers_in_question(source)
        )
    )
    fresh_filtered = is_fresh_filtered_browse(source)
    developer_required = not catalog_areas and "developer" not in preferences and (
        requires_developer_match(source) or requires_developer_match(filters_question)
    )
    strict_developer = (fresh_filtered and developer_required) or bool(
        developers and (state.get("search_developers") or fresh_filtered or developer_required or state.get("strict_budget"))
    )
    if strict_developer and not developers:
        return _fast_answer(question, "Which developer should I use? Please confirm the developer’s name for this search.")
    if developers:
        payload["developers"] = developers
    if strict_developer:
        payload["strict_developer"] = True
    saved_type = [state["search_property_type"]] if state.get("search_property_type") else []
    home_types = [] if "property_type" in preferences else (
        saved_type if catalog_areas else _browse_home_types(filters_question) or _browse_home_types(source) or saved_type
    )
    if home_types:
        payload["property_types"] = home_types
        if state.get("search_property_type") == "apartment":
            payload["verify_apartment_type"] = True
    if budget is not None:
        exclusive_cap = (fresh_filtered or bool(home_types) or state.get("strict_budget")) and (
            has_exclusive_price_cap(source) or has_exclusive_price_cap(filters_question)
        )
        if state.get("search_budget_operator") in {"lt", "lte"}:
            exclusive_cap = state["search_budget_operator"] == "lt"
        if state.get("search_budget_operator") in {"gt", "gte"}:
            payload["min_price"] = budget
        elif exclusive_cap or state.get("strict_budget") or state.get("prefer_cheaper") or not PRICE_ABOVE.search(
            str(state.get("source_question") or "")
        ):
            payload["max_price"] = budget
            if state.get("strict_budget"):
                payload["strict_budget"] = True
            if exclusive_cap:
                payload["exclusive_max_price"] = True
        else:
            payload["min_price"] = budget
    if state.get("ready_only"):
        payload["ready_only"] = True
    elif state.get("offplan_only") or (_OFF_PLAN_ASK.search(source) and not _READY_ONLY_ASK.search(source)):
        payload["offplan_only"] = True
    for bound, value in (state.get("handover_years") or {}).items():
        payload[f"handover_year_{bound}"] = value
    skip = list(state.get("exclude_names") or [])
    if more and catalog_areas:
        skip = [row["location_key"] for page in pages[cursor_start:] for row in page if row.get("location_key")]
    elif more:
        # Dialogue exclusions are bounded. The saved pages cover the entire
        # active search, including results beyond that memory window.
        items = []
        if saved_scope and state.get("action") == "search" and place == saved_scope.get("place"):
            items.extend(row for page in pages[cursor_start:] for row in page)
        if "cursor_start" not in (browse or {}):
            items.extend(getattr(conversation_memory, "active_candidates", None) or [])
        skip = list(dict.fromkeys(skip + [
            str(item.get("name") or "").strip()
            for item in items
            if isinstance(item, dict) and str(item.get("name") or "").strip()
        ]))
    sort = (
        "priciest" if payload.get("max_price") is not None and _NEAR_BUDGET_ASK.search(source)
        else "cheapest" if payload.get("max_price") is not None or state.get("prefer_cheaper")
        else "priciest" if payload.get("min_price") is not None
        else "latest_handover"
    )

    try:
        rows, total, budget_meta = browse_projects_near_budget(
            payload, limit=page_size or state.get("limit") or 10, sort=sort, skip_names=skip or None
        )
    except Exception as exc:
        from psycopg.errors import LockNotAvailable
        from psycopg_pool import PoolTimeout

        if isinstance(exc, (LockNotAvailable, PoolTimeout)):
            logging.getLogger("acot.chat").warning("Project lookup unavailable (%s)", type(exc).__name__)
            result = _fast_answer(question, "Project records are temporarily unavailable. Please try your search again shortly.")
            result["timing_ms"] = {"evidence_lookup_error": True}
            return result
        print(f"dialogue-state search unavailable: {exc}")
        return None
    empty_price_scope = (total == 0 and not rows and not constraint_note and not budget_meta
                         and payload.get("max_price") is not None and state.get("search_budget_operator") in {"lt", "lte"})
    if payload.get("max_price") is not None and state.get("search_budget_operator") in {"lt", "lte"}:
        from app.answers.plan_scope import candidate_cap_rows
        screened = candidate_cap_rows(rows, payload["max_price"], bool(payload.get("exclusive_max_price")))
        if len(screened) != len(rows):
            rows, total, budget_meta = screened, len(screened), None
    withheld = False
    if constraint_note and payload.get("ready_only"):
        from datetime import date

        today = date.today().isoformat()
        screened = []
        for row in rows:
            handover = str(row.get("handover_time") or "")[:10]
            description = str(row.get("description") or "")
            conflicting_type = home_types == ["villa"] and re.search(r"\btownhouses?\b", description, re.I) and not re.search(
                r"\bvillas?\b", description, re.I,
            )
            if (re.fullmatch(r"\d{4}-\d{2}-\d{2}", handover) and handover > today) or conflicting_type:
                withheld = True
                continue
            screened.append(row)
        if withheld:
            rows, total = screened, len(screened)
            constraint_note += "\n\nI left out records where the project description or handover date conflicted with your filters."
    shown_fields = ("name", "developer_name", "community", "sub_community", "price", "price_kind", "last_sold_on",
                    "bedroom_min", "bedroom_max", "status", "handover_time")
    if state.get("search_budget_operator"):
        shown_fields += ("sales_count",)
    cohort = " for the requested bedroom category" if catalog_areas and beds is not None else ""
    if catalog_areas:
        shown_fields += ("id", "key", "location_key", "sale_evidence_scoped")
    record_evidence("project_search_scope", {
        "filters": payload, "matches": total,
        **({"pagination": {"mode": "first_page", "excluded_project_keys": [],
                          "note": "Earlier page exclusions do not apply to this search. Previously shown projects can qualify."}}
           if not catalog_areas and not more and not skip and state.get("search_budget_operator") else {}),
        **({"pagination": {
            "mode": "first_page_after_filter_change",
            "excluded_project_keys": [],
            "previous_pages": cursor_start,
            "note": "Earlier pages remain available for references. Their cursor exclusions do not apply "
                    "to the revised search, so previously shown projects can still qualify.",
        }} if catalog_areas and preserve_browse and not more and cursor_start else {}),
        "price_basis": f"price = median recorded sale price per project{cohort} over the last {RECENT_SALE_MONTHS} months, "
                       "from Dubai Land Department (DLD) registered sale transactions; "
                       "last_sold_on = that project's latest recorded sale",
        "sales_window_months": RECENT_SALE_MONTHS, "live_availability_checked": False,
        # The rows on screen, after ranking: the raw SQL sample is name-ordered and can miss them.
        "shown_projects": [{k: row.get(k) for k in shown_fields if row.get(k) is not None} for row in rows[:15]],
    })
    if not rows:
        where = place or "Dubai"
        if (empty_price_scope and not more and not skip and home_types == ["villa"]
                and payload.get("communities") and not catalog_areas):
            criteria = ", ".join(_applied_filters(payload, beds, None))
            lines = [f"No projects in **{where}** matched the recorded sales filters ({criteria})."]
            try:
                alternatives = _villa_community_alternatives(payload, where)
            except Exception:
                logging.getLogger("acot.chat").exception("Villa alternative lookup failed")
                alternatives = []
                lines.append("The search for alternatives in other communities is temporarily unavailable.")
            if alternatives:
                lines.extend(["", f"**Alternatives outside {where}** with the same filters. "
                              f"Each example shows its median recorded villa sale price over the last {RECENT_SALE_MONTHS} months.", ""])
                lines.extend(f"- **{row['community']}** — {row['name']}, **AED {row['price']:,}**" for row in alternatives)
            lines.extend(["", "These are historical sales. Confirm current asking prices and availability before viewing."])
            turn = _fast_answer(question, "\n".join(lines), question_type="search")
            turn["_empty_budget_lookup"] = (place, payload["max_price"], "lt" if payload.get("exclusive_max_price") else "lte")
            turn["retrieval_result"]["_catalog_page"] = True
            return turn
        if catalog_areas and not more:
            conversation_memory.project_browse = {"scope": state, "pages": pages, "cursor_start": cursor_start}
            filters = ", ".join(_applied_filters(payload, beds, place))
            turn = _fast_answer(
                question,
                f"I found no projects in {where} that match all these filters: {filters}. "
                f"The budget check used median recorded sales over the last {RECENT_SALE_MONTHS} months"
                + (" for the requested bedroom category" if beds is not None else "")
                + ". Current asking prices and availability were not checked.",
                question_type="search",
            )
            turn["retrieval_result"]["_catalog_page"] = True
            return turn
        return {
            **({"_empty_budget_lookup": (place, payload["max_price"],
                                         "lt" if payload.get("exclusive_max_price") else "lte")}
               if empty_price_scope and not more and not skip else {}),
            "question": question,
            "standalone_question": question,
            "question_type": "search",
            "structured_summary": _empty_structured_summary(),
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "search",
                "_catalog_page": not more,
                "structured_data": {"community": [], "projects": [], "sub_communities": []},
                "documents": [],
            },
            "use_fast": True,
            "fast_answer": (
                f"I found no more matching projects for {where} "
                "with the same filters."
                if more
                else (
                    (f"No projects in {where} matched these filters. "
                     if empty_price_scope
                     else f"A matching project in {where} still needs confirmation. ")
                    + ("Filters applied: " + ", ".join(criteria) + ". "
                       if (criteria := _applied_filters(payload, beds, None)) else "")
                    + (f"The price check used median recorded sale prices per project over the last {RECENT_SALE_MONTHS} months. "
                       "Current availability was not checked."
                       if empty_price_scope
                       else f"The price check uses recorded sales from the last {RECENT_SALE_MONTHS} months.")
                    + (f"\n\n{constraint_note}" if constraint_note else
                       " I can confirm the filters in your latest request. I don't have a verified earlier search to compare with them."
                       if _CONSTRAINT_ASK.search(question or "") else "")
                    + (_relax_offer(payload, beds, place) or " Try a nearby area, a higher budget, or fewer filters.")
                )
            ),
            "context": None,
            "small_talk": None,
        }
    summary = _empty_structured_summary()
    summary["projects"] = rows
    summary["catalog_place"] = str(place or "Dubai").strip()
    summary["search_page"] = {"more": more, "ready_only": bool(payload.get("ready_only")), "bedrooms": beds}
    asked = f"{state.get('source_question') or ''} {question or ''}"
    summary["applied_filters"] = _applied_filters(payload, beds, place)
    summary["show_applied_price"] = payload.get("max_price") is not None or payload.get("min_price") is not None
    summary["split_launches"] = bool(payload.get("developers") or _SPLIT_ASK.search(asked))
    if payload.get("offplan_only"):
        from app.answers.turn_resolve import market_today

        today = market_today().isoformat()
        past = [f"{p['name']} ({str(p['handover_time'])[:10]})" for p in rows
                if re.match(r"^\d{4}-\d{2}-\d{2}", str(p.get("handover_time"))) and str(p["handover_time"])[:10] < today]
        constraint_note = (constraint_note or "") + " Handover dates are estimates."
        if past:
            constraint_note += " These estimated dates have passed. Check updated delivery status for " + ", ".join(past) + "."
    if payload.get("waterfront") == "required":
        constraint_note = (constraint_note or "") + " These residential projects mention waterfront living in their descriptions or highlights. Confirm the exact unit's frontage."
    if payload.get("near_area"):
        constraint_note = (constraint_note or "") + f" Projects in {payload['near_area'].title()} are shown first when available. The price and bedroom count are verified. Check school access, family amenities and the actual commute from each building."
    if payload.get("metro"):
        constraint_note = (constraint_note or "") + " Metro distances are straight-line estimates, not walking routes.\n" + "\n".join(
            f"- {p['name']}: {p['metro_station']['km']:.1f} km to {p['metro_station']['station']}"
            for p in rows if p.get("metro_station"))
    if rows and any(str(t).strip().lower().rstrip("s") == "townhouse" for t in payload.get("property_types") or ()):
        constraint_note = (constraint_note or "") + (
            " Dubai Land Department registers townhouse sales as villas, so these are projects whose official"
            " description calls them townhouses; the prices are their recorded villa sales.")
    if constraint_note or _CONSTRAINT_ASK.search(question or ""):
        summary["constraint_note"] = (constraint_note or "").strip() or (
            "**Filters for this search:** " + (", ".join(summary["applied_filters"]) or "none") + "."
        )
    elif catalog_areas and preserve_browse and not more and cursor_start:
        summary["constraint_note"] = "This is the first page with the revised filters. Projects that still qualify can appear again."
        if len(catalog_areas) > 1:
            summary["constraint_note"] += " The total covers the combined search, and this page may show projects from only some selected communities."
    if budget_meta and budget_meta.get("budget_miss"):
        summary["budget_miss"] = True
        summary["asked_max_price"] = budget_meta.get("asked_max_price")
        summary["lowest_price"] = budget_meta.get("lowest_price")
        if summary.get("constraint_note"):
            summary["constraint_note"] = (
                "**The price cap applied to the original search.** The related options shown here exceed it."
            )
        # Show the related page only — keep the miss explanation, not "I found N".
        summary["project_total"] = len(rows)
    else:
        summary["project_total"] = total or len(rows)
    shown = (list(state.get("exclude_names") or []) if catalog_areas else skip) + [
        str(row.get("name") or "").strip() for row in rows if row.get("name")
    ]
    saved = _set_dialogue_state(
        conversation_memory,
        {
            **state,
            "action": "search",
            "catalog_areas": catalog_areas,
            "offplan_only": bool(payload.get("offplan_only")),
            "search_developers": developers if strict_developer else [],
            "exclude_names": [name for name in shown if name],
            "last_result": {"project_total": summary["project_total"]},
            "source_question": state.get("source_question") or question,
        },
        replace=True,
    )
    if conversation_memory is not None and saved and not summary.get("budget_miss"):
        conversation_memory.project_browse = {"scope": saved, "pages": [*pages, [dict(row) for row in rows]]}
        if cursor_start:
            conversation_memory.project_browse["cursor_start"] = cursor_start
        if (browse or {}).get("searches") and browse.get("search_ref"):
            # Keep each sibling's filters and cursor. Store flat snapshots,
            # never a recursive copy of the other searches.
            searches = list(browse["searches"])
            searches[browse["search_ref"] - 1] = dict(conversation_memory.project_browse)
            conversation_memory.project_browse.update(searches=searches, search_ref=browse["search_ref"])
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "_catalog_page": True,
            "structured_data": {
                "community": [],
                "projects": rows,
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": _build_fast_structured_answer(question, summary),
        "context": None,
        "small_talk": None,
    }


_EACH_PLACE_ASK = re.compile(r"\b(?:from|in|for|per)\s+(?:each|every)\s+(?:of\s+(?:the|these|those)\s+)?(?:communit|area|location|place|neighbou?rhood)|\beach\s+(?:communit|area|location)\w*\b", re.I)


def _search_each_area(question, conversation_memory, per_area):
    """"Three projects from each community": the saved multi-community search ranks all places together, so
    one page can come from a single place. Run it once per community with the same filters and merge."""
    state = conversation_memory.get_dialogue_state()
    areas = list(state.get("catalog_areas") or ())
    if state.get("action") != "search" or len(areas) < 2:
        return None
    browse = dict(getattr(conversation_memory, "project_browse", None) or {})
    turns, shown = [], []
    for area in areas:
        conversation_memory.set_dialogue_state({**state, "catalog_areas": [area], "place": area[0], "exclude_names": []})
        turn = _execute_search_from_state(question, conversation_memory, page_size=per_area)
        if turn and turn["structured_summary"].get("projects"):
            turns.append(turn)
            shown += [row.get("name") for row in turn["structured_summary"]["projects"] if row.get("name")]
    conversation_memory.set_dialogue_state({**state, "exclude_names": list(dict.fromkeys(
        [*(state.get("exclude_names") or []), *shown]))})  # keep the multi-community scope for "show more"
    if not turns:
        return None
    rows = [row for turn in turns for row in turn["structured_summary"]["projects"]]
    summary = {**turns[0]["structured_summary"], "projects": rows,
               "project_total": sum(t["structured_summary"].get("project_total") or 0 for t in turns),
               "catalog_place": ", ".join(area[0] for area in areas)}
    missing = [area[0] for area in areas if not any(t["structured_summary"]["catalog_place"] == area[0] for t in turns)]
    if missing:
        summary["constraint_note"] = "No matching projects in " + " or ".join(missing) + " with the same filters."
    # Each community's own page opens with "I found N ... in <community>", so the grouping stays visible;
    # the shared filters / price note are said once, at the end.
    heads, tail = [], ""
    for each in turns:
        head, cut, rest = (re.split(r"(\n\n\*\*(?:Filters applied|Price guide))", each["fast_answer"], maxsplit=1) + ["", ""])[:3]
        heads.append(head.strip())
        tail = (cut + rest) or tail
    last = turns[-1]["structured_summary"].get("catalog_place")
    if last:  # the shared filter line came from the last community's page
        tail = tail.replace(f"in {last}", "in each of " + ", ".join(area[0] for area in areas), 1)
    text = "\n\n".join(heads) + (f"\n\n{summary['constraint_note']}" if summary.get("constraint_note") else "") + tail
    record_evidence("per_community_search", {"per_community_limit": per_area, "communities": [{
        "community": t["structured_summary"].get("catalog_place"),
        "matching_projects": t["structured_summary"].get("project_total"),
        "shown": [row.get("name") for row in t["structured_summary"]["projects"]],
    } for t in turns], "communities_without_matches": missing})
    turn = {**turns[0], "structured_summary": summary, "fast_answer": text}
    turn["retrieval_result"]["structured_data"]["projects"] = rows
    # Earlier pages stay, so "show more" skips everything already on screen.
    conversation_memory.project_browse = {**browse, "scope": conversation_memory.get_dialogue_state(),
                                          "pages": [*(browse.get("pages") or []), [dict(r) for r in rows]]}
    return turn


def _explain_recommend_from_state(question, conversation_memory):
    """Explain on-screen recommend picks from state — no fresh SQL search."""
    from app.answers.recommend import format_explain_on_screen, rank_projects

    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state()
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    items = getattr(conversation_memory, "active_candidates", None) or []
    rows = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("entity_type") or "project").lower() == "project"
        and item.get("name")
    ]
    if len(rows) < 2:
        return None
    ranked = rank_projects(
        rows[:12],
        wanted_beds=state.get("beds"),
        budget_aed=state.get("budget_aed"),
        attach_sales=True,
        goal=state.get("goal"),
    )
    answer = format_explain_on_screen(
        ranked,
        goal=state.get("goal"),
        place=state.get("place"),
        beds=state.get("beds"),
    )
    summary = _empty_structured_summary()
    ordered = []
    by_name = {str(row.get("name") or "").lower(): row for row in rows}
    for item in ranked.get("ranked") or []:
        row = by_name.get(str(item.get("name") or "").lower())
        if row and row not in ordered:
            ordered.append(row)
    summary["projects"] = (ordered or rows)[:3]
    summary["project_total"] = len(summary["projects"])
    summary["recommendation"] = ranked.get("recommendation")
    if state.get("place"):
        summary["catalog_place"] = str(state["place"]).strip()
    return {
        "question": question,
        "standalone_question": state.get("source_question") or question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "structured_data": {
                "community": [],
                "projects": summary["projects"],
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _execute_recommend_from_state(
    question, conversation_memory, *, more: bool = False, mode: str | None = None
):
    """Re-run or explain recommend from dialogue_state slots (Phase 3)."""
    from app.answers.intent_route import classify_intent, goal_for_route
    from app.answers.intent_turns import recommend_data_turn

    if mode == "explain":
        explained = _explain_recommend_from_state(question, conversation_memory)
        if explained is not None:
            return explained
    if hasattr(conversation_memory, "get_dialogue_state"):
        state = conversation_memory.get_dialogue_state()
    else:
        state = getattr(conversation_memory, "dialogue_state", None) or {}
    prior = state.get("source_question") or question
    state_kind = str(state.get("kind") or "").lower() or None
    # After a split, user picked studios/villas → deepen that path, do not
    # re-classify the original conflict question as split again.
    if state_kind == "filtered" and state.get("beds") is not None:
        beds = state.get("beds")
        route = {
            "intent": "recommend",
            "kind": "filtered",
            "subject": state.get("place"),
            "bedrooms": beds,
            "budget_aed": state.get("budget_aed"),
            "source_question": prior,
            # Path choice after a split: studio vs villa product.
            "property_type": (
                "apartment" if beds == 0
                else ("villa" if isinstance(beds, int) and beds >= 3 else None)
            ),
        }
    elif state_kind == "split":
        route = {
            "intent": "recommend",
            "kind": "split",
            "subject": state.get("place"),
            "bedrooms": state.get("beds"),
            "budget_aed": state.get("budget_aed"),
            "source_question": prior,
        }
    else:
        route = classify_intent(prior, None)
        if route.get("intent") != "recommend":
            route = {
                "intent": "recommend",
                "kind": state_kind or "filtered",
                "subject": state.get("place"),
                "bedrooms": state.get("beds"),
                "budget_aed": state.get("budget_aed"),
                "source_question": prior,
            }
        else:
            route = dict(route)
            if state.get("place"):
                route["subject"] = state.get("place")
            if state.get("beds") is not None:
                route["bedrooms"] = state.get("beds")
            if state.get("budget_aed") is not None:
                route["budget_aed"] = state.get("budget_aed")
            if state_kind:
                route["kind"] = state_kind
            route["source_question"] = prior
    if more:
        route["more"] = True
    if state.get("prefer_cheaper"):
        route["prefer_cheaper"] = True
    if state.get("ready_only"):
        route["ready_only"] = True
    if state.get("search_property_type"):
        route["property_type"] = state["search_property_type"]
    if state.get("search_budget_operator"):
        route["search_budget_operator"] = state["search_budget_operator"]
    if isinstance(state.get("focus"), dict):
        route["focus"] = dict(state["focus"])
    # Latest user text can refine family ranking (kids / not towers).
    if str(route.get("kind") or state_kind or "").lower() == "family_areas":
        from app.answers.intent_route import merge_family_area_focus

        route["focus"] = merge_family_area_focus(question, route)
        asked = str(question or "").strip()
        if asked and asked.lower() != str(prior or "").strip().lower():
            from app.answers.intent_route import family_area_focus

            if any(family_area_focus(asked).values()):
                route["source_question"] = asked
    route.setdefault("goal", state.get("goal") or goal_for_route(route))
    return recommend_data_turn(question, conversation_memory, route)


def _execute_dialogue_state(
    question, conversation_memory, *, more: bool = False, mode: str | None = None
):
    """Dispatch the active dialogue_state.action."""
    action = _dialogue_action(conversation_memory)
    if action in {"sales_list", "sales_count"}:
        return _execute_sales_from_state(question, conversation_memory, more=more)
    if action in {"search", "project_count"}:
        # project_count + "show me" → list Dubai projects (same filters/slots).
        if mode == "explain":
            explained = _explain_recommend_from_state(question, conversation_memory)
            if explained is not None:
                return explained
        return _execute_search_from_state(question, conversation_memory, more=more)
    if action == "recommend":
        return _execute_recommend_from_state(
            question, conversation_memory, more=more, mode=mode
        )
    return None


def _show_prior_sales_turn(question, conversation_memory):
    """Legacy bridge: phrase continue → execute from state (Phase 2 prefers resolver)."""
    if not _is_show_prior_sales_ask(question, conversation_memory):
        return None
    if not _prior_sale_query(conversation_memory):
        return None
    more = bool(
        is_show_more(question)
        or wants_more_results(question)
        or (
            _MORE_TRANSACTIONS.search(question or "")
            and not _SHOW_PRIOR_SALES.search(question or "")
        )
    )
    return _execute_sales_from_state(question, conversation_memory, more=more)


_ENGINE_ACTIONS = frozenset({"sales_count", "sales_stat", "sales_list", "rent_stat"})


async def _engine_answer(dld_query, asked, client, memory):
    """dld_query.answer with the shared search state (passed only to an engine that accepts it)."""
    import inspect

    from app.answers.turn_resolve import market_today
    from app.memory.search_state import current as current_search

    extra = {}
    if memory is not None and "search" in inspect.signature(dld_query.answer).parameters:
        extra["search"] = current_search(memory)
    return await dld_query.answer(asked, client.generate_structured, client.generate, market_today(), **extra)


async def _query_engine_turn(question, memory, decision):
    """Records questions (counts, medians, lists, rents) through the one query engine (app/retrieval/dld_query.py):
    the planner's standalone question plus the shared search state become one safe SQL query. None = the older
    handler answers instead."""
    from app.answers.turn_resolve import market_today
    from app.memory.search_state import current as current_search
    from app.retrieval import dld_query

    client = getattr(memory, "llm_client", None)
    if client is None or not hasattr(client, "generate_structured"):
        return None
    asked = decision.get("standalone_question") or question
    from app.memory.search_state import remember_engine_search
    from app.retrieval.evidence_capture import _capture

    receipts = _capture.get()
    seen = len(receipts) if receipts is not None else 0
    try:
        async with asyncio.timeout(45):
            text = await _engine_answer(dld_query, asked, client, memory)
    except Exception:
        logging.getLogger("acot.validation").warning("query engine turn failed", exc_info=True)
        return None
    if not text:
        return None
    # What the engine searched becomes the shared search state, so the next follow-up starts from it.
    spec = next((row["data"].get("spec") for row in reversed((receipts or [])[seen:])
                 if row.get("source") == "dld_query" and isinstance(row.get("data"), dict)), None)
    if spec:
        remember_engine_search(memory, spec)
    turn = _fast_answer(question, text)
    turn["advice_kind"] = "dld_query"
    turn["action_status"] = "verified"
    return turn


def _keep_search_scope(turn, memory, project_name):
    """A detail answer about one of the shown projects keeps the user's search: its figures for that search
    (e.g. 2-bedroom) lead, and the project-wide figures that follow are labelled as all unit sizes."""
    from app.memory.search_state import scoped_figures, scoped_lead

    if not turn or not turn.get("fast_answer") or not project_name:
        return turn
    figures = scoped_figures(memory, project_name)
    if not figures:
        return turn
    record_evidence("search_scope_card", figures)
    turn["fast_answer"] = scoped_lead(figures) + turn["fast_answer"]
    return turn


def _llm_client_from(conversation_memory, components=None):
    """The LLM client behind _llm_generate_from, or None."""
    generate = _llm_generate_from(conversation_memory, components)
    return getattr(generate, "__self__", None)


def _llm_generate_from(conversation_memory, components=None):
    """Shared LLM generate callback for turn/follow-up resolve."""
    client = getattr(conversation_memory, "llm_client", None) if conversation_memory else None
    if client is None and isinstance(components, dict):
        planner = components.get("query_planner")
        client = getattr(planner, "_llm_client", None) if planner else None
    if client is not None and hasattr(client, "generate"):
        return client.generate
    return None


_PROJECT_TURN_SKIP = re.compile(r"\b(?:compar\w*|vs\.?|versus|agents?|brokers?|charts?|graphs?)\b", re.I)
_AMENITY_ASK = re.compile(r"\b(?:amenit\w*|facilit\w*|features?)\b", re.I)
_ON_SCREEN_WORDS = re.compile(r"\b(?:these|those|them|their|each|all|this|it|its)\b", re.I)

_PROJECT_FACTS_PROMPT = """You are ACOT, a Dubai property assistant. Answer the buyer's question about {subject} \
using ONLY the facts below (Prop-AI project details from the developer, and Dubai Land Department sales and \
rent registrations).
- Answer exactly what was asked first. Give a direct sentence for a simple fact, with no extra sections. For a detailed request, introduce the project in one or two short sentences, then group the requested facts into readable sections.
- Budget, bedroom or size-fit questions: compare the buyer's budget or requirement against `layouts`, `sales.by_bedrooms_12m`, `sales.by_bedrooms_all_time`, `sales.min_12m`–`sales.max_12m`, and `rents.by_bedrooms_12m`. Clearly explain which bedroom types and unit sizes (sq ft) fit their budget using exact recorded figures from the Facts (and note clearly if their budget covers all recorded unit sizes or sits above/below them).
- "Starting price" means the lowest layout starting_price_from (developer price). Also give the 12-month median recorded sale when present, labelled as recorded sales.
- Payment plans: list `payment_plans` if present; if absent for a Completed / Secondary Ready project, state that no developer payment plan is on record because the project is completed / secondary ready, and give the recorded price & rent summary instead.
- Floors, building structure, features or amenities: check `building_description`, `floors`, `amenities`, `highlights`, and `project_details`.
- Codes such as "2B+G+M+3P+18+R" describe the building, never bedrooms: B basement levels, G ground floor, P podium levels, a plain number or F upper floors, R roof; M is a mezzanine when it comes before the upper floors and a mechanical floor after them. Write them out in words.
- Period: use the last 12 months unless the buyer asks for all time, the full history or a year; then use `sales.all_time`, `sales.median_all_time`, `sales.by_year`, `sales.by_bedrooms_all_time` or `rents.all_time`. Always say which period a figure covers. When it helps, give both.
- Sales or rent questions: use the sales and rents sections (AED, newest first). Keep the day when an exact date is available, and use Month YYYY when only the month is known.
- If a specific requested field is not in the facts, say that detail is not on record while still sharing the relevant verified project facts you do have. Never invent figures.
- For detailed replies, use short Markdown headings only where they help, such as Project Overview, Sales Performance, Rental Performance or Payment Plans. Under each heading, use short bullets with bold fact labels. Skip empty sections and avoid repeating figures.
- Explain verified prices, sales activity and rents in plain words. Make clear whether a price is a historical sale, a developer starting price or a current asking price. For a project under construction, describe the recorded completion date as a target and label any separate estimate as such. State actual completion only when verified. Preserve exact figures, dates, units, source attribution and material limitations.
- For a full overview, group material gaps in one short note when the facts do not establish items such as layouts, starting prices, amenities or rents.
- Include a short Key Takeaway only if it adds a practical point supported by the supplied facts. Do not add recommendations the facts cannot support. Use AED amounts with thousands separators. Aim for under 240 words when that covers all requested information.

Facts (JSON):
{facts}

Question: {question}"""


def _verified_project_card(project):
    from app.retrieval.propai_catalog import _agent_id

    card = {
        "name": project["name"],
        "community": project.get("master_project") or project.get("area"),
        "developer_name": project.get("developer"),
        "entity_type": "project",
    }
    if project.get("catalog_key"):
        card["key"] = project["catalog_key"]
        card["id"] = _agent_id(project["catalog_key"])
    return card


def _verified_project_reply(question, answer, project):
    return _fast_answer(question, answer, projects=[_verified_project_card(project)], question_type="search")


def _with_project_identity(turn, project):
    if project and project.get("key"):
        identity = {**_verified_project_card(project), "verified_sale_key": project["key"]}
        turn["retrieval_result"]["_project_identity"] = identity
        for rows in (turn["structured_summary"]["projects"], turn["retrieval_result"]["structured_data"]["projects"]):
            if not rows:
                rows.append(dict(identity))
    return turn


def _catalog_only_project_turn(question, name):
    from app.answers.project_facts import project_choice
    from app.retrieval.propai_catalog import catalog_only_project_candidates, community_qualified_project_candidates, latest_sales

    candidates = catalog_only_project_candidates(name)
    if not candidates:
        return None
    project, clarification, _ = project_choice(question, candidates)
    if clarification:
        return _fast_answer(question, clarification)
    if (project.get("status_group") or "").casefold() == "cancelled":
        try:
            alternatives = community_qualified_project_candidates(name)
        except Exception:
            alternatives = []
        if len(alternatives) == 1:
            alternative = alternatives[0]
            place = alternative.get("master_project") or alternative.get("area")
            title = f"If you mean the building in **{place}**, it’s listed as **{alternative['name']}**."
            details = []
            if developer := alternative.get("developer"):
                details.append(f"- Developed by **{' '.join(developer.split())}**.")
            if (alternative.get("status_group") or "").casefold() == "completed":
                completed = alternative.get("completion_date")
                when = f" in {datetime.fromisoformat(str(completed)):%B %Y}" if completed else ""
                details.append(f"- Completed{when}.")
            try:
                sales = latest_sales(project_key=alternative["location_key"], months=12, statistic="median")
            except Exception:
                sales = {}
            if sales.get("value") is not None:
                latest = f" Latest recorded sale: {sales['last_sale']}." if sales.get("last_sale") else ""
                details.append(f"- **AED {sales['value']:,.0f}** median recorded sale price over the past 12 months.{latest}")
            exact = f"The exact **{project['name']}** entry is marked **Cancelled**."
            if developer := project.get("developer"):
                exact += f" Its registered developer is **{' '.join(developer.split())}**."
            return _fast_answer(question, "\n\n".join(part for part in (title, "\n".join(details), exact) if part),
                                projects=[_verified_project_card(alternative), _verified_project_card(project)],
                                question_type="search")
    lines = [f"**{project['name']}** appears in the project register."]
    if developer := project.get("developer"):
        lines.append(f"- **Registered developer:** {' '.join(developer.split())}")
    if status := project.get("status_group") or project.get("development_status"):
        lines.append(f"- **Recorded status:** {status.capitalize()}")
    if usage := project.get("usage"):
        lines.append(f"- **Use:** {usage}")
    if community := project.get("master_project") or project.get("area"):
        lines.append(f"- **Location:** {community}")
    limitation = "I couldn’t verify sales or rental figures for this project."
    if not community:
        limitation = "I couldn’t verify its location, sales, or rental figures."
    answer = lines[0] + ("\n\n" + "\n".join(lines[1:]) if len(lines) > 1 else "") + "\n\n" + limitation
    return _verified_project_reply(question, answer, project)


def _verified_project_sales(question, project, conversation_memory):
    from app.answers.sales_window import sales_window, window_note
    from app.answers.turn_resolve import _parse_month_year
    from app.retrieval.propai_catalog import latest_sales

    name = project["name"]
    window = sales_window(question)
    month, year = _parse_month_year(question)
    if year is not None and month is not None:
        window = {"year": year, "month": month}
    elif month is not None and year is None:
        return _fast_answer(question, f"Which year’s sales for **{name}** would you like?")
    beds = parse_bedrooms(question)
    if len(beds) > 1:
        return _fast_answer(question, f"Which bedroom count should I show sales for in **{name}**?")
    try:
        payload = latest_sales(project_key=project["key"], bedrooms=beds[0] if beds else None,
                               limit=_parse_sale_limit(question) or _TRANSACTION_PAGE_SIZE, **window)
    except Exception as exc:
        print(f"verified project sales unavailable: {exc}")
        return _fast_answer(question, f"I couldn’t check sales for **{name}** right now. Please try again.")
    community = project.get("master_project") or project.get("area")
    label = name + (f" in {community}" if community else "") + (f" ({_bed_label(beds[0])})" if beds else "")
    return _transaction_reply(question, _format_transactions([name], payload, label=label) + window_note(window),
                              payload.get("sales") or [], conversation_memory=conversation_memory)


async def _knowledge_turn(question, conversation_memory, components=None):
    """Feature, lifestyle and description questions across projects ("JVC projects with a padel court",
    "which projects suit a family", "post-handover payment plans in JVT"): hybrid search over rag.chunks,
    an answer grounded only in those passages, then the number check. None = let the old path answer."""
    from app.answers.intent_route import extract_place
    from app.answers.project_facts import has_unverified_numbers
    from app.retrieval import knowledge_search as ks

    if not ks.enabled() or not ks.is_knowledge_question(question):
        return None
    generate = _llm_generate_from(conversation_memory, components)
    if generate is None:
        return None
    # Place from the question itself, or from a standalone rewrite of a follow-up ("which suits a family" after a
    # JVC list); never from leftover dialogue state, which is how stale answers repeat.
    standalone = question
    place = extract_place(question)
    understood = getattr(conversation_memory, "last_understanding", None) or {}
    if place is None and understood.get("task_relation") in {"continue", "switch", "review"}:
        # Stage 1 already rewrote the follow-up; no second model call.
        standalone = understood.get("standalone_question") or question
        place = extract_place(standalone)
    elif place is None and not understood and getattr(conversation_memory, "turns", None):
        try:
            standalone = await conversation_memory.rewrite_question(question) or question
        except Exception:
            standalone = question
        place = extract_place(standalone)
    rows = await asyncio.to_thread(ks.search, standalone, place=place, limit=8)
    if not rows and place:
        rows = await asyncio.to_thread(ks.search, question, limit=8)
    if not rows:
        return None
    passages = ks.format_passages(rows)
    # The answer check verifies claims against this receipt; its source must match advice_kind.
    record_evidence("knowledge", {"question_used": standalone, "place_filter": place, "passages": [
        {"n": i, "project": r["project_name"], "area": r["master"] or r["area"], "type": r["chunk_type"], "text": r["text"]}
        for i, r in enumerate(rows, 1)]})
    try:
        answer = (await generate(ks.KNOWLEDGE_PROMPT.format(passages=passages, question=standalone.strip())) or "").strip()
    except Exception as exc:
        logging.getLogger("acot.knowledge").warning("Knowledge answer failed (%s)", type(exc).__name__)
        return None
    if not answer or has_unverified_numbers(answer, passages, question):
        logging.getLogger("acot.knowledge").warning("Knowledge answer rejected: unverified numbers")
        return None
    web = any(r["source"] == "web" for r in rows)
    answer += "\n\n_Source: project records on file" + (" and developer websites" if web else "") + "._"
    turn = _fast_answer(question, answer, question_type="search")
    turn["documents"] = ks.as_documents(rows)
    turn["advice_kind"] = "knowledge"
    return turn


_THERE_REF = re.compile(r"\b(?:there|over there|in (?:them|those|these)|(?:those|these|the same|that|this) "
                        r"(?:areas?|communit(?:y|ies)|places?|locations?|neighbou?rhoods?))\b", re.I)


def _areas_from_previous_answer(question, conversation_memory):
    """Catalog areas named in the last answer, when the buyer points back at them ("there", "those areas")."""
    if not _THERE_REF.search(question or ""):
        return []
    try:
        turns = (conversation_memory.context() or {}).get("recent_turns") or []
    except Exception:
        return []
    if not turns:
        return []
    from app.answers.area_comparison import areas_in
    from app.retrieval.propai_catalog import exact_catalog_area

    found = []
    for name in areas_in(str(turns[-1].get("answer") or ""))[:5]:
        area = exact_catalog_area(name)
        if area and area[0].casefold() not in {a[0].casefold() for a in found}:
            found.append(area)
    return found


_COMMUNITY_HANDOVER_ASK = re.compile(r"\b(?:hand\s*over|handovers?|handing\s+over|complet\w*|deliver\w*|ready\s+(?:date|by|when))\b", re.I)
_COMMUNITY_PLAN_ASK = re.compile(r"\b(?:payment\s+plans?|instal(?:l)?ments?|down\s*payment|post[-\s]handover)\b", re.I)


def _plan_share(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return f"{number * 100:.0f}%" if 0 <= number <= 1 else None


def _shown_payment_plans_turn(question, rows):
    """Recorded payment plans for the projects on screen, each from its own project record (or said to be missing)."""
    from app.retrieval.propai_catalog import project_payment_plans

    found, lines = [], []
    for row in rows[:10]:
        key = row.get("key") or row.get("location_key")
        name = row.get("name") or key
        if not key and not name:
            continue
        record = project_payment_plans(project_key=key, name=None if key else name) or {}
        plans = [plan for plan in record.get("payment_plans") or [] if isinstance(plan, dict)]
        found.append({"project": name, "key": key, "payment_plans": plans})
        if not plans:
            lines.append(f"- **{name}**: no payment plan on record.")
            continue
        parts = []
        for plan in plans[:2]:
            bits = [f"**{plan['payment_plan']}**" if plan.get("payment_plan") else None]
            for field, label in (("down_payment", "down payment"), ("pre_handover", "before handover"),
                                 ("on_handover", "on handover"), ("post_handover", "after handover")):
                if (pct := _plan_share(plan.get(field))) is not None and not (field == "post_handover" and pct == "0%"):
                    bits.append(f"{pct} {label}")
            parts.append(", ".join(bit for bit in bits if bit))
        lines.append(f"- **{name}**: " + "; ".join(dict.fromkeys(parts)) + ".")  # identical records once
    if not found:
        return None
    record_evidence("project_payment_plans", {"projects": found})
    with_plan = sum(1 for item in found if item["payment_plans"])
    lead = (f"Recorded payment plans for the {len(found)} projects shown ({with_plan} with a plan on record):"
            if with_plan else "None of the projects shown has a payment plan on record.")
    answer = "\n".join([lead, "", *lines, "",
                        "Payment plans come from developer records and can change; confirm the current plan with the developer before you pay."])
    turn = _fast_answer(question, answer)
    turn["action_status"] = "verified"
    return turn


def _named_in_recent_turns(conversation_memory, name):
    """True when an earlier turn of this conversation named it (the planner's follow-up target is grounded)."""
    try:
        turns = (conversation_memory.context() or {}).get("recent_turns") or []
    except Exception:
        return False
    needle = re.sub(r"\s+", " ", str(name or "")).strip().casefold()
    return bool(needle) and any(needle in json.dumps(turn, ensure_ascii=False, default=str).casefold() for turn in turns)


def _community_project_detail_turn(question, conversation_memory, area, text):
    """Handover or payment plan asked of a community: answer per project inside it, never as one project."""
    label, level = area
    if _COMMUNITY_HANDOVER_ASK.search(text or ""):
        from app.answers.turn_resolve import state_updates_from_resolution

        state = state_updates_from_resolution({"action": "search", "place": label})
        state.update(action="search", place=label, catalog_place_level=level, source_question=question,
                     exclude_names=[], offset=0, last_result=None)
        _set_dialogue_state(conversation_memory, state, replace=True)
        return _execute_search_from_state(
            question, conversation_memory,
            constraint_note=f"**{label}** is a community, so each project inside it has its own handover date. "
                            "The dates below are per project; handover dates are developer estimates.")
    if _COMMUNITY_PLAN_ASK.search(text or ""):
        from app.retrieval.propai_catalog import fetch

        try:
            rows = fetch("select name from public.propai_projects where master_project ilike %s or area ilike %s "
                         "order by name limit 6", (label, label))
        except Exception:
            rows = []
        names = [row["name"] for row in rows if row.get("name")]
        examples = f" Projects on record there include {', '.join('**' + n + '**' for n in names[:5])}." if names else ""
        turn = _fast_answer(question, f"**{label}** is a community, and payment plans are set separately for each project in it, "
                                      f"so there is no single payment plan for {label}.{examples} "
                                      "Tell me which project and I will show its recorded payment plan.")
        turn["action_status"] = "clarification"
        return turn
    return None


async def _named_project_turn(question, conversation_memory, components=None, *, decision=None):
    """A question that names one project, or asks amenities of the projects on screen.

    Runs before the on-screen / follow-up handlers so "starting price of Serenz by Danube" answers
    Serenz instead of re-listing the last browse. Facts: Prop-AI details (amenities, layouts,
    payment plan) plus that project's own sales and rents.
    """
    from app.retrieval.hybrid.question_text import comparison_pair
    from app.answers.project_facts import (
        asks_for_project_sales, explicit_fact_subject, has_direct_amenity_evidence, has_unverified_numbers,
        project_choice, resolve_project_fact_reference, verified_fact_answer, verified_project_overview,
    )
    from app.retrieval.project_hyde import (
        format_project_text_evidence, is_project_content_question, project_text_evidence,
    )
    from app.retrieval.propai_catalog import (
        _id_index, exact_catalog_area, exact_project_candidates, is_outside_dubai, place_named,
        project_fact_sheet, project_mention_candidates,
    )

    entities = getattr(conversation_memory, "active_entities", None) or {}
    sale_projects = getattr(conversation_memory, "last_sale_projects", None) or []
    project_name = sale_projects[0].get("name") if len(sale_projects) == 1 else entities.get("project")
    text = resolve_project_fact_reference(question or "", project_name)
    decision = decision or {}
    planned_name = decision.get("project") if (decision.get("subject") == "named_project"
                                                or decision.get("requested_action") == "search") else None
    focus = _focused_project_reference(conversation_memory, decision, text)
    use_plan = planned_name and (planned_name.casefold() in text.casefold() or focus
                                 or (decision.get("task_relation") == "continue"
                                     and _named_in_recent_turns(conversation_memory, planned_name)))
    asked_name = planned_name if use_plan else explicit_fact_subject(text)
    if _PROJECT_TURN_SKIP.search(text) or (not asked_name and comparison_pair(text)):
        return None
    llm_generate = _llm_generate_from(conversation_memory, components)
    content_lookup = is_project_content_question(text)
    if llm_generate is None and not asked_name and not content_lookup and not _DEFINITIONAL_ASK.match(text):
        return None
    try:
        candidates = await asyncio.to_thread(exact_project_candidates, asked_name) if use_plan else []
        if not candidates and not focus:
            candidates = await asyncio.to_thread(project_mention_candidates, text)
    except Exception:
        if asked_name:
            return _fast_answer(text, "I couldn’t verify that project right now. Please try again.")
        return None
    if asked_name and not asks_for_project_sales(text):
        bare_name = re.split(r"\s+in\s+", asked_name, maxsplit=1, flags=re.I)[0]
        exact_names = {
            re.sub(r"[^a-z0-9]+", "", value.casefold())
            for value in (asked_name, bare_name)
        }
        candidates = [candidate for candidate in candidates
                      if re.sub(r"[^a-z0-9]+", "", candidate["name"].casefold()) in exact_names]
        if not candidates and not focus:
            try:
                candidates = await asyncio.to_thread(exact_project_candidates, bare_name)
            except Exception:
                return _fast_answer(text, "I couldn’t check that project right now. Please try again.")
    project = None
    if focus:
        candidates = [row for row in candidates if row.get("key") == focus["verified_sale_key"]]
    if candidates:
        community = _explicit_project_community(decision, text) if use_plan else None
        choice_scope = {"community": community} if community else {}
        project, clarify, communities = await asyncio.to_thread(project_choice, text, candidates, **choice_scope)
        if clarify:
            if communities and conversation_memory is not None:
                conversation_memory.pending_project_choice = {"question": text, "communities": communities}
            return _fast_answer(text, clarify)
        if asks_for_project_sales(text):
            return await asyncio.to_thread(_verified_project_sales, text, project, conversation_memory)
        targets = [(project["name"], project["key"])]
    elif asked_name:
        if asked_name.casefold() == "dubai":
            return None
        if area := await asyncio.to_thread(exact_catalog_area, asked_name):
            # A community, not one project: per-project details are answered for the projects inside it.
            return await asyncio.to_thread(_community_project_detail_turn, question, conversation_memory, area, text)
        if not asks_for_project_sales(text):
            catalog_turn = await asyncio.to_thread(_catalog_only_project_turn, text, bare_name)
            if catalog_turn is not None:
                return catalog_turn
        if asks_for_project_sales(text) and (is_outside_dubai(asked_name) or (
            re.search(r"\b(?:sales|transactions)(?:\s+details)?\s+in\b", text, re.I)
            and await asyncio.to_thread(place_named, asked_name)
        )):
            return None  # The area sales handler owns requests for a wider place.
        return _fast_answer(text, f'I couldn’t verify a project called **{asked_name}**. Can you confirm its full name and community?')
    elif _AMENITY_ASK.search(text) and _ON_SCREEN_WORDS.search(text):
        ids = await asyncio.to_thread(_id_index)
        targets = [
            (item["name"], ids.get(str(item.get("id") or "")))
            for item in _active_projects(conversation_memory)[:8]
        ]
        targets = [(name, key) for name, key in targets if key]
        if not targets:
            return None
    else:
        return None

    if project and asked_name and not re.search(r"\b(?:starting price|amenit(?:y|ies)|have|offer\w*|layouts?)\b", text, re.I):
        answer = verified_fact_answer(text, project, {})
        if answer:
            return _with_project_identity(_verified_project_reply(text, answer, project), project)

    if llm_generate is None and not (project and (asked_name or content_lookup)):
        if project:
            return await asyncio.to_thread(_project_detail_turn, text, conversation_memory, project["name"], project.get("catalog_key"))
        return None

    facts = {}
    for name, key in targets:
        sheet = await asyncio.to_thread(project_fact_sheet, key)
        if len(targets) > 1:
            sheet = {k: sheet[k] for k in ("executive_summary", "amenities", "highlights", "project_details") if k in sheet}
        facts[name] = sheet or {"note": "nothing on record"}
    record_evidence("project_fact_sheets", facts)
    if project:
        sheet = facts[project["name"]]
        if overview := verified_project_overview(text, project, sheet):
            turn = await asyncio.to_thread(
                _project_detail_turn, text, conversation_memory, project["name"], project.get("catalog_key"),
            )
            if turn and turn["structured_summary"].get("projects"):
                turn["fast_answer"] = overview
                return _with_project_identity(turn, project)
            return _with_project_identity(_verified_project_reply(text, overview, project), project)
        verified = verified_fact_answer(text, project, sheet) if asked_name else None
        if content_lookup and not (verified and has_direct_amenity_evidence(text, sheet)):
            retriever = (components or {}).get("pgvector_retriever")
            evidence = await project_text_evidence(text, project, sheet, getattr(retriever, "embedding_model", None), llm_generate)
            if evidence:
                record_evidence("project_document_passages", evidence)
                answer = format_project_text_evidence(text, project["name"], evidence)
                return _with_project_identity(_verified_project_reply(text, answer, project), project)
            if not verified:
                verified = f"I couldn’t verify that detail for **{project['name']}** from the available project descriptions."
        if verified:
            return _with_project_identity(_verified_project_reply(text, verified, project), project)
    subject = targets[0][0] if len(targets) == 1 else "the projects on screen"
    if llm_generate is None:
        return _fast_answer(text, f"I don’t have confirmed details to answer that about **{subject}**.")
    facts_text = json.dumps(facts, default=str, ensure_ascii=False)[:24000]
    prompt = _PROJECT_FACTS_PROMPT.format(
        subject=subject, question=text.strip(),
        facts=facts_text,
    )
    try:
        answer = (await llm_generate(prompt) or "").strip()
    except Exception as exc:
        print(f"named project answer failed: {exc}")
        answer = ""
    if not answer or has_unverified_numbers(answer, facts_text + "\n" + subject, text):
        missing = f"I couldn’t verify enough details to answer that about **{subject}**."
        if len(targets) == 1 and project:
            turn = await asyncio.to_thread(_project_detail_turn, text, conversation_memory, targets[0][0], project.get("catalog_key"))
            if turn is not None:
                turn["fast_answer"] = missing
                return _with_project_identity(turn, project)
        return _verified_project_reply(text, missing, project) if project else _fast_answer(text, missing)
    if len(targets) == 1:
        turn = await asyncio.to_thread(_project_detail_turn, text, conversation_memory, targets[0][0],
                                       project.get("catalog_key") if project else None)
        if turn is None:
            turn = _fast_answer(text, answer, question_type="search")
        turn["fast_answer"] = answer
        return _with_project_identity(turn, project)
    return _fast_answer(text, answer, projects=_active_projects(conversation_memory)[:8], question_type="search")


async def _dialogue_followup_turn(question, conversation_memory, components=None):
    """Phase 2: continue the active task from dialogue_state (LLM resolve + execute)."""
    from app.answers.followup_resolve import (
        apply_followup,
        looks_like_state_followup,
        resolve_followup,
    )
    from app.answers.query_rewrite import is_fresh_filtered_browse

    if conversation_memory is None or is_fresh_filtered_browse(question):
        return None
    # Casual speech never continues a sticky recommend/search task.
    try:
        from app.answers.turn_act import is_casual_speech

        if is_casual_speech(question):
            return None
    except Exception:
        pass
    # Compare / best-of-shown about live cards is a new turn — never sticky afford.
    if _on_screen_compare_or_pick(question, conversation_memory):
        return None
    state = (
        conversation_memory.get_dialogue_state()
        if hasattr(conversation_memory, "get_dialogue_state")
        else getattr(conversation_memory, "dialogue_state", None)
    )
    if not looks_like_state_followup(question, state):
        return None
    # Intent-shifting chips/asks after another task are new turns — never a
    # sticky search/recommend patch (e.g. agents chip → "200 projects in JVC").
    prior_action = str((state or {}).get("action") or "")
    asked = question or ""
    if re.search(r"\b(?:agents?|brokers?)\b", asked, re.I) and prior_action not in {
        "agents", "",
    }:
        return None
    if re.search(
        r"\b(?:transactions?|transcations?|(?:recent|latest)\s+sales?|sale history)\b",
        asked,
        re.I,
    ) and prior_action not in {"sales_list", "sales_count", "sales_stat", ""}:
        return None

    resolve_started = time.perf_counter()
    resolution = await resolve_followup(
        question, state, llm_generate=None
    )
    resolve_ms = _elapsed_ms(resolve_started)
    if resolution and resolution.get("kind") == "clarify_place":
        return _fast_answer(
            question, f'Can you confirm the exact area name for **{resolution["place"]}**?'
        )
    if not resolution or resolution.get("kind") != "continue":
        return None
    if (
        resolution.get("mode") == "rerun"
        and not resolution.get("more")
        and not resolution.get("patch")
        and str(resolution.get("action") or prior_action) == prior_action
    ):
        # Same task, nothing changed: running it again only repeats the last answer.
        return None
    new_state = apply_followup(state, resolution)
    if not new_state:
        return None
    filters_changed = any(
        new_state.get(key) != state.get(key)
        for key in ("place", "beds", "budget_aed", "strict_budget", "ready_only", "month", "year")
    )
    if filters_changed:
        _reset_market_references(conversation_memory, new_state.get("place"))
    if hasattr(conversation_memory, "set_dialogue_state"):
        conversation_memory.set_dialogue_state(new_state)
    else:
        conversation_memory.dialogue_state = new_state
    turn = await asyncio.to_thread(
        _execute_dialogue_state,
        question,
        conversation_memory,
        more=bool(resolution.get("more")) and not filters_changed,
        mode=resolution.get("mode"),
    )
    if isinstance(turn, dict):
        timing = dict(turn.get("timing_ms") or {})
        timing["followup_resolve"] = resolve_ms
        turn["timing_ms"] = timing
    return turn


def _route_from_turn_resolution(resolution: dict, question: str | None = None) -> dict:
    """Build a recommend route dict from Phase 5 turn resolution."""
    from app.answers.intent_route import (
        goal_for_route,
        merge_family_area_focus,
    )

    if resolution.get("route") and isinstance(resolution["route"], dict):
        route = dict(resolution["route"])
    else:
        route = {
            "intent": "recommend",
            "kind": resolution.get("kind") or "filtered",
            "subject": resolution.get("place"),
            "bedrooms": resolution.get("beds"),
            "budget_aed": resolution.get("budget_aed"),
            "source_question": resolution.get("source_question"),
        }
    route.setdefault("intent", "recommend")
    if resolution.get("place"):
        route["subject"] = resolution["place"]
    if resolution.get("beds") is not None:
        route["bedrooms"] = resolution["beds"]
    if resolution.get("budget_aed") is not None:
        route["budget_aed"] = resolution["budget_aed"]
    if resolution.get("home_type") is not None:
        route["property_type"] = resolution["home_type"]
    if resolution.get("purpose") is not None:
        route["purpose"] = resolution["purpose"]
    if resolution.get("ready_only") is not None:
        route["ready_only"] = resolution["ready_only"]
    if resolution.get("search_budget_operator"):
        route["search_budget_operator"] = resolution["search_budget_operator"]
    if resolution.get("kind"):
        route["kind"] = resolution["kind"]
    if resolution.get("general_area_shortlist"):
        route["general_area_shortlist"] = True
    route["source_question"] = (
        resolution.get("source_question") or route.get("source_question")
    )
    route["goal"] = resolution.get("goal") or goal_for_route(route)
    # LLM resolve omits focus — attach family ranking flags from the user text.
    if str(route.get("kind") or "").lower() == "family_areas":
        if isinstance(resolution.get("focus"), dict):
            route["focus"] = resolution["focus"]
        route["focus"] = merge_family_area_focus(
            question or route.get("source_question"),
            route,
        )
    return route


async def _understood_turn(question, conversation_memory, components=None, *, semantic_resolution=None, interpreted=False):
    """Phase 5–7: understand → confidence gate → state → execute.

    Confident search / sales / project_count / recommend run on SQL/tools.
    Weak understanding clarifies once instead of guessing.
    Other actions fall through to specialized paths (agents, predict, agent LLM).
    """
    from app.answers.clarify import clarify_turn_payload, should_clarify
    from app.answers.query_rewrite import is_fresh_filtered_browse
    from app.answers.turn_resolve import resolve_turn, state_updates_from_resolution

    if semantic_resolution is None and not interpreted:
        compare_early = await asyncio.to_thread(_compare_shown_turn, question, conversation_memory)
        if compare_early is not None:
            return compare_early
        shortlist_early = await asyncio.to_thread(_shortlist_recommend_turn, question, conversation_memory)
        if shortlist_early is not None:
            return shortlist_early
        from app.answers.area_comparison import parse_area_comparison

        area_pair = parse_area_comparison(question)
        if area_pair:
            return await asyncio.to_thread(_area_pair_turn, question, *area_pair)
        from app.retrieval.hybrid.question_text import comparison_pair

        if comparison_pair(question):
            return None

    resolve_started = time.perf_counter()
    if semantic_resolution is not None:
        resolution = semantic_resolution
    else:
        llm_generate = None if interpreted else _llm_generate_from(conversation_memory, components)
        resolution = await resolve_turn(question, conversation_memory, llm_generate=llm_generate)
    resolve_ms = _elapsed_ms(resolve_started)
    if not resolution:
        return None

    def _stamp_resolve(turn):
        if not isinstance(turn, dict):
            return turn
        timing = dict(turn.get("timing_ms") or {})
        timing["turn_resolve"] = resolve_ms
        timing.setdefault("resolve_source", resolution.get("source"))
        turn["timing_ms"] = timing
        return turn

    if resolution.get("action") == "small_talk" and _classify_small_talk(question) is None:
        # Small talk without a known greeting/thanks/identity reply ("tell me a joke") is an off-topic message:
        # the general writer answers it, never a project-name lookup.
        resolution = {**resolution, "action": "general"}
    if components is not None:
        # Later fallbacks read this: a guidance/general question must reach the agent, not a project list.
        components["_resolved_action"] = resolution.get("action")
    if resolution.get("action") == "sales_list" and resolution.get("project_refs"):
        return _stamp_resolve(await asyncio.to_thread(
            _transaction_turn, question, conversation_memory, projects=resolution["project_refs"]
        ))
    if resolution.get("action") == "handovers":
        return _stamp_resolve(
            await asyncio.to_thread(_handover_turn, question, resolution, conversation_memory)
        )
    if resolution.get("action") in {"guidance", "local_amenity"}:
        from app.retrieval.web_context import web_answer

        place = resolution.get("place")
        found = await asyncio.to_thread(web_answer, question, place)
        if found:
            record_evidence("web_sources", found.get("sources") or found.get("documents") or [])
            return _stamp_resolve(_fast_answer(question, found["text"]))
        if resolution["action"] == "local_amenity":
            return _stamp_resolve(_fast_answer(
                question,
                f"I couldn't verify that local information{_where(place)}. "
                "If you have a particular development in mind, I can check the amenities recorded for it.",
            ))
    direct = {
        "predict": _predict_turn,
        "rent_stat": _rent_stat_turn, "area_market": _area_market_turn,
        "area_rank": _area_rank_turn, "top_projects": _top_projects_turn,
    }.get(resolution.get("action"))
    if direct is not None:
        turn = await asyncio.to_thread(direct, question, resolution)
        if turn is not None:
            place = resolution.get("place") or ""
            named = extract_place(question) or ""
            if place.casefold() == named.casefold() and named.casefold() not in {"", "dubai"}:
                turn.setdefault("retrieval_result", {})["community_name"] = place
            if resolution.get("action") == "predict" and place.casefold() not in {"", "dubai"}:
                _set_dialogue_state(conversation_memory, {
                    "action": "predict", "place": place, "source_question": question,
                }, replace=True)
            return _stamp_resolve(turn)
    if resolution.get("action") == "sales_count" and str(resolution.get("place") or "dubai").strip().lower() == "dubai" \
            and (resolution.get("month") or resolution.get("year")):
        # "How many sold in Dubai in October?" is a citywide count, not a reason to ask for an area.
        from datetime import date
        from app.retrieval.propai_catalog import count_sales

        month, year = resolution.get("month"), resolution.get("year") or date.today().year
        counted = await asyncio.to_thread(count_sales, None, resolution.get("beds"), year, month)
        when = date(year, month, 1).strftime("%B %Y") if month else str(year)
        return _stamp_resolve(_fast_answer(
            question,
            f"There were **{counted['count']:,}** recorded {_beds_label(resolution.get('beds'))}property sales in "
            f"Dubai in {when} (all property types, Dubai Land Department records).",
        ))
    if resolution.get("action") == "project_detail" and resolution.get("project"):
        turn = await asyncio.to_thread(
            _project_detail_turn, question, conversation_memory, resolution["project"]
        )
        if turn is not None:
            return _stamp_resolve(turn)

    if resolution.get("action") == "data_freshness":
        fresh = await asyncio.to_thread(_data_freshness_turn, question, True)
        if fresh is not None:
            return _stamp_resolve(fresh)

    # Aggregates (cheapest / highest / average sale) go to the exact SQL handler.
    if resolution.get("action") == "sales_stat":
        stat = resolution.get("stat")
        if resolution.get("source") == "contextual":
            if stat == "average":
                stat = "mean"
            if stat not in {"highest", "cheapest", "median", "mean"}:
                return _stamp_resolve(_fast_answer(question, "I can’t verify that sale-price statistic with the supported records view."))
            if (resolution.get("year") or resolution.get("month")) and stat in {"highest", "cheapest"}:
                return _stamp_resolve(_fast_answer(question, "I can’t verify that extreme sale for the requested calendar period in this view."))
        stat_slots = {
            "stat": stat,
            "project": resolution.get("project"),
            "place": resolution.get("place"),
            "beds": resolution.get("beds"),
            "months": resolution.get("months"),
        }
        if resolution.get("source") == "contextual" and type(resolution.get("year")) is int and 1900 <= resolution["year"] <= 2100:
            stat_slots.update(year=resolution["year"], month=resolution.get("month"))
        stat_turn = await asyncio.to_thread(
            _cheapest_or_stat_turn, question, conversation_memory, stat_slots
        )
        if stat_turn is not None:
            return _stamp_resolve(stat_turn)

    # On-screen project cards beat a place-less sales clarify ("transaction details").
    # The LLM may label a bare "transaction details" as clarify/general; the
    # on-screen project still answers it.
    if resolution.get("subject") != "area" and resolution.get("action") in {"sales_list", "clarify", "general", "search", None} and (
        _TRANSACTION.search(question or "")
    ):
        on_screen = _transaction_subject(question, conversation_memory)
        if on_screen:
            return _stamp_resolve(
                await asyncio.to_thread(
                    _transaction_turn, question, conversation_memory
                )
            )

    # Live project cards / deixis give agents a place before the clarify gate.
    if resolution.get("action") == "agents" and not resolution.get("place"):
        live_place = _broker_place(question, conversation_memory)
        if live_place:
            from app.answers.clarify import score_confidence

            resolution = {**resolution, "place": live_place}
            resolution["confidence"] = score_confidence(resolution, question)

    # Attribute chips about on-screen projects beat a wrong clarify/search.
    # ("Who is the developer of each of these projects?")
    if resolution.get("action") == "attribute" and resolution.get("subject") == "shown_projects":
        attribute = resolution.get("attribute")
        if attribute in {"developer", "price", "handover", "bedrooms", "amenities", "status", "size"}:
            # Use the validated field to execute an attribute request without reclassifying its wording.
            shown = _shown_attribute_response(
                f"What are their {attribute}?", conversation_memory, {}, time.perf_counter(), None
            )
            if shown is not None:
                shown["question"] = question
                return _stamp_resolve(shown)
    if resolution.get("action") in {"attribute", "clarify", "search", "general"}:
        shown_early = _shown_attribute_response(
            question, conversation_memory, {}, time.perf_counter(), None
        )
        if shown_early is not None:
            return _stamp_resolve(shown_early)

    if resolution.get("action") == "search" and not resolution.get("place"):
        # "Show me villas there": "there" is the community or communities named in the previous answer.
        there = await asyncio.to_thread(_areas_from_previous_answer, question, conversation_memory)
        if len(there) == 1:
            resolution = {**resolution, "place": there[0][0]}
        elif len(there) > 1:
            from app.answers.buyer_context import property_type_value

            prior = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
            state = state_updates_from_resolution({**resolution, "place": there[0][0]})
            state.update(action="search", place=" or ".join(name for name, _ in there), catalog_areas=tuple(there),
                         catalog_place_level=None, exclude_names=[], offset=0, last_result=None,
                         source_question=question)
            home = resolution.get("property_type") or resolution.get("home_type")
            if home and home != "any":
                state["search_property_type"] = property_type_value(home) if callable(property_type_value) else home
            if prior.get("budget_aed") and state.get("budget_aed") is None:
                state.update(budget_aed=prior["budget_aed"], strict_budget=prior.get("strict_budget", False),
                             search_budget_operator=prior.get("search_budget_operator"))
            _set_dialogue_state(conversation_memory, state, replace=True)
            return _stamp_resolve(await asyncio.to_thread(
                _execute_search_from_state, question, conversation_memory,
                constraint_note="I searched the communities from my previous answer: "
                                + ", ".join(name for name, _ in there) + "."))

    # Phase 7: ask before guessing when slots/confidence are weak.
    if should_clarify(resolution, question):
        updates = state_updates_from_resolution(
            {**resolution, "pending_action": resolution.get("action"), "action": "clarify"}
        )
        _set_dialogue_state(conversation_memory, updates, replace=True)
        return _stamp_resolve(clarify_turn_payload(question, resolution))

    action = resolution.get("action")
    # Leave these to existing specialized turns / agent.
    if action in {
        None, "general", "small_talk", "predict", "guidance",
    }:
        return None

    updates = state_updates_from_resolution(resolution)

    # Top agents / brokers for a community — never fall through to project browse.
    if action == "agents":
        _set_dialogue_state(conversation_memory, updates, replace=True)
        return _stamp_resolve(
            await asyncio.to_thread(_broker_turn, question, conversation_memory)
        )

    # Developer / price / handover of the projects already on screen (or last sales).
    if action == "attribute":
        shown = _shown_attribute_response(
            question, conversation_memory, {}, time.perf_counter(), None
        )
        if shown is not None:
            return _stamp_resolve(shown)
        return None

    if action == "developer_rank":
        return _stamp_resolve(
            await asyncio.to_thread(_developer_rank_turn, question)
        )

    place = str(resolution.get("place") or "").strip().lower()
    # Every project count (per area, per developer, off-plan / ready) uses the same counter, so wordings agree.
    if action == "project_count" and (
        place not in {"", "dubai"} or resolution.get("developer") or resolution.get("kind") in {"off_plan", "ready"}
    ):
        from app.retrieval.propai_catalog import count_projects

        status = resolution.get("kind")
        n = await asyncio.to_thread(count_projects, resolution.get("place"), resolution.get("developer"), status)
        label = {"off_plan": "off-plan ", "ready": "ready (completed) "}.get(status, "")
        by = f" by {resolution['developer']}" if resolution.get("developer") else ""
        _set_dialogue_state(conversation_memory, {**updates, "action": "project_count"}, replace=True)
        return _stamp_resolve(_fast_answer(
            question,
            f"There are **{n:,}** {label}residential projects{by}{_where(resolution.get('place'))} in our "
            "Dubai Land Department project records. Say **show me** if you want the list.",
        ))
    if action == "project_count" and place in {"", "dubai"}:
        return _stamp_resolve(
            await asyncio.to_thread(
                _project_count_turn, question, conversation_memory, True
            )
        )
    # A count in one community ("how many projects in Dubai Hills") runs the search
    # executor below, which answers "I found N projects in X" for every wording.

    if action == "recommend":
        from app.answers.intent_turns import recommend_data_turn

        route = _route_from_turn_resolution(resolution, question=question)
        if route.get("focus"):
            updates = {**updates, "focus": route["focus"]}
        _set_dialogue_state(conversation_memory, updates, replace=True)
        turn = await asyncio.to_thread(
            recommend_data_turn, question, conversation_memory, route
        )
        return _stamp_resolve(turn)

    if action in {"search", "project_count", "sales_list", "sales_count"}:
        # After a project shortlist, "recent transaction details" must use the
        # on-screen cards — not area-wide sales from an inherited place.
        if action == "sales_list" and resolution.get("subject") != "area":
            on_screen = _transaction_subject(question, conversation_memory)
            if on_screen:
                return _stamp_resolve(
                    await asyncio.to_thread(
                        _transaction_turn, question, conversation_memory
                    )
                )
        # Persist last-N so follow-ups ("same … 2 bedrooms") keep that count.
        sale_limit = resolution.get("limit") or _parse_sale_limit(question)
        if sale_limit is not None:
            updates = {**updates, "limit": sale_limit}
        _set_dialogue_state(conversation_memory, updates, replace=True)
        if conversation_memory is not None:
            conversation_memory.pending_place_choice = None
            if action == "search" and is_fresh_filtered_browse(question):
                _reset_market_references(conversation_memory, resolution.get("place"))
        if action == "sales_count":
            # Keep listed=False semantics via action sales_count on state.
            _set_dialogue_state(
                conversation_memory,
                {"action": "sales_count"},
                replace=False,
            )
        elif action == "sales_list":
            extra = {"action": "sales_list"}
            if sale_limit is not None:
                extra["limit"] = sale_limit
            _set_dialogue_state(
                conversation_memory,
                extra,
                replace=False,
            )
        return _stamp_resolve(
            await asyncio.to_thread(
                _execute_dialogue_state,
                question,
                conversation_memory,
                more=False,
                mode="rerun",
            )
        )
    return None


def _sale_stat_kind(question) -> str | None:
    """Map repaired text to a price-extreme kind. Context decides if it runs."""
    try:
        text = repair_typed_question(question or "")
    except Exception:
        text = question or ""
    # Prefer shared understanding helper when available.
    try:
        from app.answers.turn_resolve import _stat_kind_from_text

        return _stat_kind_from_text(text)
    except Exception:
        pass
    if _CHEAPEST_SALE_ASK.search(text):
        return "cheapest"
    if _HIGHEST_SALE_ASK.search(text):
        return "highest"
    if _AVERAGE_SALE_ASK.search(text):
        return "average"
    return None


def _cheapest_or_stat_turn(question, conversation_memory=None, slots=None):
    """Exact aggregate over recorded sales (cheapest / highest / average).

    `slots` is the understanding layer's output (stat / project / place / beds /
    months). When it is present the question wording does not matter.
    """
    question = repair_typed_question(question)
    return _cheapest_sale_turn(
        question, slots=slots, conversation_memory=conversation_memory
    )


def _on_screen_sale_extreme(projects, *, kind: str, bedrooms=None, months=12):
    """Lowest/highest recorded sale among the projects already on screen."""
    from app.retrieval.propai_catalog import cheapest_sale

    best = None
    for item in projects or []:
        name = str((item or {}).get("name") or "").strip()
        if not name:
            continue
        try:
            sale = cheapest_sale(
                project=name,
                bedrooms=bedrooms,
                months=months,
                highest=(kind == "highest"),
            )
        except Exception:
            sale = None
        if not sale or sale.get("price") is None:
            continue
        if best is None:
            best = sale
            continue
        price = int(sale["price"])
        champ = int(best["price"])
        if kind == "highest" and price > champ:
            best = sale
        elif kind != "highest" and price < champ:
            best = sale
    return best


def _cheapest_sale_turn(question, slots=None, conversation_memory=None):
    """Cheapest / highest / average sale for a named project or place — not a list.

    Slots from the LLM resolver win; phrase regexes are only the offline fallback.
    After a sales list, "which one has cheapest transactions" compares on-screen
    projects and names a clear winner.
    """
    slots = slots if isinstance(slots, dict) else {}
    # Slots from the LLM win. Regex is only used when slots did not say.
    kind = slots.get("stat") or _sale_stat_kind(question)
    if kind is None and slots:
        # Understood as sales_stat but model omitted stat → cheapest is the
        # usual meaning of a "what would I pay / lowest" ask.
        kind = "cheapest"
    if kind is None:
        return None
    from app.retrieval.propai_catalog import (
        cheapest_sale,
        parse_lookback_months,
        place_named,
        project_named_in_question,
        resolve_dubai_place,
        sale_window_stats,
    )

    # Project: the model's named building, checked against the project table, so
    # any wording works; fall back to finding a project name inside the question.
    project = None
    if slots.get("project"):
        project = project_named_in_question(str(slots["project"]))
    if not project:
        project = project_named_in_question(question)
    place = None
    if not project:
        place = (
            slots.get("place")
            or extract_place(question)
            or place_named(question)
            or _transaction_place(question)
        )
        place = resolve_dubai_place(place) if place else place
    elif slots.get("place"):
        # Keep the area for the evidence line ("... in Hanover Square (JVC)").
        place = resolve_dubai_place(slots["place"]) or slots["place"]
    if slots.get("beds") is not None:
        bed = int(slots["beds"])
    else:
        beds = parse_bedrooms(question)
        bed = beds[0] if beds else None
    months = slots.get("months") or parse_lookback_months(question, default=12)

    on_screen = _active_projects(conversation_memory)
    prior_action = _dialogue_action(conversation_memory)
    among_shown = bool(
        not project
        and len(on_screen) >= 2
        and (
            _WHICH_AMONG_SHOWN.search(question or "")
            or (
                prior_action in {"sales_list", "sales_count", "search", "recommend"}
                and not place
            )
            or (
                prior_action in {"sales_list", "sales_count"}
                and _sale_stat_kind(question) is not None
            )
        )
    )
    if among_shown and kind in {"cheapest", "highest"}:
        sale = _on_screen_sale_extreme(
            on_screen, kind=kind, bedrooms=bed, months=months
        )
        names = [str(row.get("name") or "").strip() for row in on_screen if row.get("name")]
        label = "cheapest" if kind == "cheapest" else "highest"
        bed_bit = f"{_bed_label(bed)} " if bed is not None else ""
        window = f" in the last {months} months" if months else ""
        understood = (
            f"Understood: you asked which of these {len(names)} on-screen projects "
            f"has the {label} recorded {bed_bit}transaction{window}."
        )
        if not sale or sale.get("price") is None:
            return _transaction_reply(
                question,
                f"{understood}\n\n"
                "I could not find a matching recorded sale among these projects "
                f"{window or 'in the current window'}.",
                followup=False,
            )
        size = (
            f", {int(sale['size_sqft']):,} sqft"
            if sale.get("size_sqft")
            else ""
        )
        date = str(sale.get("date") or "")[:10]
        date_bit = f" on {date}" if date else ""
        bed_sale = ""
        if sale.get("bedrooms") == 0:
            bed_sale = " (studio)"
        elif sale.get("bedrooms") is not None:
            bed_sale = f" ({_bed_label(sale.get('bedrooms'))})"
        answer = (
            f"{understood}\n\n"
            f"**Acot Recommend:** **{sale.get('project')}** has the {label} recorded "
            f"{bed_bit}sale among these projects{window}: "
            f"**AED {int(sale['price']):,}**{date_bit}{size}{bed_sale}.\n\n"
            "That is a single Dubai Land Department sale record — not a brochure "
            "starting price. Want the highest sale next, or only studios / 1-beds?"
        )
        return _transaction_reply(question, answer, sales=[sale], followup=False)

    # Inherit sticky place from the sales thread when the ask has no new area.
    if not project and not place and conversation_memory is not None:
        getter = getattr(conversation_memory, "get_dialogue_state", None)
        state = getter() if callable(getter) else getattr(
            conversation_memory, "dialogue_state", None
        )
        if isinstance(state, dict) and state.get("place"):
            place = resolve_dubai_place(state["place"]) or state["place"]

    # The old area statistic used a different SQL cohort (e.g. size/outlier and
    # project-name filters). For an unchanged verified area cohort, use exactly
    # the count executor's filters instead of recalculating on a broader cohort.
    if not project and kind in {"average", "median", "mean"} and hasattr(conversation_memory, "get_dialogue_state"):
        from app.answers.sales_window import sales_window
        from app.answers.intent_route import _property_type_from_text
        state = conversation_memory.get_dialogue_state()
        explicit_window = sales_window(question, default_recent=False)
        old_window = state.get("sales_window") or {}
        asked_type = _property_type_from_text(question)
        # A different or additional current-turn filter must use the ordinary
        # scoped resolution path rather than silently reusing the old cohort.
        unchanged = (state.get("action") in {"sales_count", "sales_stat"}
                     and state.get("catalog_place_level") in {"master", "area"}
                     and str(place or "").casefold() == str(state.get("place") or "").casefold()
                     and (bed is None or bed == state.get("beds"))
                     and (asked_type in {None, "", "any"} or asked_type == state.get("sale_property_type"))
                     and (not explicit_window or explicit_window == old_window)
                     and all(slots.get(k) is None or slots[k] == state.get(k) for k in ("year", "month", "budget_aed"))
                     and (slots.get("months") is None or slots["months"] == old_window.get("months"))
                     and parse_budget_aed(question) is None
                     and not re.search(r"\b(?:ready|off[- ]plan|resale|completed|before|after|under|above|only|excluding)\b", question, re.I))
        if unchanged:
            _set_dialogue_state(conversation_memory, {"action": "sales_stat", "source_question": question}, replace=False)
            return _execute_sales_from_state(question, conversation_memory, strict_scope=True,
                                             statistic="mean" if kind == "mean" else "median")
    subject = project or place or "Dubai"
    bed_bit = f"{_bed_label(bed)} " if bed is not None else ""
    year, month = slots.get("year"), slots.get("month")
    if year and month:
        window = f" in {datetime(year, month, 1):%B %Y}"
    elif year:
        window = f" in {year}"
    else:
        window = f" in the last {months} months" if months else ""
    area_bit = f" ({place})" if project and place else ""
    # "average" asks are answered with the median, so say median.
    word = {"cheapest": "lowest", "highest": "highest", "average": "median", "median": "median", "mean": "mean"}[kind]
    # Explain-first: restate exactly what was searched before the number.
    understood = (
        f"Understood: the {word} recorded {bed_bit}sale price in {subject}{window}."
    )
    try:
        stats = sale_window_stats(
            project=project, place=place, bedrooms=bed, months=months,
            **({"year": year, "month": month} if year else {}),
            **({"include_mean": True} if kind == "mean" else {}),
        )
    except Exception:
        stats = {}
    n = int(stats.get("count") or 0)
    plural = "s" if n != 1 else ""

    if kind in {"average", "median", "mean"}:
        if not n or not stats.get(word):
            return _transaction_reply(
                question,
                f"{understood}\n\nI found no recorded {bed_bit}sales for "
                f"{subject}{window}, so I cannot quote the requested {word}.",
                followup=False,
            )
        mean_note = ""
        answer = (
            f"{understood}\n\n"
            f"Across **{n:,}** recorded {bed_bit}sale{plural} in **{subject}**{window}, "
            f"the {word} price is **AED {int(stats[word]):,}**{mean_note}. "
            f"Prices ranged from AED {int(stats['low']):,} to AED {int(stats['high']):,}.\n\n"
            "Source: Dubai Land Department sale records."
        )
        return _transaction_reply(question, answer, followup=False)

    sale = cheapest_sale(
        project=project,
        place=place,
        bedrooms=bed,
        months=months,
        highest=(kind == "highest"),
    )
    if not sale or sale.get("price") is None:
        return _transaction_reply(
            question,
            f"{understood}\n\n"
            f"I found no recorded {bed_bit}sales for {subject}{window}, "
            f"so there is no {'cheapest' if kind == 'cheapest' else 'highest'} sale to quote. "
            "Try a longer window or a nearby project.",
            followup=False,
        )
    size = (
        f", {int(sale['size_sqft']):,} sqft"
        if sale.get("size_sqft")
        else ""
    )
    date = str(sale.get("date") or "")[:10]
    date_bit = f" on {date}" if date else ""
    label = "cheapest" if kind == "cheapest" else "highest"
    answer = (
        f"{understood}\n\n"
        f"**Acot Recommend:** The {label} recorded {bed_bit}sale in "
        f"**{sale.get('project') or subject}**{window} is "
        f"**AED {int(sale['price']):,}**{date_bit}{size}."
    )
    # Evidence: how many sales this is the extreme of, so the number can be trusted.
    if n:
        evidence = (
            f"That is the {word} of {n:,} recorded {bed_bit}sale{plural} "
            f"in {subject}{area_bit}"
        )
        if stats.get("median") and n > 1:
            other = stats["high"] if kind == "cheapest" else stats["low"]
            evidence += (
                f", where prices ran {'up to' if kind == 'cheapest' else 'down to'} "
                f"AED {int(other):,} (median AED {int(stats['median']):,})"
            )
        answer += f"\n\n{evidence}. Source: Dubai Land Department sale records."
    return _transaction_reply(question, answer, sales=[sale], followup=False)


def _transaction_turn(question, conversation_memory, *, projects=None):
    question = repair_typed_question(question)
    # Aggregates (cheapest / highest / average sale) never become a sales list.
    if _sale_stat_kind(question) is not None:
        stat_turn = _cheapest_sale_turn(
            question, conversation_memory=conversation_memory
        )
        if stat_turn is not None:
            return stat_turn
    if projects is None and not _TRANSACTION.search(question or ""):
        # Short "ok show me" after a count/sales answer — reuse stored filters.
        show_prior = _show_prior_sales_turn(question, conversation_memory)
        if show_prior is not None:
            return show_prior
        # "same give in 2 bedrooms" after sales_list — patch beds, keep place/limit.
        if (
            _dialogue_action(conversation_memory) in {"sales_list", "sales_count"}
            and _SALES_SLOT_TWEAK.search(question or "")
            and (
                parse_bedrooms(question)
                or re.search(r"\b(?:same|again|instead)\b", question or "", re.I)
            )
        ):
            beds = parse_bedrooms(question)
            if beds:
                _set_dialogue_state(
                    conversation_memory,
                    {"beds": beds[0], "action": "sales_list", "offset": 0},
                    replace=False,
                )
            return _execute_sales_from_state(
                question, conversation_memory, more=False
            )
        return None
    count_turn = _sale_count_turn(question, conversation_memory)
    if count_turn is not None:
        return count_turn
    cheap_turn = _cheapest_sale_turn(
        question, conversation_memory=conversation_memory
    )
    if cheap_turn is not None:
        return cheap_turn
    from app.retrieval.propai_catalog import (
        is_outside_dubai,
        latest_sales,
        recent_sales,
        resolve_dubai_place,
    )
    # On-screen project cards beat a stale "show prior sales" continue.
    if projects is None:
        projects = _transaction_subject(question, conversation_memory)
    if not projects:
        show_prior = _show_prior_sales_turn(question, conversation_memory)
        if show_prior is not None:
            return show_prior
    more = bool(_MORE_TRANSACTIONS.search(question or ""))
    page_size = _parse_sale_limit(question) or _TRANSACTION_PAGE_SIZE
    from app.answers.sales_window import sales_window, window_note

    window = sales_window(question)
    if more and conversation_memory is not None and hasattr(conversation_memory, "get_dialogue_state"):
        window = conversation_memory.get_dialogue_state().get("sales_window") or window
    if conversation_memory is not None:
        _set_dialogue_state(conversation_memory, {"sales_window": window}, replace=False)
    prev_fp = getattr(conversation_memory, "transaction_names", None)
    prev_offset = int(getattr(conversation_memory, "transaction_offset", 0) or 0)
    names = []
    intro = "Dubai"
    payload = None
    fingerprint = None
    if projects:
        names = [project.get("name") for project in projects]
        communities = {
            str(project.get("community") or "").strip()
            for project in projects
            if project.get("community")
        }
        developers = {
            str(project.get("developer_name") or project.get("developer") or "").strip()
            for project in projects
            if project.get("developer_name") or project.get("developer")
        }
        if len(names) == 1:
            intro = names[0]
        elif len(developers) == 1 and len(communities) == 1:
            intro = f"the {next(iter(developers))} projects in {next(iter(communities))}"
        elif len(communities) == 1:
            intro = f"the projects in {next(iter(communities))}"
        else:
            intro = "these projects"
        fingerprint = "|".join(str(name or "").strip().upper() for name in names if name)
        offset = prev_offset if more and prev_fp == fingerprint else 0
        beds = parse_bedrooms(question)
        bed_filter = {"bedrooms": beds[0]} if len(beds) == 1 else {}
        payload = recent_sales(names, per_project=page_size, offset=offset, **window, **bed_filter)
    else:
        if not _TRANSACTION_BROWSE.search(question or ""):
            return None
        # Prefer extract_place / place_named — _transaction_place often keeps
        # trailing words ("JVC, with date and price") and then resolve fails.
        from app.retrieval.propai_catalog import place_named

        asked = (
            extract_place(question)
            or place_named(question)
            or _transaction_place(question)
        )
        listings_on_screen = bool(_active_listings(conversation_memory))
        projects_on_screen = bool(_active_projects(conversation_memory))
        if listings_on_screen and not projects_on_screen and not asked:
            return _transaction_reply(
                question,
                "There are no recorded transactions for these rental listings. "
                "Advertised listings do not include sale history.",
                followup=False,
            )
        if asked and is_outside_dubai(asked):
            return _transaction_reply(
                question,
                "I only have recorded sales in Dubai. "
                "Ask about an area such as Dubai Marina, Business Bay, or Palm Jumeirah.",
            )
        resolved = resolve_dubai_place(asked) if asked else None
        place = resolved
        if asked and not resolved:
            named = recent_sales(asked, per_project=page_size, offset=0, **window)
            if named.get("sales"):
                payload = named
                names = [asked]
                intro = asked
                fingerprint = str(asked).strip().upper()
                offset = 0
        if payload is None:
            beds = parse_bedrooms(question)
            bed = beds[0] if beds else None
            # Carry beds/place/limit from an active sales task when this ask
            # only tweaks a slot ("same give in 2 bedrooms").
            prior = _prior_sale_query(conversation_memory) or {}
            if bed is None and prior.get("bedrooms") is not None:
                bed = prior.get("bedrooms")
            if not place and prior.get("place"):
                place = prior.get("place")
            fingerprint = _sales_fingerprint(place, bed)
            offset = prev_offset if more and prev_fp == fingerprint else 0
            # "last 5 sales" → limit 5; carry prior limit on "same" follow-ups.
            prior_state = (
                conversation_memory.get_dialogue_state()
                if conversation_memory and hasattr(conversation_memory, "get_dialogue_state")
                else getattr(conversation_memory, "dialogue_state", None)
            )
            limit = _sale_list_limit(question, prior_state if isinstance(prior_state, dict) else prior)
            payload = latest_sales(
                place=place, limit=limit, offset=offset, bedrooms=bed, **window
            )
            names = list(dict.fromkeys(
                str(sale.get("project") or "").strip()
                for sale in (payload.get("sales") or [])
                if sale.get("project")
            ))
            intro = place or "Dubai"
            if bed == 0:
                intro = f"studio sales in {intro}"
            elif bed is not None:
                intro = f"{bed}-bedroom sales in {intro}"
            if _parse_sale_limit(question) or (
                isinstance(prior_state, dict) and prior_state.get("limit")
            ) or _parse_sale_limit(prior.get("source_question")):
                intro = f"the last {limit} {intro}"
            _remember_sale_query(
                conversation_memory,
                {
                    "action": "sales_list",
                    "listed": True,
                    "place": place,
                    "bedrooms": bed,
                    "year": None,
                    "month": None,
                    "limit": limit,
                    "source_question": question,
                    "offset": offset,
                    "sales_window": window,
                },
            )
    if conversation_memory is not None:
        conversation_memory.transaction_names = fingerprint
        page = limit if "limit" in locals() else page_size
        conversation_memory.transaction_offset = (
            offset + page if payload.get("sales") else offset
        )
    # Text only: do not attach project rows, or the app draws property cards under the sales list.
    # Project names are still remembered on memory for "developer of these" follow-ups.
    return _transaction_reply(
        question,
        _format_transactions(names, payload, label=intro, more=more and offset > 0) + window_note(window),
        payload.get("sales") or [],
        conversation_memory=conversation_memory,
    )


_BROKER = re.compile(
    r"\b(?:brokers?|agents?|realtors?|agenc(?:y|ies)|licensed agents?|rera agents?|real[\s-]?estate agents?|top agents?)\b",
    re.I,
)
_BROKER_NATIONALITIES = (
    ("sri lankan", "Sri Lankan"),
    ("pakistani", "Pakistani"),
    ("filipino", "Filipino"),
    ("emirati", "Emirati"),
    ("egyptian", "Egyptian"),
    ("iranian", "Iranian"),
    ("lebanese", "Lebanese"),
    ("british", "British"),
    ("indian", "Indian"),
    ("india", "Indian"),
)
_BROKER_FILTER_WORDS = re.compile(
    r"\b(?:sri lankan|pakistani|pakistan|filipino|emirati|egyptian|iranian|lebanese|"
    r"british|indian|india|nationality|nationalities|gender|female|male|"
    r"women|woman|ladies|lady|men|man|both)\b",
    re.I,
)
# Budget/price clauses are not place names ("Dubai starting above AED 5 million").
_BROKER_BUDGET_TAIL = re.compile(
    r"\b(?:starting(?:\s+(?:above|from|at))?|above|over|under|below|up\s+to|"
    r"around|about|budget|max(?:imum)?|min(?:imum)?|price|prices|"
    r"aed|dh|dhs)\b.*$",
    re.I,
)
_BROKER_BUDGET_TOKENS = re.compile(
    r"\b(?:starting|above|over|under|below|up\s+to|around|about|budget|"
    r"max(?:imum)?|min(?:imum)?|price|prices|aed|dh|dhs|million|millions|"
    r"\d[\d,]*(?:\.\d+)?)\b",
    re.I,
)
_BROKER_FILLER = re.compile(
    r"\b(?:show|me|tell|find|list|the|top|best|licensed|rera|dubai|please|who|are|is|"
    r"can|help|with|this|these|those|property|properties|project|projects|community|"
    r"brokers?|agents?|realtors?|agenc(?:y|ies)|real[\s-]?estate|for|in|at|of|only|just|from|"
    r"brn|five|stars?|trusted|reliable|reputable|"
    r"you|your|a|an|i|need|want|get|looking|someone|some|good|any|give|recommend|suggest|could|would|"
    r"details?|info|information|about|"
    r"sri lankan|pakistani|pakistan|filipino|emirati|egyptian|iranian|lebanese|"
    r"british|indian|india|nationality|nationalities|gender|female|male|"
    r"women|woman|ladies|lady|men|man|both)\b",
    re.I,
)
_BROKER_PLACE = re.compile(
    r"\b(?:for|in|at)\s+(.+?)$",
    re.I,
)
_BROKER_POINTER = re.compile(
    r"\b(?:this|these|those|that|them|here|above|shown)\b|"
    r"\b(?:projects?|propert(?:y|ies)|areas?|ones?|options?|listings?|"
    r"communities?|places?)\b",
    re.I,
)


def _strip_broker_budget(text: str | None) -> str:
    """Drop price/budget tails so place stays 'Dubai' / 'Business Bay'."""
    cleaned = _BROKER_BUDGET_TAIL.sub("", str(text or ""))
    return cleaned.strip(" .?,;:'\"")


def _broker_identity_filters(question):
    """Nationality or gender the user asked for. DLD rows we store do not have these fields."""
    text = question or ""
    nationality = None
    for needle, label in _BROKER_NATIONALITIES:
        if re.search(rf"\b{re.escape(needle)}\b", text, re.I):
            nationality = label
            break
    female = bool(re.search(r"\b(?:female|women|woman|ladies|lady)\b", text, re.I))
    male = bool(re.search(r"\b(?:male|men|man)\b", text, re.I))
    if female and male:
        return nationality, None, True
    if female:
        return nationality, "female", False
    if male:
        return nationality, "male", False
    return nationality, None, False


def _broker_identity_unsupported(question) -> bool:
    nationality, gender, both = _broker_identity_filters(question)
    return bool(nationality or gender or both)


_BROKER_SWITCH_AWAY = re.compile(
    r"\b(?:projects?|listings?|communities?|developers?|handover|brochure|"
    r"propert(?:y|ies)|apartments?|villas?|townhouses?|penthouses?|"
    r"rentals?|for sale|off[- ]?plan|"
    r"sales?|sold|transactions?|sale history|sales history|price|prices|budget)\b",
    re.I,
)


def _last_asked_about_agents(conversation_memory) -> bool:
    if conversation_memory is None:
        return False
    texts = [
        getattr(conversation_memory, "last_user_question", None),
        getattr(conversation_memory, "last_standalone_question", None),
    ]
    for turn in reversed((getattr(conversation_memory, "turns", None) or [])[-4:]):
        if isinstance(turn, dict):
            texts.append(turn.get("user_question"))
            texts.append(turn.get("standalone_question"))
    return any(_BROKER.search(str(text or "")) for text in texts)


def _is_broker_question(question, conversation_memory=None) -> bool:
    from app.answers.advice_turn import asks_agent_due_diligence, mentions_agent_without_asking_for_one

    text = question or ""
    if _TRANSACTION.search(text) or asks_agent_due_diligence(text) or mentions_agent_without_asking_for_one(text):
        return False
    if _BROKER.search(text):
        return True
    if asks_for_listings(text) or _BROKER_SWITCH_AWAY.search(text):
        return False
    # A bare nationality / gender filter ("only indian female") only makes sense
    # for agents, even with no memory of the last answer — never a project search.
    if _broker_identity_unsupported(text):
        leftover = _BROKER_FILTER_WORDS.sub(" ", text)
        leftover = re.sub(
            r"\b(?:only|just|show|me|the|and|or|also|please|with|a|an|only)\b",
            " ",
            leftover,
            flags=re.I,
        )
        # Nothing but identity words and filler left → an agent filter.
        if not re.findall(r"[a-z0-9]+", leftover.lower()):
            return True
    # After an agents answer, only short continuations stay on agents
    # ("female", "show more", "Indians"). A new sales/project ask must leave.
    if _last_asked_about_agents(conversation_memory):
        words = re.findall(r"[a-z0-9]+", (text or "").lower())
        if _broker_identity_unsupported(text):
            return True
        if len(words) <= 6 and not re.search(
            r"\b(?:sales?|sold|projects?|listings?|price|budget|buy|rent)\b",
            text,
            re.I,
        ):
            return True
        return False
    return False


_AMBIGUOUS_FILLER = re.compile(
    r"\b(?:show|me|tell|find|list|see|look|looking|please|can|you|could|"
    r"what|whats|about|any|anything|there|available|"
    r"in|at|for|of|the|a|an|is|are)\b",
    re.I,
)
_AMBIGUOUS_BLOCK = re.compile(
    r"\b(?:bed(?:room)?s?|studio|budget|aed|sqft|sq\s*ft|price|rent|buy|"
    r"compare|vs|versus)\b",
    re.I,
)
# "what is dubai" / "tell me about marina" = explain, not "show me that place".
_DEFINITIONAL_ASK = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"what(?:'s|\s+is|\s+are)\s+(?:a\s+|an\s+|the\s+)?|"
    r"whats\s+(?:a\s+|an\s+|the\s+)?|"
    r"tell\s+(?:me\s+)?about\s+|"
    r"explain\s+(?:what\s+)?|"
    r"define\s+|"
    r"describe\s+"
    r")(.+)$",
    re.I,
)
_DEFINITIONAL_FIELD = re.compile(
    r"^(?:the\s+)?(?:price|prices|cost|costs|handover|bedroom|bedrooms|"
    r"rent|rents|size|sizes|developer|status|budget|budgets)\b",
    re.I,
)
_CHOICE_AGENTS = re.compile(r"^\s*(?:show\s+me\s+)?(?:the\s+)?(?:agents?|brokers?)\s*[.!]?\s*$", re.I)
_CHOICE_PROPERTIES = re.compile(
    r"^\s*(?:(?:show\s+me|browse|browsing)\s+)?(?:the\s+)?"
    r"(?:propert(?:y|ies)|projects?|listings?)\s*[.!]?\s*$",
    re.I,
)
_CHOICE_RECENT_SALES = re.compile(r"(?:show me\s+)?(?:the\s+)?(?:latest|recent)\s+sales[.!?]?", re.I)
_AREA_PROJECT_REQUEST = re.compile(
    r"(?:(?:now|please)[, ]+)?(?:(?:show(?: me)?|list|browse|find(?: me)?)\s+)?"
    r"(?:the\s+)?(?:projects?|properties)\s+(?:in|at)\s+(?P<place>.+?)(?:\s+(?:instead|please))?",
    re.I,
)
_AREA_PROJECTS_NAMED_FIRST = re.compile(
    r"(?:(?:now|please)[, ]+)?(?:show(?: me)?|list|browse|find(?: me)?)\s+"
    r"(?:the\s+)?(?P<place>.+?)\s+(?:projects|properties)(?:\s+(?:instead|please))?",
    re.I,
)
_AREA_OVERVIEW_REQUEST = re.compile(
    r"(?:tell me about|what can you tell me about|show me about|give me an overview of)\s+(?P<place>.+?)"
    r"(?:\s+(?:instead|please))?",
    re.I,
)
_AREA_SWITCH_REQUEST = re.compile(
    r"(?:(?:now|actually|please)[, ]+)?(?:what about|how about|switch to|change to|try|same in|same for)\s+"
    r"(?P<place>.+?)(?:\s+(?:instead|please))?",
    re.I,
)
_AREA_RECENT_SALES_REQUEST = re.compile(
    r"(?:(?:show me|what about|what (?:are|were)|give me|list)\s+)?(?:the\s+)?(?:recent|latest)\s+"
    r"(?:sales|transactions?)(?:\s+details)?\s+(?:in\s+)?(?P<place>.+)|"
    r"what\s+(?:actually\s+)?sold\s+in\s+(?P<sold_place>.+?)\s+(?:recently|lately)",
    re.I,
)
_UNSCOPED_RECENT_SALES = re.compile(
    r"(?:(?:uh|um|please)[ ,]+)*(?:(?:show me|give me|list|what (?:are|were))\s+)?"
    r"(?:the\s+)?(?:recent|latest)\s+(?:sales|transactions?)(?:\s+details)?"
    r"(?:\s+(?:there|in (?:this|that|the same) (?:area|community)))?(?:,?\s+please)?",
    re.I,
)
_BARE_AREA_NAME = re.compile(r"[a-z][a-z0-9 '\u2019&(),.-]{1,64}", re.I)


def _is_definitional_question(question: str) -> bool:
    """True for normal explain asks ('what is dubai'), not price/handover field asks."""
    text = (question or "").strip()
    matched = _DEFINITIONAL_ASK.match(text)
    if not matched:
        return False
    rest = matched.group(1).strip(" .?!")
    if not rest:
        return False
    if _DEFINITIONAL_FIELD.match(rest):
        return False
    return True


def _memory_question_texts(conversation_memory) -> list[str]:
    if conversation_memory is None:
        return []
    texts = [
        getattr(conversation_memory, "last_user_question", None),
        getattr(conversation_memory, "last_standalone_question", None),
    ]
    for turn in reversed((getattr(conversation_memory, "turns", None) or [])[-4:]):
        if isinstance(turn, dict):
            texts.append(turn.get("user_question"))
            texts.append(turn.get("standalone_question"))
    return [str(text or "") for text in texts if text]


def _last_asked_about_properties(conversation_memory) -> bool:
    for text in _memory_question_texts(conversation_memory):
        if asks_for_listings(text) or _BROKER_SWITCH_AWAY.search(text):
            return True
    items = getattr(conversation_memory, "active_candidates", None) or []
    return any(
        isinstance(item, dict)
        and str(item.get("entity_type") or "").lower() in {"project", "listing"}
        and item.get("name")
        for item in items
    )


def _place_choice_reply(question):
    text = (question or "").strip()
    if not text:
        return None
    if _CHOICE_AGENTS.fullmatch(text):
        return "agents"
    if _CHOICE_PROPERTIES.fullmatch(text):
        return "properties"
    if _BROKER.search(text) and not _BROKER_SWITCH_AWAY.search(text):
        return "agents"
    if asks_for_listings(text) or _BROKER_SWITCH_AWAY.search(text):
        return "properties"
    return None


def _bare_place(question):
    asked = (question or "").strip()
    if not asked:
        return None
    match = _BROKER_PLACE.search(asked)
    if match:
        place = match.group(1).strip(" .?")
        place = re.split(
            r"\b(?:and tell|tell me|please)\b",
            place,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" .?")
        place = " ".join(_BROKER_FILTER_WORDS.sub(" ", place).split()).strip(" .?")
        if place:
            return place
    leftover = " ".join(_AMBIGUOUS_FILLER.sub(" ", asked).split()).strip(" .?")
    leftover = " ".join(_BROKER_FILTER_WORDS.sub(" ", leftover).split()).strip(" .?")
    return leftover or None


def _ambiguous_place_question(question, conversation_memory):
    """Known Dubai place with no noun, on a first turn that has no inherited intent."""
    text = repair_typed_question(question or "")
    if _is_broker_question(text, conversation_memory):
        return None
    if _last_asked_about_properties(conversation_memory):
        return None
    # "what is dubai" is an explanation ask, not a bare place browse.
    if _is_definitional_question(text):
        return None
    if (
        _BROKER.search(text)
        or _BROKER_SWITCH_AWAY.search(text)
        or asks_for_listings(text)
        or _TRANSACTION.search(text)
        or _BROKER_FILTER_WORDS.search(text)
        or _AMBIGUOUS_BLOCK.search(text)
    ):
        return None
    place = _bare_place(text)
    if not place:
        return None
    from app.retrieval.propai_catalog import is_outside_dubai, resolve_dubai_place
    if is_outside_dubai(place) or is_outside_dubai(text):
        return False
    return resolve_dubai_place(place)


def _apply_pending_place_choice(question, conversation_memory):
    pending = getattr(conversation_memory, "pending_place_choice", None) if conversation_memory else None
    if not pending:
        return question
    if match := _AREA_PROJECTS_NAMED_FIRST.fullmatch((question or "").strip(" .?!")):
        from app.retrieval.propai_catalog import exact_catalog_area

        if exact_catalog_area(match["place"]):
            return question
    if _CHOICE_RECENT_SALES.fullmatch((question or "").strip()):
        conversation_memory.pending_place_choice = None
        return f"Show me recent sales in {pending}"
    if re.search(r"\b(?:sales?|sold|transactions?|deals?)\b", question or "", re.I):
        # Sales phrasing must reach the central resolver intact. The broad
        # listings detector also matches sale requests and used to turn them into projects.
        return question
    choice = _place_choice_reply(question)
    named = bool(re.search(r"\b(?:in|at|for)\b", question or "", re.I) and _bare_place(question))
    if choice == "agents":
        conversation_memory.pending_place_choice = None
        if _BROKER.search(question or "") and named:
            return question
        return f"Show me agents in {pending}"
    if choice == "properties":
        conversation_memory.pending_place_choice = None
        if named and (_BROKER_SWITCH_AWAY.search(question or "") or asks_for_listings(question or "")):
            return question
        kind = "listings" if asks_for_listings(question or "") else "projects"
        return f"Show me {kind} in {pending}"
    return question


def _apply_pending_project_choice(question, conversation_memory):
    pending = getattr(conversation_memory, "pending_project_choice", None)
    if not pending:
        return question
    conversation_memory.pending_project_choice = None
    text = question.strip(" .?!")
    if not _BARE_AREA_NAME.fullmatch(text):
        return question
    from app.retrieval.propai_catalog import exact_catalog_area

    area = exact_catalog_area(text)
    if area and area[0].casefold() in {name.casefold() for name in pending["communities"]}:
        return f"{pending['question'].rstrip(' .?!')} in {area[0]}"
    return question


def _place_choice_turn(question, place, conversation_memory):
    if conversation_memory is not None:
        conversation_memory.pending_place_choice = place
    summary = _empty_structured_summary()
    summary["place_choice"] = True
    summary["understood_subject"] = place
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": f"Are you looking for properties or agents in {place}?",
        "context": None,
        "small_talk": None,
    }


def _pending_sale_project_turn(name, state, conversation_memory):
    from app.answers.project_facts import project_choice
    from app.retrieval.propai_catalog import exact_catalog_area, project_mention_candidates

    try:
        matches = project_mention_candidates(name)
        target = name
        candidates = [row for row in matches if row["name"].casefold() == name.casefold()]
        if not candidates and (subject := re.fullmatch(r"(.+)\s+in\s+(.+)", name, re.I)):
            area = exact_catalog_area(subject[2])
            if area:
                target = f"{subject[1]} in {area[0]}"
                candidates = [row for row in matches if row["name"].casefold() == subject[1].casefold()]
        if not candidates:
            return None
        project, clarify, _ = project_choice(target, candidates)
    except Exception:
        return _fast_answer(name, "I couldn’t verify that project right now. Please try again.")
    if clarify:
        return _fast_answer(name, clarify + " Reply with the project name and community.")
    source = state.get("source_question") or "Show me recent transactions"
    result = _verified_project_sales(source, project, conversation_memory)
    result["question"] = name
    _set_dialogue_state(conversation_memory, {"source_question": source}, replace=True)
    conversation_memory.pending_place_choice = None
    return result


def _reset_market_references(memory, place, *, preserve_cards=False):
    if not preserve_cards:
        memory.active_candidates = []
    memory.last_sale_projects = []
    memory.transaction_names = None
    memory.transaction_offset = 0
    entities = getattr(memory, "active_entities", None)
    if isinstance(entities, dict):
        entities.update(community=place, sub_community=None, project=None, developer=None)


def _catalog_area_turn(question, conversation_memory):
    """Keep simple area requests and short follow-ups scoped to a verified PropAI place."""
    if conversation_memory is None:
        return None
    from app.answers.query_rewrite import named_location
    from app.retrieval.propai_catalog import exact_catalog_area

    text = question.strip(" .?!")
    state = conversation_memory.get_dialogue_state() if hasattr(
        conversation_memory, "get_dialogue_state"
    ) else getattr(conversation_memory, "dialogue_state", None) or {}
    pending_sales = state.get("action") == "clarify" and state.get("pending_action") == "sales_list"
    saved = state.get("place"), state.get("catalog_place_level")
    resume_browse = False
    search_filters = {}
    if overview := _AREA_OVERVIEW_REQUEST.fullmatch(text):
        area = exact_catalog_area(overview["place"])
        if area:
            place, level = area
            _reset_market_references(conversation_memory, place)
            conversation_memory.pending_place_choice = None
            _set_dialogue_state(conversation_memory, {
                "action": "general", "place": place, "catalog_place_level": level, "source_question": question,
            }, replace=True)
            result = _area_market_turn(question, {"place": place, "kind": "profile"})
            if result:
                result.setdefault("retrieval_result", {})["community_name"] = place
            return result
    match = _AREA_PROJECT_REQUEST.fullmatch(text) or _AREA_PROJECTS_NAMED_FIRST.fullmatch(text)
    if match:
        area = exact_catalog_area(match["place"])
        action = "search"
    elif _UNSCOPED_RECENT_SALES.fullmatch(text):
        if state.get("action") not in {"search", "sales_list", "sales_count"} or not all(saved):
            return None
        area = saved
        action = "sales_list"
        if state.get("action") in {"sales_list", "sales_count"}:
            search_filters = {key: state[key] for key in ("beds", "budget_aed", "strict_budget", "limit")
                              if state.get(key) is not None}
    elif match := _AREA_RECENT_SALES_REQUEST.fullmatch(text):
        target = match["place"] or match["sold_place"]
        area = saved if target.lower() == "there" else exact_catalog_area(target)
        action = "sales_list"
    elif (_browse_home_types(text) and re.search(r"\b(?:show|find|list|search|buy)\b", text, re.I)
          and not re.search(r"\b(?:sales?|sold|transactions?|compare|rent|yield)\b", text, re.I)
          and (target := named_location(text)) and (budget := parse_budget_aed(text)) is not None):
        area = exact_catalog_area(target)
        action = "search"
        beds = parse_bedrooms(text)
        search_filters = {
            "budget_aed": budget, "beds": beds[0] if len(beds) == 1 else None,
            "ready_only": bool(_READY_ONLY_ASK.search(text)),
        }
    elif saved[1] and _CHOICE_PROPERTIES.fullmatch(text) and not asks_for_listings(text):
        area = saved
        action = "search"
        resume_browse = state.get("action") == "search"
    elif (switch := _AREA_SWITCH_REQUEST.fullmatch(text)) or (
        _BARE_AREA_NAME.fullmatch(text) and (pending_sales or not _AMBIGUOUS_BLOCK.search(text))
    ):
        area = exact_catalog_area(switch["place"] if switch else text)
        if not area and pending_sales and not switch:
            return _pending_sale_project_turn(text, state, conversation_memory)
        previous = state.get("pending_action") if state.get("action") == "clarify" else state.get("action")
        if switch and previous in {"recommend", "agents"}:
            return None  # The existing handler keeps the active recommendation or agent task.
        action = previous if previous in {"sales_list", "sales_count", "search", "recommend"} else "clarify"
        resume_browse = action != "clarify"
    else:
        return None
    if not area or not all(area):
        return None
    place, level = area
    entities = getattr(conversation_memory, "active_entities", None) or {}
    previous_places = (state.get("place"), entities.get("community"))
    if any(previous and previous.casefold() != place.casefold() for previous in previous_places):
        # Keep previous turns for conversation history, but stop treating another
        # area's cards as the active subject if the new area has no results.
        _reset_market_references(conversation_memory, place)
    conversation_memory.pending_place_choice = None
    _set_dialogue_state(conversation_memory, {
        **(state if resume_browse else {}),
        **search_filters,
        "place": place, "catalog_place_level": level, "action": action,
        "source_question": state.get("source_question") if resume_browse else question,
        "exclude_names": [], "offset": 0,
    }, replace=True)
    if action == "clarify":
        prepared = _place_choice_turn(question, place, conversation_memory)
        prepared["fast_answer"] = f"Would you like to browse projects, see recent sales, or find agents in {place}?"
        return prepared
    if action in {"sales_list", "sales_count"}:
        return _execute_sales_from_state(question, conversation_memory)
    if action == "recommend":
        return _execute_recommend_from_state(question, conversation_memory)
    prepared = _execute_search_from_state(question, conversation_memory)
    return prepared or _fast_answer(question, f"I couldn't load projects for {place} right now. Please try again.")


def _inherit_place_for_home_browse(question, conversation_memory, prior=None):
    """Attach the last Dubai place when the user only names beds/type.

    After "projects in JVC", "show me two-bedroom apartments" must become
    "Show me 2 bedroom apartments in Jumeirah Village Circle" for SQL browse.
    """
    if not is_incomplete_home_browse(question):
        return question
    locked = extract_place(question)
    if not locked or locked.lower() == "dubai":
        locked = extract_place(prior) if prior else None
    if not locked or str(locked).lower() == "dubai":
        locked = _on_screen_broker_place(conversation_memory)
    if not locked or str(locked).lower() == "dubai":
        return question
    beds = parse_bedrooms(question)
    bed_label = f"{beds[0]} bedroom " if beds else ""
    home = "apartments" if re.search(
        r"\b(?:apartments?|flats?)\b", question or "", re.I
    ) else "projects"
    return f"Show me {bed_label}{home} in {locked}"


def _on_screen_broker_place(conversation_memory):
    """First area or project already on screen, so agent follow-ups stay on the last answer."""
    items = getattr(conversation_memory, "active_candidates", None) or []
    communities = []
    names = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("entity_type") or "project").lower()
        name = str(item.get("name") or item.get("title") or "").strip()
        community = str(
            item.get("community") or item.get("official_area") or ""
        ).strip()
        if kind == "community":
            if name and name not in communities:
                communities.append(name)
            continue
        if community and community not in communities:
            communities.append(community)
        if kind in {"project", "listing"} and name:
            names.append(name)
    if communities:
        return communities[0]
    if len(names) == 1:
        return names[0]
    return None


def _agents_on_screen_place_allowed(question, conversation_memory) -> bool:
    """Same freshness gate as sales: named/deixis/live cards stick; cold clarifies."""
    if _TX_DEIXIS.search(question or "") or _BROKER_POINTER.search(question or ""):
        return True
    if _dialogue_action_name(conversation_memory) == "agents":
        return True
    return _project_card_context_is_live(question, conversation_memory)


def _canonical_broker_place(place: str | None) -> str | None:
    """Strip chip aliases like '(JVC)' and map to a known Dubai community/project."""
    if not place or not str(place).strip():
        return None
    raw = str(place).strip()
    try:
        from app.retrieval.propai_catalog import known_dubai_label, resolve_dubai_place

        return known_dubai_label(raw) or resolve_dubai_place(raw) or raw
    except Exception:
        cleaned = re.sub(r"\s*\([^)]{1,40}\)", "", raw).strip()
        return cleaned or raw


def _broker_place(question, conversation_memory):
    """Community or project a broker follow-up refers to."""
    asked = (question or "").strip()
    match = _BROKER_PLACE.search(asked)
    if match:
        place = match.group(1).strip(" .?")
        place = re.split(
            r"\b(?:and tell|tell me|please)\b",
            place,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" .?")
        place = _strip_broker_budget(place)
        place = " ".join(_BROKER_FILTER_WORDS.sub(" ", place).split()).strip(" .?")
        # "the jvc" -> "Jumeirah Village Circle", so answers read properly and the search uses the full name.
        place = re.sub(r"^(?:the|a)\s+", "", place, flags=re.I)
        # "these projects" / "those areas" points at the last answer, not a new place.
        pointed = " ".join(_BROKER_POINTER.sub(" ", place).split()).strip(" .?")
        if pointed:
            from app.listings.tools import ALIASES
            return _canonical_broker_place(ALIASES.get(pointed.lower(), pointed))
    leftover = " ".join(_BROKER_FILLER.sub(" ", asked).split())
    leftover = " ".join(_BROKER_FILTER_WORDS.sub(" ", leftover).split()).strip(" .?")
    leftover = " ".join(_BROKER_POINTER.sub(" ", leftover).split()).strip(" .?")
    leftover = _strip_broker_budget(leftover)
    leftover = " ".join(_BROKER_BUDGET_TOKENS.sub(" ", leftover).split()).strip(" .?")
    if leftover:
        from app.retrieval.propai_catalog import is_outside_dubai, known_dubai_label
        if is_outside_dubai(leftover) or known_dubai_label(leftover):
            return _canonical_broker_place(leftover)
    if not _agents_on_screen_place_allowed(question, conversation_memory):
        return None
    return _on_screen_broker_place(conversation_memory)


def _broker_lookup(question, conversation_memory):
    """Name or BRN to search, or None for the ranked list."""
    # An explicit BRN is read first: the budget clean-up below removes every number.
    if stated := re.search(r"\bbrn\b\D{0,12}?(\d{3,12})\b", question or "", re.I):
        return None, stated.group(1)
    leftover = _BROKER_FILLER.sub(" ", question or "")
    leftover = re.sub(r"[^a-zA-Z0-9\s]", " ", leftover)
    leftover = " ".join(leftover.split())
    leftover = " ".join(_BROKER_BUDGET_TOKENS.sub(" ", leftover).split())
    place = _broker_place(question, conversation_memory)
    if place:
        # Word by word: "the" is already gone from the leftover, so "the jvc" as a phrase would not match.
        from app.listings.tools import ALIASES
        short = {key for key, full in ALIASES.items() if full.lower() == place.lower()}  # "jvc" for JVC
        for word in set(re.findall(r"[a-z0-9]+", place.lower())) | {place.lower()} | short:
            leftover = re.sub(rf"\b{re.escape(word)}\b", " ", leftover, flags=re.I)
        leftover = " ".join(leftover.split())
    if re.fullmatch(r"\d{3,12}", leftover or ""):
        return None, leftover
    if leftover and len(leftover) >= 3:
        return leftover, None
    return None, None


def _broker_expiry(value):
    text = str(value or "")[:10]
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").strftime("%b %Y")
    except ValueError:
        return text


def _project_is_full(project) -> bool:
    """Enough structured fields to send the highest-ranked brokers."""
    if not isinstance(project, dict):
        return False
    has_price = bool(project.get("price"))
    has_beds = project.get("bedroom_min") is not None or project.get("bedroom_max") is not None
    size = project.get("size_sqft") if isinstance(project.get("size_sqft"), dict) else {}
    has_size = (
        project.get("size_min") is not None
        or project.get("size_max") is not None
        or size.get("min") is not None
        or size.get("max") is not None
    )
    has_handover = bool(project.get("handover_time") or project.get("handover"))
    photos = project.get("photos") or []
    has_photo = isinstance(photos, list) and any(photos)
    has_sales = bool(project.get("sales_count") or project.get("recent_sales_count"))
    return bool(has_price and has_beds and has_size and has_handover and (has_photo or has_sales))


def _broker_band(conversation_memory, place=None) -> str:
    """A broker recommendation always uses the Five Star band (every record carries a BRN), whatever is on screen."""
    return "top"


def _broker_reply(question, answer, brokers=None):
    summary = _empty_structured_summary()
    summary["brokers"] = brokers or []
    summary["broker_followup"] = True
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
            "_displayed_agents": [
                {key: row.get(key) for key in ("name", "brn", "card_rank", "card_expiry_date")
                 if row.get(key) not in (None, "")}
                for row in (brokers or []) if isinstance(row, dict) and (row.get("name") or row.get("brn"))
            ],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


_SHOWN_AGENT_ASK = re.compile(
    r"\b(?:their|them|they|these|those|each|both|all|the\s+(?:first|second|third|fourth|fifth|last)|"
    r"(?:first|second|third|fourth|fifth|last)\s+(?:one|agent)|above|listed|shown)\b", re.I)
_SHOWN_AGENT_FIELD = re.compile(
    r"\b(?:brn|licen[cs]e|registration|agenc(?:y|ies)|compan(?:y|ies)|firm|card|rank|rating|stars?|expir\w*|valid|names?)\b",
    re.I)
_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}


def _last_displayed_agents(conversation_memory):
    """The agent cards from the most recent turn that showed agents, or []."""
    try:
        turns = (conversation_memory.context() or {}).get("recent_turns") or []
    except Exception:
        return []
    for turn in reversed(turns):
        if turn.get("displayed_agents"):
            return list(turn["displayed_agents"])
    return []


def _shown_agents_followup(question, conversation_memory):
    """ "What is their BRN?" / "Which agency is the second one with?" answered from the cards already shown."""
    text = question or ""
    if not (_SHOWN_AGENT_ASK.search(text) and _SHOWN_AGENT_FIELD.search(text)):
        return None
    if re.search(r"\b(?:in|for|near|around)\s+[A-Z][a-z]", text) or re.search(r"\b(?:more|other|new|different)\s+agents?\b", text, re.I):
        return None  # a new place or a fresh list is a new search
    agents = _last_displayed_agents(conversation_memory)
    if not agents:
        return None
    picked = agents
    if ordinal := re.search(r"\b(first|second|third|fourth|fifth|last)\b", text, re.I):
        word = ordinal[1].lower()
        index = len(agents) - 1 if word == "last" else _ORDINALS[word]
        if index >= len(agents):
            return _broker_reply(question, f"Only {len(agents)} agents were shown, so there is no {word} one.")
        picked = [agents[index]]
    lines = ["Here are the details for the agent" + ("s" if len(picked) > 1 else "") + " shown above, from DLD licence records:", ""]
    for row in picked:
        bits = [f"BRN **{row['brn']}**" if row.get("brn") else "BRN not on record"]
        if row.get("card_rank"):
            bits.append(f"card rank {row['card_rank']}")
        if expiry := _broker_expiry(row.get("card_expiry_date")):
            bits.append(f"card valid until {expiry}")
        lines.append(f"- **{row.get('name') or 'Agent'}**: " + "; ".join(bits) + ".")
    lines += ["", "The BRN is the agent's DLD registration number. You can check it on the DLD or Dubai REST app before you deal with the agent."]
    return _broker_reply(question, "\n".join(lines), picked)


def _format_brokers(rows, label=None) -> str:
    from app.answers.explain_contract import build_agents_narrative, scrub_user_facing

    if not rows:
        if label:
            return (
                f"Understood: you asked for licensed agents for {label}.\n\n"
                f"I could not find matching licensed agents for {label} in our DLD-linked data. "
                "Try a nearby community such as Dubai Marina, Business Bay, or Palm Jumeirah."
            )
        return (
            "Understood: you asked for licensed agents in Dubai.\n\n"
            "I could not find matching licensed agents in our DLD-linked data right now."
        )
    five_star = all("five" in str(row.get("card_rank") or "").lower() for row in rows)
    lines = [build_agents_narrative(place=label, count=len(rows), five_star=five_star), ""]
    for index, row in enumerate(rows, start=1):
        name = row.get("name") or row.get("name_en") or "Agent"
        bits = []
        if row.get("card_rank"):
            bits.append(f"card rank {row['card_rank']}")
        if row.get("brn"):
            bits.append(f"BRN {row['brn']}")
        if row.get("license_number"):
            bits.append(f"licence {row['license_number']}")
        expiry = _broker_expiry(row.get("card_expiry_date"))
        if expiry:
            bits.append(f"card valid until {expiry}")
        if row.get("awards_count"):
            bits.append(f"{int(row['awards_count'])} recorded awards")
        detail = "; ".join(str(bit) for bit in bits if bit)
        lines.append(f"{index}. **{name}**")
        if detail:
            lines.append(f"   {detail}.")
        lines.append("")
    lines.append(
        "Want agents for a nearby community, or should I match projects in the same area next?"
    )
    return scrub_user_facing("\n".join(lines).rstrip())


_OUTSIDE_SKIP = re.compile(
    r"\b(?:agents?|brokers?)\b",
    re.I,
)


def _outside_dubai_market_reply(question):
    """Buy / area / project asks about another city: Dubai-only, said plainly."""
    text = question or ""
    if not text.strip() or _OUTSIDE_SKIP.search(text):
        return None
    from app.answers.advice_turn import advice_kind

    if advice_kind(text):
        return None  # "Compare Dubai and London without assuming my tax residence" wants a framework (AI-058)
    try:
        from app.retrieval.propai_catalog import outside_dubai_city

        city = outside_dubai_city(text)
    except Exception:
        return None
    if not city:
        return None
    return (
        f"ACOT only covers Dubai, so I don't have {city} data. "
        "I can rank Dubai areas for families, check what a budget buys, or compare "
        "projects — for example Dubai Hills Estate, Arabian Ranches, Dubai Marina, "
        "Business Bay or JVC. Which would you like?"
    )


def _outside_coverage_reply(question, asked=None):
    from app.retrieval.propai_catalog import outside_dubai_city
    city = asked or outside_dubai_city(question)
    if not city:
        return None
    answer = (
        "I can only show licensed agents in Dubai. "
        "Ask about an area such as Dubai Marina, Business Bay, or Palm Jumeirah."
    )
    return _broker_reply(question, answer)


# "What communities do you have?" / "full list of communities": the whole list from the data, not a top 10.
# Tolerates common typos (communintes, comunities); skips questions that narrow it (best, near, under...).
_COMMUNITY = r"com+u?n+\w{0,3}t(?:y|ies|ie|es|is|s)?"
_COMMUNITY_LIST = re.compile(
    rf"\b(?:full|complete|entire|whole)\s+list\b.*\b{_COMMUNITY}\b"
    rf"|\b(?:all|every)\s+(?:the\s+)?{_COMMUNITY}\b"
    rf"|\blist\s+(?:of\s+)?(?:all\s+)?(?:the\s+)?{_COMMUNITY}\b"
    rf"|\b{_COMMUNITY}\s+(?:do\s+)?(?:we|you|acot)\s+(?:have|cover|support|got)\b",
    re.I,
)
_COMMUNITY_NARROWED = re.compile(
    r"\b(?:best|top|cheap\w*|afford\w*|family|families|near|nearby|under|below|above|with|for|luxury|safe\w*|compare)\b",
    re.I,
)


def _project_detail_turn(question, conversation_memory=None, name=None, catalog_key=None):
    """Full detail for a named / on-screen project from Prop-AI. No model call.

    `name`: the project the turn resolver understood; otherwise it is read from the question.
    """
    from app.answers.intent_route import project_detail_subject
    from app.retrieval.propai_catalog import agent_projects

    name = name or project_detail_subject(question, conversation_memory)
    if not name:
        return None
    shown = None
    needle = name.strip().lower()
    for item in _active_projects(conversation_memory):
        label = str(item.get("name") or "").strip()
        if not catalog_key and label.lower() == needle:
            shown = item
            if label.lower() == needle:
                break
    rows = []
    try:
        rows, _ = agent_projects({"key": catalog_key} if catalog_key else {"name": name}, limit=6)
    except Exception:
        rows = []
    wanted = str((shown or {}).get("name") or name).strip().lower()
    exact = [
        row for row in rows
        if str(row.get("name") or "").strip().lower() == wanted
    ]
    picked = exact[0] if len(exact) == 1 else None
    if shown:
        merged = dict(shown)
        if picked and shown.get("id") and shown.get("id") == picked.get("id"):
            for key, value in picked.items():
                if value in (None, "", [], {}):
                    continue
                if key not in merged or merged.get(key) in (None, "", [], {}):
                    merged[key] = value
                elif key in {
                    "price", "developer_name", "community", "handover_time",
                    "description", "photos", "sales_count", "price_kind",
                    "bedroom_min", "bedroom_max", "size_min", "size_max",
                }:
                    merged[key] = value
        picked = merged
    if not picked:
        summary = _empty_structured_summary()
        return {
            "question": question,
            "standalone_question": question,
            "question_type": "search",
            "structured_summary": summary,
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "search",
                "structured_data": {
                    "community": [],
                    "projects": [],
                    "sub_communities": [],
                },
                "documents": [],
            },
            "use_fast": True,
            "fast_answer": (
                f'I do not have a project matching "{name}". '
                "Ask about one of the projects already on screen, or name the area."
            ),
            "context": None,
            "small_talk": None,
        }
    picked.setdefault("entity_type", "project")
    summary = _empty_structured_summary()
    summary["projects"] = [picked]
    summary["project_total"] = 1
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "structured_data": {
                "community": [],
                "projects": [picked],
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": _build_fast_structured_answer(question, summary),
        "context": None,
        "small_talk": None,
    }


def _place_detail_turn(question, conversation_memory=None):
    """Recorded sales and example projects for one community. No model call."""
    from app.answers.intent_route import place_detail_subject
    from app.answers.predict import (
        _place_keys,
        attach_latest_project_sales,
        fetch_place_trend,
        format_place_details,
        projects_for_place,
    )
    from app.retrieval.propai_catalog import agent_projects

    place = place_detail_subject(question, conversation_memory)
    if not place:
        return None
    try:
        trend = fetch_place_trend(place)
    except Exception:
        trend = None
    try:
        pool, _total = agent_projects({"communities": _place_keys(place)}, limit=40, sort="cheapest")
    except Exception:
        pool = []
    matched = attach_latest_project_sales(projects_for_place(place, pool))
    projects = matched if len(matched) <= 15 else matched[:8]
    answer = format_place_details(place, trend, projects, total=len(matched))
    summary = _empty_structured_summary()
    summary["projects"] = projects or []
    summary["project_total"] = len(matched)
    summary["community"] = [{"name": place, "entity_type": "community"}]
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "structured_data": {
                "community": summary["community"],
                "projects": projects or [],
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


# Meta asks about catalog calendar / max sale date — not "show me recent sales".
# Require "data" (or today/latest-sale-date) so listing browses stay on sales_list.
_DATA_FRESHNESS = re.compile(
    r"(?:"
    r"today'?s\s+date|"
    r"what(?:'s|\s+is)\s+today|"
    r"current\s+date|"
    r"latest\s+sale\s+date|"
    r"how\s+(?:fresh|current|up[\s-]?to[\s-]?date)\s+(?:is\s+)?(?:your\s+)?data|"
    r"as\s+of\s+when|"
    r"until\s+when\s+(?:is\s+)?(?:your\s+)?(?:sales?\s+)?data|"
    r"how\s+recent\s+(?:is\s+)?(?:your\s+|the\s+)?(?:sales?\s+)?data\b|"
    r"what(?:'s|\s+is)\s+the\s+(?:most\s+)?recent\s+data\b|"
    r"(?:most\s+)?recent.{0,40}?data.{0,80}?\b(?:sales?|dubai)\b|"
    r"(?:most\s+)?recent.{0,40}?(?:dubai\s+)?sales?\s+data\b|"
    r"latest.{0,40}?data.{0,80}?\b(?:sales?|dubai)\b|"
    r"data\s+(?:we|you)\s+have.{0,60}?\bsales?\b|"
    r"sales?\s+data\b.{0,60}?\b(?:most\s+)?recent\b|"
    r"freshest\s+(?:sales?\s+)?data\b"
    r")",
    re.I | re.S,
)


_DATE_ONLY_ASK = re.compile(
    r"\btoday'?s?\s+date\b|\bdate\s+today\b|\bwhat(?:'s|\s+is)\s+(?:the\s+)?(?:date|day)\b|"
    r"\bwhat\s+day\s+is\s+(?:it|today)\b|\bcurrent\s+date\b",
    re.I,
)
_DATA_WORDS = re.compile(
    r"\b(?:data|sales?|sold|rents?|rental|records?|transactions?|latest|recent|updated?|info(?:rmation)?)\b", re.I
)


def _data_freshness_turn(question, understood=False, *, calendar_only=False, metric=None):
    """Calendar today + latest recorded sale and rent dates. Never invent a scrape snapshot as today.

    `understood`: the turn resolver already decided this is a freshness ask, so skip the wording check.
    """
    # Runs before follow-up handling, so date asks never re-run an on-screen search.
    if not (understood or calendar_only) and not (_DATA_FRESHNESS.search(question or "") or _DATE_ONLY_ASK.search(question or "")):
        return None
    from datetime import date
    from app.retrieval.propai_catalog import fetch
    from app.answers.turn_resolve import market_today

    today = market_today()
    if calendar_only or (not metric and _DATE_ONLY_ASK.search(question or "")
                         and not _DATA_WORDS.search(question or "")):
        # "What is today's date?" gets the date, not a data report.
        answer = f"Today is **{today.strftime('%A, %d %B %Y')}**."
        summary = _empty_structured_summary()
        summary["data_freshness"] = {"today": today.isoformat()}
        return {
            "question": question, "standalone_question": question, "question_type": "general",
            "structured_summary": summary, "documents": [], "investment_analysis": None,
            "retrieval_result": {"question_type": "general",
                                 "structured_data": {"community": [], "projects": [], "sub_communities": []},
                                 "documents": []},
            "use_fast": True, "fast_answer": answer, "context": None, "small_talk": None,
            "action_status": "verified",
        }
    try:
        from app.database.postgres import CLEAN_SALE, DUBAI_TODAY_SQL

        row = fetch(
            f"select (select max(instance_date) from propai_sales where {CLEAN_SALE})::date as latest, "
            "       (select max(contract_start_date) from propai_rents"
            "         where deleted_at is null and contract_start_date <= "
            f"         {DUBAI_TODAY_SQL})::date as rent"
        )
        # fetch() returns ISO text; turn it back into dates so they read "18 Nov 2026".
        latest, rent = (
            date.fromisoformat(str(row[0][key])[:10]) if row and row[0].get(key) else None
            for key in ("latest", "rent")
        )
    except Exception as exc:
        print(f"data freshness lookup failed: {exc}")
        latest = rent = None
    if hasattr(latest, "isoformat"):
        latest_text = latest.strftime("%d %b %Y")
        latest_iso = latest.isoformat()
    elif latest:
        latest_text = str(latest)[:10]
        latest_iso = latest_text
    else:
        latest_text = None
        latest_iso = None
    today_text = today.strftime("%d %b %Y")
    rent_text = None
    if rent:
        rent_text = rent.strftime("%d %b %Y") if hasattr(rent, "strftime") else str(rent)[:10]
    refresh_text = None
    if metric in {"ingestion_date", "data_ingestion_date", "last_data_refresh"}:
        try:
            from app.market_refresh import _last_done

            refresh = _last_done()
            if refresh and refresh.tzinfo:
                from zoneinfo import ZoneInfo

                refresh_text = refresh.astimezone(ZoneInfo("Asia/Dubai")).strftime("%d %b %Y at %H:%M Dubai time")
        except Exception:
            logging.getLogger("acot.chat").info("Could not verify the ingestion timestamp")
    if metric in {"ingestion_date", "data_ingestion_date", "last_data_refresh"}:
        answer = (f"The latest logged data refresh completed on **{refresh_text}**." if refresh_text
                  else "I couldn’t verify a data ingestion timestamp from the refresh logs.")
        if latest_text:
            answer += f" The latest recorded sale is dated **{latest_text}**. That is the transaction date."
    elif metric in {"latest_lease_date", "lease_date", "latest_rent_date"}:
        answer = (f"The latest registered lease starts on **{rent_text}**."
                  if rent_text else "I couldn’t verify the latest registered lease date.")
    elif metric in {"latest_sale_date", "latest_recorded_sale", "recorded_sale_date", "sale_date",
                    "transaction_date", "latest_transaction_date"}:
        answer = (f"The latest recorded sale is dated **{latest_text}**."
                  if latest_text else "I couldn’t verify the latest recorded sale date.")
    elif latest_text:
        lines = [f"- **Sales:** Dubai Land Department sale transactions, up to **{latest_text}**"]
        if rent_text:
            lines.append(f"- **Rents:** registered rent contracts (Ejari), up to **{rent_text}**")
        lines.append("- **Projects:** the Dubai Land Department project register (developer, status, completion)")
        lines.append("- **Agents:** Dubai Land Department broker licence records")
        answer = (
            f"Today is **{today_text}** in Dubai. Latest dates in the recorded market data:\n\n"
            + "\n".join(lines)
            + "\n\nThese are transaction and lease dates. They do not give the date the records were imported."
        )
    else:
        answer = (
            f"Today is {today_text}. "
            "I could not read the latest sale date from the sales table right now."
        )
    summary = _empty_structured_summary()
    summary["data_freshness"] = {
        "today": today.isoformat(),
        "latest_sale_date": latest_iso,
        "latest_lease_date": rent.isoformat()[:10] if hasattr(rent, "isoformat") else str(rent)[:10] if rent else None,
        "last_data_refresh": refresh_text,
    }
    record_evidence("data_freshness", summary["data_freshness"])
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _documents_evidence(info):
    """The judge sees no links in a documents answer: the files go out as download cards beside the text."""
    return {**info, "delivery": "Each listed file is attached under the answer as a download card with its own "
            "signed link (valid about one hour); the answer text deliberately contains no links."} if info else info


def _fast_answer(question, answer, projects=None, question_type="general"):
    """Response shape for an answer built straight from the data (no model call)."""
    summary = _empty_structured_summary()
    summary["projects"] = list(projects or [])
    return {
        "question": question, "standalone_question": question, "question_type": question_type,
        "structured_summary": summary, "documents": [], "investment_analysis": None,
        "retrieval_result": {"question_type": question_type,
                             "structured_data": {"community": [], "projects": list(projects or []),
                                                 "sub_communities": []},
                             "documents": []},
        "use_fast": True, "fast_answer": answer, "context": None, "small_talk": None,
    }


_COMMUNITY_DEVELOPER_QUESTION = re.compile(
    r"(?:who\s+(?:(?:is|was)\s+(?:the\s+)?(?:master\s+)?developer\s+(?:of|for)|developed)"
    r"|(?:the\s+)?(?:master\s+)?developer\s+(?:of|for))\s+"
    r"(?:jvc|jumeirah village circle(?:\s*\(jvc\))?)(?:\s+in dubai)?[?.!]*",
    re.I,
)


def _community_developer_turn(question):
    if not _COMMUNITY_DEVELOPER_QUESTION.fullmatch((question or "").strip()):
        return None
    # Nakheel confirms its role for the master community:
    # https://www.nakheel.com/en/media-centre/blogs/detail/nakheel-neighbourhoods-in-dubai-with-high-roi-for-real-estate-buyers
    return _fast_answer(
        question,
        "**Nakheel** is the master developer of **Jumeirah Village Circle (JVC)**. "
        "Individual projects in JVC can have their own developers.",
    )


def _aed(value) -> str:
    return f"AED {int(round(float(value))):,}"


def _where(place) -> str:
    return f" in {place}" if place and str(place).strip().lower() != "dubai" else " in Dubai"


def _beds_label(beds) -> str:
    if beds is None:
        return ""
    return "studio " if int(beds) == 0 else f"{int(beds)}-bedroom "


def _rent_stat_turn(question, resolution):
    """Median / lowest / highest yearly rent for a place, from registered rent contracts."""
    from app.retrieval.propai_catalog import rent_stats

    place, beds, stat = resolution.get("place"), resolution.get("beds"), resolution.get("stat") or "average"
    if not place or str(place).strip().lower() == "dubai":
        return None  # "cheapest rents in Dubai" is an area ranking, handled by area_rank
    try:
        row = rent_stats([place], beds, beds)
    except Exception as exc:
        print(f"rent lookup failed: {exc}")
        row = None
    what = f"{_beds_label(beds)}rent{_where(place)}"
    if not row:
        return _fast_answer(question, f"I couldn't find registered rent contracts for a {what}.")
    low, high = row.get("typical_range_annual_aed") or [None, None]
    n = row.get("listings")
    # The single lowest / highest contract is usually a data error, so quote the cheaper / upper quarter.
    if stat == "cheapest" and low:
        lead = f"At the cheaper end, a yearly {what} costs about **{_aed(low)}** or less (lowest quarter of contracts)."
    elif stat == "highest" and high:
        lead = f"At the top end, a yearly {what} costs about **{_aed(high)}** or more (top quarter of contracts)."
    else:
        lead = f"The typical yearly {what} is **{_aed(row['median_annual_rent_aed'])}** (median)."
    detail = f"Most contracts fall between **{_aed(low)}** and **{_aed(high)}** a year" if low and high else ""
    answer = (
        f"{lead}\n\n"
        + (f"- {detail}\n" if detail else "")
        + f"- Based on **{n:,}** registered rent contracts since Sep 2025 (Dubai Land Department / Ejari)"
    )
    return _fast_answer(question, answer)


def _market_numbers(place):
    """Read one area's sales, rent and trend inputs from the PropAI database."""
    from app.answers.area_comparison import community_market_signals

    signals = dict(community_market_signals(place) or {})
    if (signals.get("sales_12m") or 0) < _MIN_SALES:
        # A median from a handful of sales swings wildly (Al Qusais: "+47%" from one sale).
        for key in ("price_psf", "price_psf_change_pct", "sales_change_pct", "growth_3y_pct", "gross_yield_pct"):
            signals[key] = None
    yld, growth = signals.get("gross_yield_pct"), signals.get("growth_3y_pct")
    signals["roi_pct"] = round(yld + growth, 1) if yld is not None and growth is not None else None
    return signals


_MIN_SALES = 30  # fewer recorded sales in 12 months than this: too few to quote a price or trend


def _pct(value) -> str:
    return f"{'+' if value > 0 else ''}{value}%"


_ROI_NOTE = ("This is an area-level benchmark before service charges, transaction fees, vacancy and mortgage costs. "
             "Actual ROI depends on the price paid, rent collected, costs and resale proceeds over the holding period.")


def _area_market_turn(question, resolution):
    """Rental yield, ROI, price per sq ft, price trend or an investment summary for one area."""
    from app.answers.area_comparison import areas_in

    named = areas_in(question)
    if len(named) >= 2:
        return _area_pair_turn(question, named[0], named[1])
    place = resolution.get("place")
    if not place or str(place).strip().lower() == "dubai":
        return None
    signals = _market_numbers(place)
    kind = resolution.get("kind") or "invest"
    profile = None
    if kind == "profile":
        from app.retrieval.web_context import area_profile

        profile = area_profile(place)
    if kind != "roi" and not signals.get("sales_12m") and signals.get("gross_yield_pct") is None:
        if profile:
            return _fast_answer(question, f"**{place}** at a glance\n\n{profile['text']}\n\n"
                                "I don't have enough recorded sales to summarize the local market.")
        return _fast_answer(question, f"I don't have enough recorded sales{_where(place)} to measure that.")
    psf, change = signals.get("price_psf"), signals.get("price_psf_change_pct")
    yld, roi, growth = signals.get("gross_yield_pct"), signals.get("roi_pct"), signals.get("growth_3y_pct")
    sales, sales_change = signals.get("sales_12m"), signals.get("sales_change_pct")
    years = signals.get("growth_years")
    span = f" ({years[0]} → {years[1]})" if years else ""
    trend = (f"**up {change}%**" if change and change > 0 else f"**down {abs(change)}%**" if change and change < 0
             else "**flat**") if change is not None else None
    where = _where(place)

    if kind == "roi":
        if roi is None:
            missing = [label for value, label in ((yld, "gross rental yield"), (growth, "comparable price history")) if value is None]
            return _fast_answer(question, f"I can’t estimate an area-level ROI{where} without {' and '.join(missing)}. "
                                          "The estimate combines an annual rental yield with historical price growth.")
        answer = (
            f"The area-level return benchmark for apartments{where} is about **{roi}% a year**, before costs.\n\n"
            f"- **Gross rental yield:** {yld}% from annual apartment rent relative to ready-home sale prices.\n"
            f"- **Historical price growth:** {_pct(growth)} a year in median price per sq ft{span}.\n"
            f"- **Calculation:** {yld}% gross yield plus ({_pct(growth)}) historical growth gives about **{roi}% a year**.\n"
            + (f"- **Recent context:** Median price per sq ft changed {_pct(change)} over the last 12 months.\n" if change is not None else "")
            + f"\n{_ROI_NOTE}"
        )
        return _fast_answer(question, answer)

    lines = []
    if kind == "yield":
        if yld is None:
            return _fast_answer(question, f"I can't measure a rental yield{where}: not enough rents and sales on record.")
        lead = (f"The estimated gross rental yield{where} is about **{yld}%** a year, based on "
                "median annual apartment rent divided by the median recorded price of ready apartments.")
        if roi is not None:
            lines.append(f"- **Total return (ROI):** about {roi}% a year once price growth ({_pct(growth)} a year) is added")
    elif kind == "psf":
        lead = (f"Homes{where} sell for a median **AED {psf:,} per sq ft** (last 12 months)."
                if psf is not None else f"I couldn't verify a median sale price per sq ft{where}.")
    elif kind == "trend":
        lead = (f"Prices{where} are {trend} over the last 12 months (median price per sq ft, now AED {psf:,})."
                if trend else f"I can't measure a price trend{where} yet.")
        if growth is not None:
            lines.append(f"- **Over 3 years:** {_pct(growth)} a year{span}")
    elif kind == "profile":
        lead = "**Property market**" if profile else f"**{place}** property market at a glance"
    else:
        lead = f"Here is how **{place}** looks as an investment (apartments, recorded sales and rents):"
        if roi is not None:
            lines.append(f"- **Estimated ROI:** about {roi}% a year (rental yield + price growth)")
    if kind != "psf" and psf:
        lines.append(f"- **Price:** AED {psf:,} per sq ft (median, last 12 months)")
    if kind not in ("trend",) and trend:
        lines.append(f"- **Price change:** {trend} vs the previous 12 months")
    if kind not in ("yield",) and yld is not None:
        lines.append(f"- **Rental yield:** about {yld}%")
    if sales:
        move = f" ({_pct(sales_change)} vs the year before)" if sales_change is not None else ""
        lines.append(f"- **Sales activity:** {sales:,} recorded sales in 12 months{move}")
    note = f"\n\n{_ROI_NOTE}" if kind == "invest" and roi is not None else ""
    market = lead + ("\n\n" + "\n".join(lines) if lines else "") + note
    if profile:
        market = f"**{place}** at a glance\n\n{profile['text']}\n\n{market}"
    return _fast_answer(question, market)


def _area_pair_turn(question, first, second):
    """Two areas side by side on the same market numbers ("Business Bay or Downtown for investment?")."""
    from app.answers.area_comparison import market_signals, official_area

    first, second = (n.title() if n.isupper() else n for n in (first, second))
    picks = {name: _market_numbers(name) for name in (first, second)}

    def row(label, key, fmt):
        values = [picks[name].get(key) for name in (first, second)]
        return f"- **{label}:** " + " vs ".join(
            f"{name} {fmt(v) if v is not None else 'n/a'}" for name, v in zip((first, second), values)
        )

    lines = [
        row("Price per sq ft", "price_psf", lambda v: f"AED {v:,}"),
        row("Price change (12 months)", "price_psf_change_pct", lambda v: f"{'+' if v > 0 else ''}{v}%"),
        row("Rental yield", "gross_yield_pct", lambda v: f"{v}%"),
        row("Estimated ROI (yield + price growth)", "roi_pct", lambda v: f"{v}% a year"),
        row("Sales in 12 months", "sales_12m", lambda v: f"{v:,}"),
    ]
    yields = {n: picks[n].get("gross_yield_pct") for n in (first, second)}
    growth = {n: picks[n].get("price_psf_change_pct") for n in (first, second)}
    verdict = []
    if all(v is not None for v in yields.values()) and yields[first] != yields[second]:
        verdict.append(f"**{max(yields, key=yields.get)}** earns more rent for the price")
    if all(v is not None for v in growth.values()) and growth[first] != growth[second]:
        verdict.append(f"**{max(growth, key=growth.get)}** has risen more in price over the last year")
    rois = {n: picks[n].get("roi_pct") for n in (first, second)}
    if all(v is not None for v in rois.values()) and rois[first] != rois[second]:
        verdict.append(f"**{max(rois, key=rois.get)}** has the higher estimated total return")
    answer = (
        f"**{first} vs {second}**, from the last 12 months of recorded sales and rents:\n\n" + "\n".join(lines)
        + ("\n\n" + "; ".join(verdict) + "." if verdict else "")
        + "\n\n" + _ROI_NOTE
    )
    return _fast_answer(question, answer)


def _predict_turn(question, resolution):
    """Price outlook for one area: the recorded trend and a projection from past growth, never a made-up price.
    Says plainly when there is not enough data."""
    place = resolution.get("place")
    if not place or str(place).strip().lower() == "dubai":
        return _fast_answer(question, "Which area should I look at? A price outlook needs one community, "
                                      "for example JVC, Business Bay or Dubai Creek Harbour.")
    words = "|".join(_SALE_QUANTITIES)
    horizon_match = re.search(rf"\bnext\s+(?:(?:\d+|{words})\s+)?(?:months?|quarters?|years?)\b", question, re.I)
    horizon = horizon_match[0].lower() if horizon_match else None
    if not horizon and (duration := re.search(
        rf"\b(\d+|{words})[- ](month|quarter|year)\s+"
        r"(?:(?:property|home|sale|rent|market|price)\s+){0,3}(?:outlook|forecast|projection)",
        question, re.I,
    )):
        number, unit = duration[1].casefold(), duration[2].casefold()
        count = int(number) if number.isdecimal() else _SALE_QUANTITIES[number]
        horizon = f"next {count} {unit}{'s' if count != 1 else ''}"
    signals = _market_numbers(place)
    psf, change = signals.get("price_psf"), signals.get("price_psf_change_pct")
    growth, years = signals.get("growth_3y_pct"), signals.get("growth_years")
    if psf is None and growth is None:
        when = f" for the {horizon}" if horizon else ""
        return _fast_answer(question, f"We don't have enough recorded sales{_where(place)} to show a price trend, "
                                      f"so I can't make a prediction there{when}.")
    if horizon and horizon not in {"next year", "next 1 year", "next 12 months"}:
        context = (f" The latest 12-month median was AED {psf:,} per sq ft"
                   + (f" ({_pct(change)} year over year)." if change is not None else ".")
                   if psf is not None else "")
        answer = (f"**Price outlook{_where(place)} for the {horizon}:** The available annual figures "
                  f"do not support a reliable estimate for that horizon.{context}")
        if re.search(r"\b(?:invalidate|change your|change the|disconfirm)\b", question, re.I):
            answer += (" Reassess if comparable sale prices and volumes move persistently in a different direction, "
                       "or if financing costs, confirmed new supply, or delivery dates materially change.")
        return _fast_answer(question, answer, question_type="prediction")
    lines = []
    if change is not None:
        lines.append(f"- **Last 12 months:** {_pct(change)} (median AED {psf:,} per sq ft)")
    if growth is not None:
        lines.append(f"- **Last 3 years:** {_pct(growth)} a year ({years[0]} → {years[1]})")
    if signals.get("sales_12m"):
        move = signals.get("sales_change_pct")
        lines.append(f"- **Sales activity:** {signals['sales_12m']:,} sales in 12 months"
                     + (f" ({_pct(move)} vs the year before)" if move is not None else ""))
    if growth is not None:
        outlook = (f"If the 3-year pace continued, prices{_where(place)} would be about **{_pct(growth)}** in a "
                   "year. That is a projection from past growth, not a forecast: rates, new supply and the "
                   "wider market can change it.")
    else:
        outlook = "There is not enough price history for a projection, only the last 12 months above."
    answer = (f"No one can predict prices exactly, but here is the recorded trend for apartments{_where(place)}:\n\n"
              + "\n".join(lines) + "\n\n" + outlook)
    return _fast_answer(question, answer, question_type="prediction")


_AREA_RANK_TEXT = {
    "cheapest_rent": ("lowest", "rent", "median yearly rent"),
    "priciest_rent": ("highest", "rent", "median yearly rent"),
    "cheapest_buy": ("lowest", "buy", "median apartment price"),
    "priciest_buy": ("highest", "buy", "median apartment price"),
    "best_yield": ("best", "yield", "gross rental yield"),
}


def _yield_tradeoff(rows, *, capped):
    """Interpret the displayed order without recomputing yields from separate medians."""
    name, price, rent, rate = (
        ("community", "typical_price", "typical_annual_rent", "gross_yield_pct") if capped
        else ("place", "price", "rent", "yield_pct")
    )
    if len(rows) < 2:
        return ""
    first, second = rows[:2]
    a, b = first[name], second[name]
    if f"{first[rate]:.2f}" == f"{second[rate]:.2f}":
        return (f"**{a}** and **{b}** have the same displayed gross yield. "
                "Compare service charges and likely vacancy before choosing between them.")
    if second[price] < first[price]:
        return (f"**{a}** led on gross yield, but **{b}** had a lower typical purchase price "
                f"({_aed(second[price])}). That may make it easier to buy into **{b}**.")
    if second[rent] > first[rent]:
        return (f"**{b}** had a higher typical annual rent ({_aed(second[rent])}). "
                f"**{a}** ranked higher for rent relative to purchase price.")
    return (f"**{a}** ranked ahead of **{b}** on rental income relative to purchase price. "
            "Higher running costs or longer vacancies could change that order.")


def _coalesce_yield_explanation(plan):
    """The ranking writer already compares its leading pair on the same gross-yield evidence."""
    actions = plan.get("actions") or []
    if len(actions) != 2 or plan.get("requested_action") != "area_rank":
        return None
    rank, explain = actions
    if (rank.get("requested_action") != "area_rank" or explain.get("depends_on") != 1
            or explain.get("requested_action") not in {"area_comparison", "guidance"}
            or explain.get("result_positions") not in (None, [], [1, 2])
            or explain.get("record_limit") not in (None, 2)
            or plan.get("record_limit") == 1
            or not explain.get("deliverables")):
        return None
    for step in (plan, rank, explain):
        if (step.get("subject") != "area" or step.get("requested_metric") != "gross_yield"
                or set(step.get("requested_metrics") or ()) - {"gross_yield"}
                or set(step.get("evidence_sources") or ()) - {"sales", "leases", "conversation"}
                or any(step.get(k) for k in ("qualifiers", "calculation", "attribute", "project",
                                             "developer", "sale_order", "metric", "timing", "result_page"))
                or any(d.get("kind") != "comparison" for d in step.get("deliverables") or ())):
            return None
        for key in ("place", "home_type", "beds", "ready", "budget_aed", "months", "month", "year"):
            if step.get(key) is not None and step[key] != plan.get(key):
                return None
        for key in ("constraints", "entities"):
            if any(item not in (plan.get(key) or []) for item in step.get(key) or ()):
                return None
    limit = plan.get("record_limit") or rank.get("record_limit")
    if limit == 1 or rank.get("record_limit") not in (None, limit):
        return None
    deliverables = list(plan.get("deliverables") or [])
    for action in actions:
        for item in action.get("deliverables") or ():
            if item not in deliverables:
                deliverables.append(item)
    return {**plan, "record_limit": limit, "actions": [], "secondary_actions": [], "deliverables": deliverables}


def _inclusive_cap_requested(question):
    return bool(re.search(r"\b(?:at or below|at most|up to|inclusive)\b", question, re.I))


def _keep_yield_cap(plan, memory, question):
    """Bind an explicit budget reference or a refinement of the active ranking."""
    if plan and plan.get("requested_action") == "area_rank" and (
            plan.get("requested_metric") == "gross_yield" or plan.get("kind") == "best_yield"):
        state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
        last = state.get("last_result") or {}
        constraints = plan.get("constraints") or ()
        if any(c["field"] == "personal_budget_aed" for c in constraints):
            plan = {**plan, "constraints": [
                {**c, "field": "budget_aed"} if c["field"] == "personal_budget_aed" else c for c in constraints]}
        edits = {c["field"]: c["operation"] for c in plan.get("constraints") or ()}
        continuing = (state.get("action") == "area_rank" and last.get("metric") == "gross_yield"
                      and plan.get("task_relation") == "continue")
        if continuing:
            plan = dict(plan)
            for field, slot, edit in (("beds", "beds", "bedrooms"), ("record_limit", "limit", "record_limit"),
                                      ("ready", "ready_only", "ready")):
                if plan.get(field) is None and edits.get(edit) in (None, "keep"):
                    plan[field] = state.get(slot)
            plan["constraints"] = [c for c in plan.get("constraints") or () if not (
                c["operation"] == "keep" and c["field"] in {"ready", "bedrooms", "record_limit"}
                and str(c.get("value")).lower() in {"none", "", str(plan.get("beds" if c["field"] == "bedrooms" else c["field"])).lower()})]
        referenced = bool(re.search(r"\b(?:my|our|same|previous|that)\s+(?:original\s+)?(?:budget|cap)\b", question, re.I))
        if (parse_budget_aed(question) is None and edits.get("budget_aed") in (None, "keep", "lte", "lt", "set")
                and (continuing or edits.get("budget_aed") == "keep" or referenced)):
            from app.answers.buyer_context import purchase_context_values
            amount = state.get("budget_aed") if continuing else None
            if not amount and (referenced or edits.get("budget_aed") == "keep"):
                amount = purchase_context_values(getattr(memory, "buyer_context", None))["budget_aed"]
            if not amount and (referenced or edits.get("budget_aed") == "keep"):
                amount = (getattr(memory, "buyer_brief", None) or {}).get("budget")
            if not amount and (referenced or edits.get("budget_aed") == "keep"):
                turns = getattr(memory, "turns", None) or []
                amount = (turns[-1].get("intent_attempt") or {}).get("purchase_budget") if turns else None
            if referenced and not amount and not plan.get("budget_aed"):
                return {**plan, "_unresolved_cap": True}
            caps = [c for c in plan.get("constraints") or () if c["field"] == "budget_aed"]
            if (type(amount) is int and amount > 0 and plan.get("budget_aed") in (None, amount)
                    and len(caps) <= 1 and all(c.get("value") in ("", None, str(amount), amount) for c in caps)):
                op = last.get("operator", "lte") if continuing else "lte"
                if edits.get("budget_aed") == "lt":
                    op = "lt"
                elif _inclusive_cap_requested(question):
                    op = "lte"
                return {**plan, "budget_aed": amount, "constraints": [
                    *(c for c in plan.get("constraints") or () if c["field"] != "budget_aed"),
                    {"field": "budget_aed", "operation": op, "value": str(amount)}]}
    if (not plan or plan.get("requested_action") != "area_rank"
            or plan.get("task_relation") != "continue"
            or plan.get("requested_metric") not in (None, "gross_yield")
            or not (plan.get("requested_metric") or plan.get("kind") == "best_yield")):
        return plan
    history = getattr(memory, "turns", None)
    prior = (history[-1].get("intent_attempt") or {}) if history else {}
    cap = prior.get("yield_cap")
    if (not cap or prior.get("action") != "area_rank" or parse_budget_aed(question) is not None
            or plan.get("budget_aed") not in (None, cap["amount"])):
        return plan
    constraints = plan.get("constraints") or []
    edits = [c for c in constraints if c.get("field") == "budget_aed"]
    if len(edits) > 1 or (edits and (
            edits[0].get("operation") not in {"keep", "lt", "lte", "set"}
            or edits[0].get("value") not in (None, "", cap["amount"], str(cap["amount"])))):
        return plan
    # A repair can restate a carried strict cap as inclusive. As in a
    # project search, preserve the bound unless the buyer changed it.
    if ((not edits or edits[0].get("operation") != "keep") and (
            plan.get("budget_aed") != cap["amount"] or cap["operator"] != "lt"
            or _inclusive_cap_requested(question))):
        return plan
    if (plan.get("record_limit") is None and cap.get("limit")
            and not any(c.get("field") == "record_limit" for c in constraints)):
        plan = {**plan, "record_limit": cap["limit"]}
    return {**plan, "budget_aed": cap["amount"], "constraints": [
        *(c for c in constraints if c.get("field") != "budget_aed"),
        {"field": "budget_aed", "operation": cap["operator"], "value": str(cap["amount"])}]}


def _bind_ranked_areas(plan, memory, question):
    """Resolve positions only against the active typed result, never a project page."""
    if not plan or not hasattr(memory, "get_dialogue_state") or plan.get("result_page"):
        return plan
    state = memory.get_dialogue_state()
    group = state.get("last_result") or {}
    names = group.get("communities") or []
    if state.get("action") != "area_rank" or not names or group.get("metric") != "gross_yield":
        return plan
    action = plan.get("requested_action")
    if plan.get("subject") not in (None, "unspecified", "area") or plan.get("project"):
        return plan
    positions = plan.get("result_positions") or []
    if not positions and action == "area_comparison" and hasattr(memory, "_extract_ordinal_pair"):
        positions = memory._extract_ordinal_pair(question) or []
    if positions:
        if (any(type(i) is not int or i < 1 or i > len(names) for i in positions)
                or len(set(positions)) != len(positions)):
            return {**plan, "_invalid_area_positions": True}
        selected = [names[i-1] for i in positions]
    else:
        selected = [e["name"] for e in plan.get("entities") or () if e.get("kind") == "area"
                    and e.get("role") in ("target", "reference") and e.get("name")]
        if not selected and plan.get("place"):
            selected = [plan["place"]]
        if not selected and action == "search" and group.get("preferred") and plan.get("task_relation") in {"continue", "switch"}:
            selected = [group["preferred"]]
        if not selected or not all(name in names for name in selected):
            return plan
    if action not in {"area_comparison", "recommend", "search"}:
        return plan
    if action == "search" and len(selected) != 1:
        return plan
    implicit_choice = (action == "search" and selected == [group.get("preferred")]
                       and selected[0].casefold() not in question.casefold())
    if not positions and plan.get("task_relation") == "new" and not implicit_choice:
        return plan
    for entity in plan.get("entities") or ():
        if entity.get("kind") == "project" or entity.get("role") in {"exclude", "replace"}:
            return plan
        name = str(entity.get("name") or "").strip()
        if entity.get("kind") == "area" and name and name not in selected and name.casefold() in question.casefold():
            # A planner can put a position label in both the target and position slots.
            from app.answers.chat_language import BEDROOM_NUMBERS
            from app.memory.conversation_memory import ConversationMemory
            token = name.casefold().removeprefix("number ").lstrip("#")
            position = int(token) if token.isdecimal() and len(token) <= 2 else (
                ConversationMemory._ordinal_to_number(token) or BEDROOM_NUMBERS.get(token))
            if position not in positions:
                return plan
    bound = {**plan, "subject": "area", "result_positions": [],
             "entities": [e for e in plan.get("entities") or () if e.get("kind") != "area"] +
                         [dict(kind="area", name=name, role="target") for name in selected],
             "place": selected[0] if len(selected) == 1 else None}
    if implicit_choice:
        bound["task_relation"] = "switch"
    if action == "search" and len(selected) == 1:
        bound["_selected_ranked_area"] = selected[0]
    edits = {c["field"]: c["operation"] for c in plan.get("constraints") or ()}
    for field, value, edit in (("beds", state.get("beds"), "bedrooms"), ("ready", state.get("ready_only"), "ready"),
                               ("home_type", group.get("home_type"), "property_type"),
                               ("budget_aed", state.get("budget_aed"), "budget_aed")):
        if bound.get(field) is None and edits.get(edit) in (None, "keep"):
            bound[field] = value
    if (action == "search" and len(selected) == 1 and bound.get("budget_aed")
            and "budget_aed" not in edits and bound["budget_aed"] == state.get("budget_aed")):
        bound["constraints"] = [*(bound.get("constraints") or ()), {
            "field": "budget_aed", "operation": group["operator"], "value": str(bound["budget_aed"])}]
    if action in {"area_comparison", "recommend"} and len(selected) >= 2:
        bound["_rank_selection"] = selected
    return bound


def _ranked_area_comparison(question, memory, decision):
    """Compare like-for-like facts from the displayed ranking only for an unchanged scope."""
    from app.answers.plan_scope import normalize_scope_slots

    state = memory.get_dialogue_state()
    group = state["last_result"]
    names = decision["_rank_selection"]
    metrics = set(decision.get("requested_metrics") or ()) | {decision.get("requested_metric")}
    # A planner may repeat active filters as "set". Check each assertion
    # against the saved cohort rather than treating repetition as an edit.
    slots = {"bedrooms": "beds", "budget_aed": "budget_aed", "property_type": "home_type",
             "ready": "ready", "months": "months"}
    for constraint in decision.get("constraints") or ():
        op, field = constraint.get("operation"), constraint.get("field")
        if field == "area" and op in {"set", "keep"} and constraint.get("value") in names:
            continue
        if field not in slots or (op not in {"set", "keep"} and not (
                field == "budget_aed" and op == group["operator"])):
            return None
        if op == "keep" and not constraint.get("value"):
            continue
        try:
            edited = normalize_scope_slots({"constraints": [{**constraint, "operation": "set"}]},
                                           project_comparison=True)
        except ValueError:
            return None
        expected = 12 if field == "months" else decision.get(slots[field])
        if edited.get(slots[field]) != expected or ("beds" in edited and edited["beds"] != state.get("beds")):
            return None
    if (metrics - {None, "gross_yield", "gross_rental_yield", "rental_income", "rental_income_potential",
                   "long_term_rental_income", "sale_statistics", "rental_statistics", "sale_count", "sales_count",
                   "rental_contract_count",
                   "investment_performance", "registered_rent", "median_annual_rent", "median_sale_price",
                   "recorded_sale_price", "net_income", "net_rental_income"}
            or decision.get("months") not in (None, 12) or decision.get("month") or decision.get("year")
            or decision.get("beds") != state.get("beds") or decision.get("ready") != state.get("ready_only")
            or decision.get("home_type") != group.get("home_type") or decision.get("budget_aed") != state.get("budget_aed")
            or decision.get("developer") or decision.get("qualifiers")):
        return None
    rows = [row for row in group["rows"] if row["place"] in names]
    if len(rows) != len(names):
        return None
    best = rows[0]
    preferred = best["place"] if best["yield_pct"] > rows[1]["yield_pct"] else None
    lead = (f"For rental income per dirham invested, I’d start with **{preferred}**. "
            f"It led this group on historical gross yield at **{best['yield_pct']:.2f}%**."
            if preferred else "The leading areas are tied on displayed gross yield.")
    scope = ("completed " if state.get("ready_only") else "") + _beds_label(state.get("beds")) + "apartments"
    if state.get("budget_aed"):
        scope += f" screened by typical sale price {'below' if group['operator'] == 'lt' else 'at or below'} {_aed(state['budget_aed'])}"
    counts = bool(metrics & {"sale_count", "sales_count", "rental_contract_count"})
    if counts and not all("sales" in r and "rents" in r for r in rows):
        return None
    lines = [lead, "", "| Community | Typical sale | Annual rent | Gross yield |" +
             (" Matched sales | Matched leases |" if counts else ""),
             "| --- | ---: | ---: | ---: |" + (" ---: | ---: |" if counts else "")]
    for r in rows:
        lines.append(f"| {r['place']} | {_aed(r['price'])} | {_aed(r['rent'])} | {r['yield_pct']:.2f}% |"
                     + (f" {r['sales']:,} | {r['rents']:,} |" if counts else ""))
    method = ("The yield is the median of matched project and bedroom group yields."
              if state.get("ready_only") or not state.get("budget_aed") else
              "Yields compare typical rent with sale price by bedroom type, weighted by sales count.")
    lines.extend(["", _yield_tradeoff(rows, capped=False), "",
                  f"DLD recorded sales and registered rents for {scope}, last 12 months. {method}",
                  "For long-term net income, compare service charges, maintenance and vacancy for each unit. "
                  "These gross figures cannot establish future income or which home will earn more after costs."])
    record_evidence("area_yield_ranking", {"rows": rows, "scope": scope, "months": 12, "method": method})
    memory.set_dialogue_state({**state, "last_result": {**group, "selected": names, "preferred": preferred}})
    turn = _fast_answer(question, "\n".join(lines), question_type="comparison")
    turn["comparison_has_internal_evidence"] = True
    return turn


def _area_rank_turn(question, resolution):
    """Dubai areas ranked by rent, price or gross yield (apartments, last 12 months)."""
    from app.retrieval.propai_catalog import area_ranking

    kind = resolution.get("kind") if resolution.get("kind") in _AREA_RANK_TEXT else None
    if kind is None:
        return None
    beds = resolution.get("beds")
    limit = resolution.get("limit") or 8
    budget = resolution.get("budget_aed")
    if kind == "best_yield" and budget and not resolution.get("ready"):
        from app.answers.analytical_context import comparison_bounds
        from app.answers.turn_resolve import market_today
        from app.retrieval.dld_query import _yield_rows

        today = market_today()
        start, end = comparison_bounds({"months": 12}, today)
        exclusive = resolution.get("exclusive", False)
        filters = [{"field": "property_type", "op": "eq", "value": "Apartment"},
                   {"field": "price", "op": "lt" if exclusive else "lte", "value": str(budget)}]
        if beds is not None:
            filters.append({"field": "bedrooms", "op": "eq", "value": str(beds)})
        spec = {"group_by": ["community"], "filters": filters, "limit": limit,
                "order_dir": "desc", "date_from": start, "date_to": end}
        rows, _ = _yield_rows(spec, today, screen_bedrooms=True)
        method = ("Gross yield is median rent per sq ft divided by median ready-home price per sq ft. "
                  "Part-share sales are left out. The typical sale and yearly rent are shown for context.")
        # The DLD spec uses "price" for both sales queries and yield screens.
        # Report the actual aggregation stage, not a row-level SQL price filter.
        record_evidence("area_yield_ranking", {
            "source": "Dubai Land Department recorded sales and registered rents (propai_sales and propai_rents)",
            "scope": {"place": "Dubai", "property_type": "apartment", "bedrooms": beds,
                      "limit": limit, "date_from": start, "through_inclusive": today.isoformat(),
                      "median_sale_price_aed": {"operator": "lt" if exclusive else "lte", "value": budget},
                      "budget_basis": "Filter each community and bedroom group's median sale price "
                                      "after calculating medians. No budget filter on individual sales."},
            "method": method, "minimum_sales_per_area": 20, "minimum_sales_and_rents_per_type": 10,
            "rows": rows,
        })
        cap = "below" if exclusive else "at or below"
        scope = (f"Dubai {_beds_label(beds)}apartments with median sale prices {cap} {_aed(budget)} "
                 f"({start} to {today.isoformat()})")
        if not rows:
            return _fast_answer(question, f"For {scope}, no area had enough matching records to rank. "
                                "Each bedroom type needs at least 10 sales and 10 rentals, and each area needs 20 eligible sales.")
        lines = [f"**{rows[0]['community']}** leads at **{rows[0]['gross_yield_pct']:.2f}%** "
                 f"indicative gross rental yield for {scope}.", "",
                 "| Area | Typical sale | Yearly rent | Gross yield |",
                 "| --- | ---: | ---: | ---: |"]
        for row in rows:
            lines.append(f"| {row['community']} | {_aed(row['typical_price'])} | "
                         f"{_aed(row['typical_annual_rent'])} | **{row['gross_yield_pct']:.2f}%** |")
        if takeaway := _yield_tradeoff(rows, capped=True):
            lines.extend(["", takeaway])
        lines.extend(["", method, "", "DLD sales and registered rents are historical benchmarks. "
                      "Check current asking prices, service charges and vacancy before buying."])
        turn = _fast_answer(question, "\n".join(lines))
        turn["_yield_cap"] = {"amount": budget, "operator": "lt" if exclusive else "lte", "limit": limit}
        turn["_ranked_areas"] = [{"place": r["community"], "price": r["typical_price"],
                                  "rent": r["typical_annual_rent"], "yield_pct": r["gross_yield_pct"]} for r in rows]
        return turn
    cap = (budget, resolution.get("exclusive", False)) if kind == "best_yield" and budget else None
    rows = area_ranking(kind, beds=beds, limit=limit, **({"ready_cap": cap} if cap else {}))
    if kind == "best_yield":
        record_evidence("area_yield_ranking", {
            "scope": {"place": "Dubai", "property_type": "apartment", "bedrooms": beds, "months": 12,
                      "ready": True, **({"project_bedroom_median_sale_aed": {
                          "operator": "lt" if cap[1] else "lte", "value": budget}} if cap else {})},
            "method": "Match ready apartment sales to single-unit 11–13 month leases in the same area, "
                      "project and bedroom category. At least 3 sales and 3 leases per group. Report the "
                      "median of group yields, each median rent per sq ft / median price per sq ft. "
                      "Part-share sales are left out. Price and rent are separate medians of group medians. "
                      "Require 200 matched leases, 100 sales and at least 2 projects per area.",
            "rows": rows,
        })
    word, _, measure = _AREA_RANK_TEXT[kind]
    homes = f"{_beds_label(beds)}apartments" if beds is not None else "apartments"
    if cap:
        homes = f"completed {homes} with project and bedroom group medians {'below' if cap[1] else 'at or below'} {_aed(budget)}"
    if not rows and cap:
        return _fast_answer(question, f"No area met the evidence minimums for {homes} over the last 12 months. "
                            "Each area needs at least 100 matched sales and 200 leases.")
    if not rows:
        return _fast_answer(question, "I don't have enough recorded data to rank areas for that.")
    def line(i, r):
        if kind == "best_yield":
            return (f"{i}. **{r['place']}** — about **{r['yield_pct']}%** "
                    f"(rent {_aed(r['rent'])}/yr, price {_aed(r['price'])})")
        if "rent" in kind:
            return f"{i}. **{r['place']}** — **{_aed(r['rent'])}** a year ({r['rents']:,} contracts)"
        return f"{i}. **{r['place']}** — **{_aed(r['price'])}** ({r['sales']:,} sales)"
    title = {"best_yield": f"Dubai areas with the **best gross rental yield** for {homes}",
             }.get(kind, f"Dubai areas with the **{word} {measure}** for {homes}")
    note = ("We compare different homes in the **same project and bedroom category**. For each group, "
            "we divide median rent per sq ft by median price per sq ft. Part-share sales are left out. "
            "The area's yield is the middle of those percentages, so it can differ from dividing the two typical amounts shown.\n\n"
            "Each area needs at least 100 matched sales, 200 leases and 2 projects. Service charges and vacancy reduce your return."
            if kind == "best_yield" else "Areas need enough contracts and sales to be ranked, so one odd building can't top the list.")
    if kind == "best_yield" and (takeaway := _yield_tradeoff(rows, capped=False)):
        note = takeaway + "\n\n" + note
    answer = (title + " (last 12 months):\n\n" + "\n".join(line(i, r) for i, r in enumerate(rows, 1))
              + "\n\n" + note)
    turn = _fast_answer(question, answer)
    if kind == "best_yield":
        turn["_ranked_areas"] = rows
        if cap:
            turn["_yield_cap"] = {"amount": budget, "operator": "lt" if cap[1] else "lte", "limit": limit}
    return turn


def _top_projects_turn(question, resolution):
    """Projects ranked by number of recorded sales."""
    from datetime import date
    from app.retrieval.propai_catalog import top_projects_by_sales

    year, place = resolution.get("year"), resolution.get("place")
    rows = top_projects_by_sales(place=place, year=year, limit=10)
    period = (f"in {year}" + (f" (to {date.today().strftime('%d %b')})" if year == date.today().year else "")
              if year else "in the last 12 months")
    if not rows:
        return _fast_answer(question, f"I found no recorded sales{_where(place)} {period}.")
    lines = [
        f"{i}. **{r['name']}** — {r['sales']:,} sales · median {_aed(r['median_price'])}"
        + (f" · {r['community']}" if r.get("community") else "")
        for i, r in enumerate(rows, 1)
    ]
    answer = (f"The **best-selling projects**{_where(place)} {period}, by number of recorded sales:\n\n"
              + "\n".join(lines) + "\n\nSource: Dubai Land Department sale records (off-plan and ready).")
    return _fast_answer(question, answer, question_type="search")


def _handover_turn(question, resolution, conversation_memory=None):
    """Most recently handed-over (or next to hand over) projects, straight from DLD project records."""
    from datetime import date
    from app.retrieval.propai_catalog import handover_projects

    year = resolution.get("year")
    when = "upcoming" if resolution.get("kind") == "upcoming" else "recent"
    if year:
        when = "upcoming" if int(year) >= date.today().year else "recent"
    place = resolution.get("place")
    where = f" in {place}" if place and str(place).strip().lower() != "dubai" else " in Dubai"
    try:
        projects = handover_projects(when, place, limit=10, year=year)
    except Exception as exc:
        print(f"handover lookup failed: {exc}")
        projects = []

    def month(row):
        value = row.get("handover_on")
        return date.fromisoformat(str(value)[:10]).strftime("%b %Y") if value else "date not recorded"

    def line(i, row):
        bits = [row.get("community"), row.get("developer_name")]
        detail = " · ".join(b for b in bits if b)
        if when == "upcoming":
            built = row.get("percent_completed")
            tail = f"planned **{month(row)}**" + (f" · {built:.0f}% built" if built is not None else "")
        else:
            tail = f"completed **{month(row)}**"
        return f"{i}. **{row.get('name')}** — {detail} · {tail}"

    if not projects:
        answer = (f"I couldn't find any recorded {'planned' if when == 'upcoming' else 'completed'} handovers"
                  f"{where}{f' in {year}' if year else ''}.")
    elif year:
        verb = "planned to hand over" if when == "upcoming" else "completed"
        answer = (
            f"Projects{where} {verb} in **{year}** (Dubai Land Department records):\n\n"
            + "\n".join(line(i, row) for i, row in enumerate(projects, 1))
            + ("\n\nPlanned dates often slip, so check the % built." if when == "upcoming" else "")
        )
    elif when == "upcoming":
        answer = (
            f"These projects{where} have the **nearest planned handover** (Dubai Land Department project records):\n\n"
            + "\n".join(line(i, row) for i, row in enumerate(projects, 1))
            + "\n\nPlanned dates often slip, so check the % built: a project at 10% is unlikely to hand over this month."
        )
    else:
        answer = (
            f"These are the **most recently handed-over** projects{where} (Dubai Land Department completion records):\n\n"
            + "\n".join(line(i, row) for i, row in enumerate(projects, 1))
            + f"\n\nThe newest completion on record is **{month(projects[0])}**. "
            "DLD records completions after handover, so a very recent one may not appear yet."
        )
    summary = _empty_structured_summary()
    summary["projects"] = projects
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "structured_data": {"community": [], "projects": projects, "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _project_count_turn(question, conversation_memory=None, understood=False):
    """How many residential projects are in Dubai — a grounded count.

    Saves dialogue_state so a follow-up "show me" can list projects (same idea
    as sales_count → show me → sales_list). `understood`: the turn resolver already
    decided this is a count, so the wording check is skipped.
    """
    if not understood and not _PROJECT_COUNT_ASK.search(question or ""):
        return None
    if _SALE_COUNT_ASK.search(question or ""):
        return None
    from app.retrieval.propai_catalog import count_projects

    try:
        n = count_projects()
    except Exception as exc:
        print(f"project count lookup failed: {exc}")
        return None
    answer = (
        f"There are **{n:,}** distinct residential projects in our Dubai data. "
        "Say **show me** if you want the list."
    )
    summary = _empty_structured_summary()
    summary["project_total"] = n
    _set_dialogue_state(
        conversation_memory,
        {
            "action": "project_count",
            "goal": None,
            "place": "Dubai",
            "beds": None,
            "budget_aed": None,
            "month": None,
            "year": None,
            "ready_only": False,
            "prefer_cheaper": False,
            "exclude_names": [],
            "offset": 0,
            "last_result": {"count": n, "project_total": n},
            "source_question": question,
        },
        replace=True,
    )
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _developer_rank_turn(question):
    """Top developers by recorded sale value over a lookback window."""
    if not _DEVELOPER_RANK_ASK.search(question or ""):
        return None
    from app.retrieval.propai_catalog import (
        parse_lookback_months,
        top_developers_by_value,
    )

    want = re.search(r"\b(?:top|which)\s+(\d{1,2})\b", question or "", re.I)
    limit = max(1, min(int(want.group(1)), 20)) if want else 5
    months = parse_lookback_months(question, default=12) or 12
    try:
        rows = top_developers_by_value(limit=limit, months=months)
    except Exception as exc:
        print(f"developer ranking unavailable: {exc}")
        return None
    if not rows:
        answer = (
            "I could not rank developers from recorded sales right now."
        )
    else:
        lines = [
            f"Here are the top {len(rows)} developers by recorded sales value "
            f"in Dubai over the last {months} months:",
            "",
        ]
        for index, row in enumerate(rows, start=1):
            lines.append(
                f"{index}. **{row['developer']}** — "
                f"AED {int(row['value']):,} across {int(row['sales']):,} sales"
            )
        answer = "\n".join(lines)
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": _empty_structured_summary(),
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "small_talk": None,
    }


def _chart_turn(question, conversation_memory, *, understood=False, sales_only=False):
    """A bar chart of the projects on screen: recent sale price by default, or sales count or yield when asked.
    The chart data goes out as data.chart and the app draws it; the answer text is one or two lines."""
    from app.answers.sales_window import sales_window, window_note

    text = question or ""
    if not understood and not _CHART_ASK.search(text):
        return None
    state = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
    from app.answers.analytical_context import active_analysis

    if not sales_only and (context := active_analysis(state)):
        return _analytical_chart_turn(question, context)
    shown = state.get("displayed_sales") if state.get("action") in {"sales_list", "sales_count", "sales_stat"} else None
    kind, rows = (None, []) if sales_only or shown else _shown_compare_rows(text, conversation_memory)
    if kind != "project" or len(rows) < 2:
        # Just listed recent sales for a place: chart those sales (price of each) instead.
        prior = _prior_sale_query(conversation_memory) or {}
        if shown or (prior.get("place") and not understood):
            from app.retrieval.propai_catalog import latest_sales
            sales = shown["records"] if shown else []
            if not shown:
                try:
                    window = prior.get("sales_window") or sales_window(prior.get("source_question"))
                    sales = latest_sales(
                        place=prior["place"], limit=prior.get("limit") or 8, offset=0, bedrooms=prior.get("bedrooms"),
                        year=prior.get("year"), month=prior.get("month"), months=window.get("months"),
                        catalog_place_level=prior.get("catalog_place_level"), sales_scope=prior.get("sales_scope"),
                        property_type=prior.get("sale_property_type"), max_price=prior.get("budget_aed"),
                        exclusive_max_price=prior.get("strict_budget", False),
                    ).get("sales") or []
                except Exception as exc:
                    print(f"sales chart unavailable: {exc}")
            bars = [{"label": f"{str(sale.get('project') or 'Sale').title()} ({str(sale.get('sold_on') or sale.get('date') or '')[:10]})",
                     "value": float(sale["price"]), "note": None}
                    for sale in sales if sale.get("price")]
            if bars:
                bars.sort(key=lambda b: -b["value"])
                place = str((shown or prior).get("place") or "Dubai")
                result = _fast_answer(
                    question,
                    f"The chart shows {len(bars)} recorded sales from {'the displayed sample' if shown else 'the selected period'} "
                    f"in {place}, highest price first. "
                    f"**{bars[0]['label']}** is highest at AED {int(bars[0]['value']):,}."
                    + window_note((shown or prior).get("window") or (shown or prior).get("sales_window") or {}),
                    question_type="general",
                )
                result["structured_summary"]["chart"] = {"title": f"Recent sales in {place}", "unit": "aed", "bars": bars,
                                                         "caption": "Each bar is one recorded sale, with its date. The bars do not measure market volume."}
                if shown:
                    record_evidence("charted_sales_sample", shown)
                return result
        return _fast_answer(question, "Which sale records or projects would you like me to chart?")

    def number(row, *keys):
        for key in keys:
            value = row.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return float(value)
        return None

    if re.search(r"\b(?:yields?|returns?|roi)\b", text, re.I):
        metric, title, unit, keys = "yield", "Gross rental yield", "percent", ("gross_yield_pct",)
    elif re.search(r"\b(?:sales?|sold|volume|activity|busiest|most)\b", text, re.I):
        metric, title, unit, keys = "sales", "Sales recorded in the last 12 months", "count", ("sales_count", "sales")
    else:
        metric, title, unit, keys = "price", "Recent sale price", "aed", ("price",)
    bars = [{"label": str(row.get("name")), "value": number(row, *keys),
             "note": (f"Recorded {str(row.get('last_sold_on') or row.get('last_sale'))[:10]}"
                      if metric == "price" and (row.get("last_sold_on") or row.get("last_sale")) else None)}
            for row in rows]
    charted = sorted((b for b in bars if b["value"] is not None), key=lambda b: -b["value"])[:12]
    left_out = len(bars) - len(charted)
    if len(charted) < 2:
        return _fast_answer(question, f"Most of these projects have no {title.lower()} on record, so there is not enough to chart. "
                                      "Try recent sale prices instead.")
    unit_text = {"aed": lambda v: f"AED {int(v):,}", "count": lambda v: f"{int(v):,} sales", "percent": lambda v: f"{v:.1f}%"}[unit]
    answer = (f"Here are the {len(charted)} projects as a bar chart, highest first. **{charted[0]['label']}** is highest at "
              f"{unit_text(charted[0]['value'])} and **{charted[-1]['label']}** lowest at {unit_text(charted[-1]['value'])}."
              + (f" {left_out} more have no figure on record, so they are not drawn." if left_out else "")
              + ("\n\nWant it by recent sale price instead, or compare two of these side by side?" if metric == "sales"
                 else "\n\nWant it by sales count instead, or compare two of these side by side?"))
    result = _fast_answer(question, answer, question_type="general")
    result["structured_summary"]["chart"] = {"title": title, "unit": unit, "bars": charted,
                                             "caption": "Median of each project's recorded sales in the last 12 months." if metric == "price" else None}
    return result


def _yield_projects_turn(question, conversation_memory=None):
    """Projects ranked by gross rental yield, from recorded sales and rent contracts. Only for a ranking ask
    ("best ... high rental yield"); the yield of one named place goes the existing area route."""
    text = question or ""
    if not (_YIELD_RANK_ASK.search(text) and _YIELD_RANK_NOUN.search(text) and _YIELD_RANK_WORDS.search(text)):
        return None
    if re.search(r"\b(?:compare|versus|vs)\b", text, re.I):
        return None
    from app.retrieval.propai_catalog import resolve_dubai_place, top_yield_projects

    place = extract_place(text)
    if place and str(place).strip().lower() == "dubai":
        place = None
    try:
        resolved = (resolve_dubai_place(place) or place) if place else None
    except Exception:
        resolved = place
    beds = parse_bedrooms(text)
    budget = parse_budget_aed(text)
    low = high = None
    if budget is not None:
        if _PRICE_FLOOR_ASK.search(text) and not _PRICE_CEILING_ASK.search(text):
            low = budget
        else:
            high = budget
    try:
        rows, total = top_yield_projects(max_price=high, min_price=low, place=resolved,
                                         bedrooms=beds[0] if beds else None, limit=6)
    except Exception as exc:
        print(f"yield ranking unavailable: {exc}")
        return None
    bits = (f" {_bed_label(beds[0])}" if beds else "") + _where(resolved)
    if high is not None:
        bits += f" under AED {int(high):,}"
    if low is not None:
        bits += f" above AED {int(low):,}"
    if not rows:
        answer = (f"I found no projects{bits} with enough recorded sales and rent contracts to measure a rental yield. "
                  "Try a wider budget or another community.")
    else:
        answer = (
            f"I found **{total:,}** projects{bits} with enough recorded sales and rents to measure a gross yield. "
            f"Here are the top {len(rows)}, highest yield first.\n\n"
            "Gross yield is the median yearly rent of recent contracts divided by the median recent sale price. It is a guide "
            "for comparing projects, before service charges, vacancy and fees, and it mixes unit types. "
            "Want me to compare these, or narrow it to a community or bedroom count?"
        )
    return _fast_answer(question, answer, projects=rows, question_type="search")


def _sql_project_browse_turn(question, conversation_memory=None):
    """Clear community project browse via Prop-AI SQL only — no rewrite/plan/agent.

    "Show me projects in JVC" and "2 bedroom apartments in Marina" were still
    paying hybrid planner / rewrite latency even though the answer is SQL.

    Phase 3: buy / best / family / afford stay on the recommend path — never
    answer those with a plain facts list.
    """
    text = question or ""
    from app.answers.intent_route import is_recommend_intent
    from app.answers.query_rewrite import has_exclusive_price_cap

    if is_recommend_intent(text, conversation_memory):
        return None
    if not re.search(
        r"\b(?:show|find|list|projects?|propert(?:y|ies)|apartments?|villas?|"
        r"townhouses?|flats?)\b",
        text,
        re.I,
    ):
        return None
    # Sales / sold asks are transaction answers, never a project gallery.
    if _TRANSACTION.search(text) or re.search(r"\b(?:sales?|sold)\b", text, re.I):
        return None
    if _PROJECT_COUNT_ASK.search(text) or _DEVELOPER_RANK_ASK.search(text):
        return None
    if re.search(
        r"\b(?:agents?|brokers?|compare|versus|\bvs\b|brochure|floor ?plans?|"
        r"invest(?:ment|ing)?|yield|roi)\b",
        text,
        re.I,
    ):
        return None
    if is_incomplete_home_browse(text):
        return None
    if asks_for_listings(text):
        return None

    place = extract_place(text)
    budget = parse_budget_aed(text)
    citywide = bool(
        re.search(r"\bin\s+dubai\b|\bdubai\b", text, re.I)
        and (not place or str(place).strip().lower() == "dubai")
    )
    if not place and not citywide:
        # Budget-only citywide: "projects starting above AED 5 million"
        if not (budget and re.search(r"\b(?:projects?|propert(?:y|ies)|apartments?)\b", text, re.I)):
            return None
        citywide = True

    from app.retrieval.propai_catalog import (
        browse_projects_near_budget,
        resolve_dubai_place,
    )

    try:
        resolved = resolve_dubai_place(place) or place if place else None
    except Exception:
        resolved = place
    if resolved and str(resolved).strip().lower() == "dubai":
        resolved = None
        citywide = True
    beds = parse_bedrooms(text)
    payload = {}
    if resolved:
        payload["communities"] = [resolved]
    if beds:
        payload["bedrooms"] = beds[0]
    from app.retrieval.propai_catalog import developers_in_question

    developers = developers_in_question(text)
    if developers:
        payload["developers"] = developers
    home_types = _browse_home_types(text)
    if home_types:
        payload["property_types"] = home_types
    if budget is not None:
        if _PRICE_FLOOR_ASK.search(text) and not _PRICE_CEILING_ASK.search(text):
            payload["min_price"] = budget
        else:
            payload["max_price"] = budget
            if has_exclusive_price_cap(text):
                payload["exclusive_max_price"] = True
                payload["allow_related_results"] = True
    if _READY_ONLY_ASK.search(text):
        payload["ready_only"] = True
    elif _OFF_PLAN_ASK.search(text):
        payload["offplan_only"] = True

    skip = []
    if wants_more_results(text):
        items = getattr(conversation_memory, "active_candidates", None) or []
        skip = [
            str(item.get("name") or "").strip()
            for item in items
            if isinstance(item, dict) and str(item.get("name") or "").strip()
        ]

    if skip:
        sort = "more"
    elif payload.get("min_price") is not None:
        sort = "priciest"
    elif payload.get("max_price") is not None or beds:
        sort = "cheapest"
    else:
        sort = "latest_handover"

    try:
        rows, total, budget_meta = browse_projects_near_budget(
            payload,
            limit=10,
            sort=sort,
            skip_names=skip or None,
        )
    except Exception as exc:
        print(f"SQL project browse unavailable: {exc}")
        return None
    if not rows:
        # Honest empty answer for ready/budget filters instead of falling to the LLM.
        if (payload.get("ready_only") or payload.get("min_price") or payload.get("max_price")
                or payload.get("developers") or payload.get("property_types")):
            where = resolved or "Dubai"
            bits = []
            if payload.get("ready_only"):
                bits.append("ready")
            if beds:
                bits.append(_bed_label(beds[0]))
            if payload.get("property_types"):
                bits.append(" or ".join(payload["property_types"]))
            if payload.get("developers"):
                bits.append("by " + " or ".join(d.title() for d in payload["developers"]))
            bits.append(f"in {where}")
            if payload.get("max_price") is not None:
                bits.append(f"under AED {int(payload['max_price']):,}")
            if payload.get("min_price") is not None:
                bits.append(f"starting above AED {int(payload['min_price']):,}")
            relax = [opt for cond, opt in (
                (payload.get("developers"), "include other developers"),
                (payload.get("property_types"), "include apartments"),
                (beds, "change the number of bedrooms"),
                (payload.get("max_price") is not None, "raise the budget"),
                (payload.get("ready_only"), "include off-plan"),
                (resolved, "look in nearby communities"),
            ) if cond]
            answer = (
                "I found no matching projects for "
                + " ".join(bits)
                + " in the last 12 months of recorded sales."
                # ACOT QA R07: when filters exclude everything, offer the one to relax instead of a dead end.
                + (f"\n\nTo widen the search I can relax one filter: {', '.join(relax[:-1]) + ' or ' + relax[-1] if len(relax) > 1 else relax[0]}. "
                   "Which would you like me to change?" if relax else "")
            )
            summary = _empty_structured_summary()
            summary["project_total"] = 0
            if resolved:
                summary["catalog_place"] = str(resolved).strip()
            return {
                "question": question,
                "standalone_question": question,
                "question_type": "search",
                "structured_summary": summary,
                "documents": [],
                "investment_analysis": None,
                "retrieval_result": {
                    "question_type": "search",
                    "structured_data": {
                        "community": [],
                        "projects": [],
                        "sub_communities": [],
                    },
                    "documents": [],
                },
                "use_fast": True,
                "fast_answer": answer,
                "context": None,
                "small_talk": None,
            }
        return None

    summary = _empty_structured_summary()
    summary["projects"] = rows
    summary["catalog_place"] = str(resolved or "Dubai").strip()
    applied = _applied_filters(payload, beds[0] if beds else None, resolved)
    summary["applied_filters"] = applied
    summary["show_applied_price"] = payload.get("max_price") is not None or payload.get("min_price") is not None
    summary["split_launches"] = bool(payload.get("developers") or _SPLIT_ASK.search(text))
    if _CONSTRAINT_ASK.search(text):
        getter = getattr(conversation_memory, "get_dialogue_state", None)
        prior = (getter() if callable(getter) else getattr(conversation_memory, "dialogue_state", None)) or {}
        dropped = [b for b in (
            f"in {prior['place']}" if prior.get("place") and prior.get("place") != resolved else None,
            _bed_label(prior["beds"]) if prior.get("beds") is not None and (not beds or prior["beds"] != beds[0]) else None,
            f"budget AED {int(prior['budget_aed']):,}" if prior.get("budget_aed") and prior.get("budget_aed") != budget else None,
        ) if b]
        summary["constraint_note"] = (
            "**Kept from your request:** " + (", ".join(applied) or "no filters") + ". "
            + ("**Replaced from the last search:** " + ", ".join(dropped) + ", because you changed them."
               if dropped else "Nothing else was carried over from an earlier search.")
        )
    if budget_meta and budget_meta.get("budget_miss"):
        summary["budget_miss"] = True
        summary["asked_max_price"] = budget_meta.get("asked_max_price")
        summary["lowest_price"] = budget_meta.get("lowest_price")
        summary["project_total"] = len(rows)
        if summary.get("constraint_note"):
            summary["constraint_note"] = (
                "**The price cap applied to the original search.** The related options shown here exceed it."
            )
    else:
        summary["project_total"] = total or len(rows)
    _set_dialogue_state(
        conversation_memory,
        {
            "action": "search",
            "place": resolved or ("Dubai" if citywide else None),
            "beds": beds[0] if beds else None,
            "budget_aed": budget,
            "strict_budget": bool(payload.get("exclusive_max_price") and not payload.get("allow_related_results")),
            "month": None,
            "year": None,
            "ready_only": bool(payload.get("ready_only")),
            "offplan_only": bool(payload.get("offplan_only")),
            "prefer_cheaper": sort == "cheapest",
            "exclude_names": skip or [],
            "offset": 0,
            "last_result": {"project_total": summary["project_total"]},
            "source_question": question,
            "goal": None,
        },
        replace=True,
    )
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "_catalog_page": True,
            "structured_data": {
                "community": [],
                "projects": rows,
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": _build_fast_structured_answer(question, summary),
        "context": None,
        "small_talk": None,
    }


def _community_list_turn(question):
    text = question or ""
    if not _COMMUNITY_LIST.search(text) or _COMMUNITY_NARROWED.search(text):
        return None
    from app.database.postgres import fetch
    try:
        # Prop-AI only — never the retired Bayut `listings` table.
        projects = fetch(
            "select coalesce(nullif(btrim(master_project), ''), area) as name, count(*)::int as n "
            "from propai_projects "
            "where coalesce(name, '') <> '' "
            "and coalesce(nullif(btrim(master_project), ''), area) is not null "
            "group by 1"
        )
        places = fetch(
            "select btrim(label) as name, coalesce(sales_count, 0)::int as n "
            "from propai_places where level in ('area', 'master') "
            "and coalesce(btrim(label), '') <> ''"
        )
    except Exception:
        return None
    rows: dict[str, dict] = {}
    for kind, found in (("projects", projects), ("sales", places)):
        for row in found or []:
            key = re.sub(r"\s*\([^)]*\)", "", row["name"]).strip().lower()
            entry = rows.setdefault(key, {"name": row["name"], "projects": 0, "sales": 0})
            entry[kind] += row["n"]
    if not rows:
        return None
    ordered = sorted(rows.values(), key=lambda r: (-r["projects"], -r["sales"], r["name"]))
    lines = [
        f"We have {len(ordered)} communities in Prop-AI. Here is the full list, busiest first:",
        "",
        "| Community | New projects | Sales signal |",
        "|---|---|---|",
    ]
    for row in ordered:
        lines.append(f"| {row['name']} | {row['projects'] or '-'} | {row['sales'] or '-'} |")
    lines += ["", "Ask about any of them for prices, sales or projects, for example \"Tell me about Dubai Marina\"."]
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "general",
        "structured_summary": _empty_structured_summary(),
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "general",
            "structured_data": {"community": [], "projects": [], "sub_communities": []},
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": "\n".join(lines),
        "context": None,
        "small_talk": None,
    }


def _broker_turn(question, conversation_memory):
    identity_question = question
    question = repair_typed_question(question)
    if (shown := _shown_agents_followup(identity_question, conversation_memory)) is not None:
        return shown
    if not (_is_broker_question(identity_question, conversation_memory) or _is_broker_question(question, conversation_memory)):
        return None
    from app.retrieval.propai_catalog import is_outside_dubai, known_dubai_label, list_brokers, resolve_dubai_place
    blocked = _outside_coverage_reply(question)
    if blocked:
        return blocked
    if _broker_identity_unsupported(identity_question):
        nationality, gender, both = _broker_identity_filters(identity_question)
        labels = [label for label in (nationality, "female and male" if both else gender) if label]
        wanted = " and ".join(labels)
        return _broker_reply(question, f"Nationality and gender are unverified. I can’t filter for {wanted} agents.")
    place = _broker_place(question, conversation_memory)
    if place and is_outside_dubai(place):
        return _outside_coverage_reply(question, place.strip())
    if place:
        needle = place.strip().lower()
        on_screen = False
        for item in getattr(conversation_memory, "active_candidates", None) or []:
            if not isinstance(item, dict):
                continue
            if needle in {
                str(item.get("community") or "").strip().lower(),
                str(item.get("name") or "").strip().lower(),
            }:
                on_screen = True
                break
        if not on_screen:
            resolved = resolve_dubai_place(place)
            if resolved is None:
                # Retry after budget noise (AED / starting above / million).
                cleaned = _strip_broker_budget(place)
                resolved = resolve_dubai_place(cleaned) if cleaned else None
            if resolved is None:
                return _broker_reply(
                    question,
                    "I will show only licensed agents in Dubai. "
                    "Ask about an area such as Dubai Marina, Business Bay, or Palm Jumeirah.",
                )
            place = resolved
        # Whole-market Dubai: list top Prop-AI agents citywide (not a fake community).
        if str(place).strip().lower() == "dubai":
            place = "Dubai"
    if _broker_identity_unsupported(question):
        nationality, gender, _both = _broker_identity_filters(question)
        wanted = []
        if nationality:
            wanted.append(nationality)
        if gender:
            wanted.append(gender)
        label = " and ".join(wanted) if wanted else "nationality or gender"
        answer = (
            "Our DLD agent records don't include nationality or gender, "
            f"so I can't show only {label} agents."
        )
        return _broker_reply(question, answer)
    name, brn = _broker_lookup(question, conversation_memory)
    if name and not brn and (is_outside_dubai(name) or known_dubai_label(name)):
        name = None
    follow_up = bool(place or re.search(r"\b(?:this|these|those|for)\b", question or "", re.I))
    limit = 5 if follow_up else 8
    band = _broker_band(conversation_memory, place) if follow_up and not name and not brn else None
    # "top / best agents" → Five Star Prop-AI ranks even for citywide Dubai.
    if not name and not brn and re.search(
            r"\b(?:top|best|five[\s-]?star|5[\s-]?star|recommend\w*|suggest\w*|good|trusted|reliable|reputable|"
            r"need|want|looking\s+for)\b", question or "", re.I):
        band = "top"
    rows = list_brokers(name=name, brn=brn, limit=limit, place=place, band=band)
    if name and not rows:
        rows = list_brokers(limit=limit, place=place, band=band)
        label = place
        answer = (
            f'I couldn\'t find a licensed agent matching "{name}" in our DLD data. '
            + _format_brokers(rows, label=label)
        )
    else:
        answer = _format_brokers(rows, label=place)
    # Cards render each agent — keep the rich lead, drop the duplicated numbered list.
    if rows:
        kept = []
        for part in answer.split("\n\n"):
            if re.match(r"^\d+\.\s+\*\*", (part or "").strip()):
                break
            kept.append(part)
        answer = "\n\n".join(kept).rstrip()
        if "Want agents for a nearby" not in answer:
            answer += (
                "\n\nWant agents for a nearby community, or should I match projects "
                "in the same area next?"
            )
    return _broker_reply(question, answer, rows)


_SHORTLIST_RECOMMEND = re.compile(
    r"\b(?:"
    r"which (?:one |of these |of those )?(?:is|are) (?:the )?best|"
    r"which of these (?:is|are) better|"
    r"which (?:of these |ones? |of those )?(?:should|would) i|"
    r"what should i (?:pick|choose|buy)|"
    r"which (?:project|property) is (?:the )?best|"
    r"tell(?: me)? which (?:project|property|one) is (?:the )?best|"
    r"best (?:property|project|apartment|option) to (?:invest|buy|live)|"
    r"best to live|"
    r"tell(?: me)? (?:which |the )?best|"
    r"recommend (?:one|one of these|the best|among these)|"
    r"best (?:one|option|pick|project|apartment)(?:\s+of these)?|"
    r"pick (?:one|for me)|"
    r"which of these (?:do you )?recommend"
    r")\b",
    re.I,
)
_COMPARE_WORD = re.compile(r"\bcompar(?:e|ison|ing)\b", re.I)
_COMPARE_ALL = re.compile(r"\b(?:all|every|each)\b", re.I)
_SHOWN_RENTALS = re.compile(
    r"\b(?:apartments?|rentals?|listings?|studios?|to live)\b",
    re.I,
)
_COMPARE_FIRST_N = re.compile(
    r"\b(?:first|top)\s+(two|three|four|both|2|3|4)\b|\b(?:both|the two)\b",
    re.I,
)
_COMPARE_N = {"two": 2, "three": 3, "four": 4, "both": 2, "2": 2, "3": 3, "4": 4}
_COMPARE_ALL_LIMIT = 12


def _active_projects(conversation_memory) -> list[dict]:
    items = getattr(conversation_memory, "active_candidates", None) or []
    return [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("entity_type") or "project").lower() == "project"
        and item.get("name")
        and not _is_listing_row(item)
    ]


def _is_listing_row(item: dict) -> bool:
    kind = str(item.get("entity_type") or "").lower()
    if kind == "listing":
        return True
    if kind == "project":
        return False
    return bool(item.get("listing_id") or item.get("rent_frequency") or item.get("title"))


def _active_listings(conversation_memory) -> list[dict]:
    items = getattr(conversation_memory, "active_candidates", None) or []
    rows = []
    for item in items:
        if not isinstance(item, dict) or not _is_listing_row(item):
            continue
        if item.get("name") or item.get("title"):
            rows.append(item)
    return rows


def _rankable_listing(item: dict) -> dict:
    beds = item.get("beds")
    rent = item.get("rent_frequency") or item.get("price_kind")
    size = item.get("size_sqft") or item.get("size")
    if isinstance(size, dict):
        size = size.get("min") if size.get("min") is not None else size.get("max")
    property_type = item.get("property_type")
    if not property_type:
        types = item.get("property_types") or []
        if isinstance(types, list):
            property_type = next((value for value in types if value), None)
        elif types:
            property_type = types
    return {
        **item,
        "id": item.get("id") or item.get("listing_id"),
        "name": item.get("name") or item.get("title"),
        "price": item.get("price") or item.get("price_aed"),
        "price_kind": item.get("price_kind") or ("yearly rent" if rent else "price"),
        "size_sqft": size,
        "baths": item.get("baths") if item.get("baths") is not None else item.get("bathrooms"),
        "property_type": property_type,
        "bedroom_min": item.get("bedroom_min") if item.get("bedroom_min") is not None else beds,
        "bedroom_max": item.get("bedroom_max") if item.get("bedroom_max") is not None else beds,
        "entity_type": "listing",
    }


def _shown_compare_rows(question, conversation_memory) -> tuple[str, list[dict]]:
    projects = _active_projects(conversation_memory)
    listings = _active_listings(conversation_memory)
    rent_ask = bool(_SHOWN_RENTALS.search(question or ""))
    if listings and (rent_ask or len(projects) < 2):
        return "listing", [_rankable_listing(row) for row in listings]
    if len(projects) >= 2:
        return "project", projects
    if len(listings) >= 2:
        return "listing", [_rankable_listing(row) for row in listings]
    return "", []


def _shown_compare_limit(question: str) -> int | None:
    """How many on-screen projects a compare follow-up asked for, or None."""
    text = question or ""
    if not _COMPARE_WORD.search(text):
        return None
    if _COMPARE_ALL.search(text):
        return _COMPARE_ALL_LIMIT
    match = _COMPARE_FIRST_N.search(text)
    if not match:
        return None
    token = (match.group(1) or "both").lower()
    return _COMPARE_N.get(token, 2)


def _on_screen_compare_or_pick(question, conversation_memory) -> bool:
    """True when the ask ranks/compares live cards (not explain/why follow-ups)."""
    _kind, available = _shown_compare_rows(question, conversation_memory)
    if len(available) < 2:
        return False
    # Compare-all / first-N table asks.
    if _shown_compare_limit(question):
        return True
    # "tell me the best" / which-is-best picks — not "why are these good".
    if _SHORTLIST_RECOMMEND.search(question or ""):
        return True
    return False


def _compare_shown_turn(question, conversation_memory, *, understood=False, record_limit=None,
                        selected_names=(), excluded_names=(), project_rows=None, sales_metric=None, attach_sales=True,
                        selected_display=False):
    """Compare N (or all) on-screen projects or rentals in a table + Acot Recommend."""
    limit = record_limit or _shown_compare_limit(question) or (_COMPARE_ALL_LIMIT if understood else None)
    if not limit:
        return None
    if not understood and _TRANSACTION.search(question or ""):
        return None
    kind, available = ("project", project_rows) if project_rows is not None else _shown_compare_rows(question, conversation_memory)
    if selected_names or excluded_names:
        from app.answers.plan_scope import select_displayed_candidates

        available = select_displayed_candidates(available, selected_names, excluded_names)
    rows = available[:limit]
    if len(rows) < 2:
        return None
    if kind == "project" and (project_rows is None or selected_display) and not sales_metric and _SHORTLIST_RECOMMEND.search(question or ""):
        from app.answers.intent_turns import eligible_shown_projects

        scope = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
        rows = eligible_shown_projects(question, rows, scope)
        if len(rows) < 2:
            return _fast_answer(question, "I couldn’t verify two displayed projects that meet all the requested requirements.")
    from app.answers.recommend import format_compare_table, format_recorded_sales_comparison, rank_projects, wanted_bedrooms

    # Keep every on-screen option in the table; evidence still informs the score.
    if sales_metric:
        answer, recommendation = format_recorded_sales_comparison(rows, sales_metric)
        ranked = {"recommendation": recommendation}
    else:
        ranked = rank_projects(
            rows, wanted_beds=wanted_bedrooms(question), attach_sales=(kind == "project" and attach_sales),
            goal="compare", require_evidence=False,
        )
        answer = format_compare_table(rows, ranked)
    summary = _empty_structured_summary()
    # Cards show the compared set; memory keeps the fuller shortlist via preserve logic.
    if kind == "listing":
        summary["listings"] = rows
        summary["listing_total"] = len(rows)
        data = {"community": [], "projects": [], "sub_communities": [], "listings": rows}
    else:
        summary["projects"] = rows
        summary["project_total"] = len(rows)
        data = {"community": [], "projects": rows, "sub_communities": []}
    summary["recommendation"] = ranked.get("recommendation")
    summary["comparison"] = True
    recommendation = ranked.get("recommendation") or {}
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "comparison",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "comparison",
            "structured_data": data,
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "shown_comparison": {
            "compared_count": len(rows),
            "has_recommendation": bool(ranked.get("winner") or recommendation.get("name") or recommendation.get("tied")),
            "recorded_sales_basis": bool(sales_metric),
        },
        "context": None,
        "small_talk": None,
    }


def _shortlist_recommend_turn(question, conversation_memory, *, project_rows=None, scope=None, requested_goal=None,
                             record_limit=None):
    """Rank a verified selection, or use the existing on-screen legacy path."""
    if project_rows is not None:
        kind, available = "project", project_rows
    else:
        if _shown_compare_limit(question):
            return None
        if _TRANSACTION.search(question or ""):
            return None
        try:
            from app.answers.turn_act import is_casual_speech

            if is_casual_speech(question):
                return None
        except Exception:
            pass
        from app.answers.intent_route import classify_intent

        route = classify_intent(question, conversation_memory)
        # "best project in Dubai Marina for family" is a fresh place-scoped recommend.
        # Do not re-rank whatever cards happen to be on screen just because the
        # sentence contains "best project".
        kind = str(route.get("kind") or "")
        subject = str(route.get("subject") or "").strip().lower()
        if (
            kind in {
                "filtered", "afford", "cheapest", "family_areas", "open_best",
                "yield_areas", "ready_offplan", "split",
            }
            and subject
            and subject != "on_screen"
        ):
            return None
        pick = bool(_SHORTLIST_RECOMMEND.search(question or ""))
        explain = bool(
            re.search(r"\b(?:why|explain|good for|suit|fit)\b", question or "", re.I)
        )
        # Attribute asks ("which of these have 2 beds") stay off this path.
        if not pick and not explain and route.get("kind") != "shortlist":
            return None
        if not pick and not explain:
            # classify shortlist alone is not enough unless it is a pick/explain ask.
            return None
        kind, available = _shown_compare_rows(question, conversation_memory)
        if len(available) < 2:
            return None
    from app.answers.recommend import (
        format_explain_on_screen,
        format_shortlist,
        rank_projects,
        wanted_bedrooms,
    )

    selected = available[:_COMPARE_ALL_LIMIT]
    state = {}
    if conversation_memory is not None:
        if hasattr(conversation_memory, "get_dialogue_state"):
            state = conversation_memory.get_dialogue_state() or {}
        else:
            state = getattr(conversation_memory, "dialogue_state", None) or {}
    if scope is not None:
        state = scope
    if kind == "project":
        from app.answers.intent_turns import eligible_shown_projects

        selected = eligible_shown_projects(question, selected, state)
        if not selected:
            return _fast_answer(question, "I couldn’t verify that any of the displayed projects meet all the requested requirements.")
        for row in selected:
            if row.get("sale_evidence_scoped") and row.get("rent_contracts") is not None:
                row["rent_count"] = row["rent_contracts"]
    # Prefer the ask's goal over stale browse state (e.g. "best to invest").
    q = question or ""
    if requested_goal:
        goal = requested_goal
    elif re.search(r"\binvest\b", q, re.I):
        goal = "invest"
    elif re.search(r"\bfamil", q, re.I):
        goal = "family"
    elif re.search(r"\b(?:afford|budget|cheap)\b", q, re.I):
        goal = "budget"
    elif re.search(r"\b(?:ready|handover|completed)\b", q, re.I):
        goal = "ready"
    else:
        goal = state.get("goal") or "compare"
    ranked = rank_projects(
        selected,
        wanted_beds=state.get("beds") if project_rows is not None else wanted_bedrooms(question) or state.get("beds"),
        budget_aed=state.get("budget_aed"),
        attach_sales=(kind == "project"),
        goal=goal,
    )
    if kind == "project":
        restored = []
        for item in ranked.get("ranked") or []:
            row = item.get("row") or {}
            if row.get("sale_evidence_scoped"):
                item = dict(item)
                if row.get("sales_count") is not None:
                    item["sales_count"] = row["sales_count"]
                if row.get("rent_contracts") is not None:
                    item["rent_count"] = row["rent_contracts"]
            restored.append(item)
        ranked = {**ranked, "ranked": restored}
    if type(record_limit) is int and record_limit > 0:
        ranked = {**ranked, "ranked": (ranked.get("ranked") or [])[:record_limit]}
        if kind == "project" and ranked.get("recommendation"):
            # The footer must use the same capped selection as the project cards.
            visible = {item["name"] for item in ranked["ranked"]}
            recommendation = ranked["recommendation"]
            ranked["recommendation"] = {
                **recommendation,
                "alternatives": [item for item in recommendation.get("alternatives") or [] if item.get("name") in visible],
                "tied": [name for name in recommendation.get("tied") or [] if name in visible],
            }
    # Compare-style "which is best" with many options still gets a table when asked to compare.
    if _COMPARE_WORD.search(question or ""):
        from app.answers.recommend import format_compare_table
        answer = format_compare_table(selected, ranked)
    elif re.search(r"\b(?:why|explain|good for|suit|fit)\b", question or "", re.I):
        goal = requested_goal or state.get("goal")
        if not goal and re.search(r"\bfamil", question or "", re.I):
            goal = "family"
        answer = format_explain_on_screen(
            ranked,
            goal=goal,
            place=state.get("place"),
            beds=state.get("beds"),
        )
    else:
        answer = format_shortlist(ranked, question=question)
    summary = _empty_structured_summary()
    ordered = []
    for item in ranked.get("ranked") or []:
        row = item.get("row")
        if row is not None and row not in ordered:
            ordered.append(row)
    if kind == "listing":
        summary["listings"] = ordered
        summary["listing_total"] = len(ordered)
        data = {"community": [], "projects": [], "sub_communities": [], "listings": ordered}
    else:
        summary["projects"] = ordered
        summary["project_total"] = len(ordered)
        data = {"community": [], "projects": ordered, "sub_communities": []}
    summary["recommendation"] = ranked.get("recommendation")
    summary["comparison"] = True
    from app.answers.intent_turns import record_project_recommendation_evidence

    evidence = kind == "project" and record_project_recommendation_evidence(
        ordered, {"subject": state.get("place"), "bedrooms": state.get("beds"),
                  "property_type": state.get("search_property_type"), "budget_aed": state.get("budget_aed"),
                  "ready_only": state.get("ready_only")},
    )
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "comparison",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "comparison",
            "structured_data": data,
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": answer,
        "recommendation_evidence": evidence,
        "shown_comparison": {"compared_count": len(ordered)} if project_rows is not None else None,
        "context": None,
        "small_talk": None,
    }


def _listing_question(question, conversation_memory) -> bool:
    """Rental questions stay on the listing path. A place name must not turn them into projects."""
    if asks_for_listings(question):
        return True
    from app.answers.area_comparison import looks_like_comparison
    from app.listings.router import is_rent_question

    if is_rent_question(question) and looks_like_comparison(question):
        return True
    context = {}
    if conversation_memory is not None and hasattr(conversation_memory, "context"):
        try:
            context = conversation_memory.context() or {}
        except Exception:
            context = {}
    return bool(should_use_structured_listing_comparison(question, context))


def _shown_project_followup(question, conversation_memory):
    """Projects already on screen for "their starting prices" and the other chip follow-ups.

    Returns (projects, no_match) or None when this is not that kind of question.
    After a sales_list answer there are no project cards — use last_sale_projects.
    """
    try:
        from app.answers.turn_resolve import _is_shown_attribute_ask
    except Exception:
        _is_shown_attribute_ask = None
    if _is_shown_attribute_ask is not None:
        if not _is_shown_attribute_ask(question, conversation_memory):
            return None
    elif not is_group_attribute_question(question):
        return None
    items = getattr(conversation_memory, "active_candidates", None) or []
    projects = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("entity_type") or "project").lower() == "project"
        and item.get("name")
    ]
    from_sales = False
    if not projects:
        sale_stubs = getattr(conversation_memory, "last_sale_projects", None) or []
        projects = [
            item for item in sale_stubs
            if isinstance(item, dict) and item.get("name")
        ]
        from_sales = bool(projects)
    if not projects:
        return None
    # Named community that does not match the shortlist → leave to area browse.
    try:
        from app.answers.intent_route import extract_place

        named = extract_place(question)
    except Exception:
        named = None
    if named and str(named).strip().lower() not in {"", "dubai"}:
        needle = str(named).strip().lower()
        same_place = any(
            needle in " ".join(
                str(project.get(key) or "")
                for key in ("community", "sub_community", "area", "name")
            ).lower()
            for project in projects
        )
        if not same_place:
            return None
    # Sales stubs usually lack developer_name — hydrate from Prop-AI.
    if from_sales or any(
        not str(p.get("developer_name") or p.get("developer") or "").strip()
        for p in projects
    ):
        # Only hydrate when the ask needs developer (or stubs are name-only).
        if re.search(r"\bdevelopers?\b", question or "", re.I) or from_sales:
            projects = _hydrate_projects_with_developers(projects)
    bedrooms = re.search(r"\b(\d+)\s*[- ]?\s*bed", question or "", re.I)
    if not bedrooms:
        return projects, False
    wanted = int(bedrooms.group(1))
    narrowed = []
    for project in projects:
        low = project.get("bedroom_min")
        high = project.get("bedroom_max")
        if low is None:
            continue
        high = low if high is None else high
        if float(low) <= wanted <= float(high):
            narrowed.append(project)
    if narrowed:
        return narrowed, False
    return projects, True


def _shown_attribute_response(question, conversation_memory, timing_ms, ask_started, rag_chain, *, project_rows=None, attribute=None):
    """Fast structured answer for price/handover/bedroom asks about on-screen projects."""
    shown_followup = _shown_project_followup(question, conversation_memory) if project_rows is None else (project_rows, False)
    if shown_followup is None:
        return None
    projects, no_match = shown_followup
    summary = _empty_structured_summary()
    if no_match:
        summary["filter_no_match"] = True
        summary["filter_evidence_projects"] = projects
    else:
        summary["projects"] = projects
        summary["project_total"] = len(projects)
    return {
        "question": question,
        "standalone_question": question,
        "question_type": "search",
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": "search",
            "structured_data": {
                "community": [],
                "projects": [] if no_match else projects,
                "sub_communities": [],
            },
            "documents": [],
        },
        "rag_chain": rag_chain,
        "conversation_memory": conversation_memory,
        "use_fast": True,
        "fast_answer": _build_fast_structured_answer(f"What are their {attribute}?" if attribute else question, summary),
        "context": None,
        "timing_ms": timing_ms,
        "ask_started": ask_started,
        "small_talk": None,
    }


def _classify_small_talk(question):
    """Return a small-talk kind when the whole message is a greeting or identity question."""

    text = _normalize_chat_text(question)
    kind = _SMALL_TALK_KINDS.get(text)
    if kind:
        return kind

    words = re.findall(r"[a-z']+", text)
    if not words or len(words) > 8:
        # Still allow longer polite thanks via casual gate.
        try:
            from app.answers.turn_act import casual_kind, is_casual_speech

            if is_casual_speech(question):
                return casual_kind(question)
        except Exception:
            pass
        return None
    joined = " ".join(words)
    # Greetings / thanks leads first (preserve "Hello. So, uh," → greeting).
    for pattern, lead_kind in _SMALL_TALK_LEADS:
        if pattern.match(words[0]):
            rest = words[1:]
            if all(word in _SMALL_TALK_FILLER for word in rest):
                return lead_kind
            # "Hello. So, uh," / "hi there please" with no real ask → greeting.
            if len(words) <= 8 and not _SMALL_TALK_REAL_ASK.search(joined):
                return lead_kind
            return None
    # Casual speech gate (ack / cool / got it) — before any follow-up or data path.
    try:
        from app.answers.turn_act import casual_kind, is_casual_speech

        if is_casual_speech(question):
            return casual_kind(question)
    except Exception:
        pass
    # Casual thanks / soft acknowledgements that should not hit retrieval.
    if re.fullmatch(
        r"(?:ok(?:ay)?|alright|sure|yes|yep|yeah)?\s*"
        r"(?:thanks?|thx|ty|thank you)(?:\s+\w+){0,3}",
        joined,
    ):
        return "thanks"
    ack_words = {
        "ok", "okay", "alright", "sure", "yes", "yep", "yeah", "no", "nope",
        "nah", "hmm", "hmmm", "interesting", "really", "got", "it", "cool",
        "nice", "maybe", "later", "not", "now",
        "great", "perfect", "awesome", "amazing", "fine", "good",
    }
    if words and len(words) <= 3 and all(word in ack_words for word in words):
        return "ack"
    return None


def _small_talk_answer(kind, name=None, audience="buyer"):
    """name: the signed-in user's first name, when the app sent it.
    audience: buyer (default) or broker — Nest sends broker for agent Ask ACOT."""
    who = f" {name}" if name else ""
    broker = (audience or "buyer") == "broker"

    if kind == "identity":
        if broker:
            return (
                "I'm ACOT, your CRM companion. I can read your leads and pipeline, "
                "help you decide what to claim, and answer Dubai market questions — "
                "I never message a buyer without you."
            )
        return (
            "I'm ACOT, an AI assistant for Dubai real estate. I answer from "
            "project records and documents, including prices, developers, "
            "bedroom ranges, handover dates, and amenities."
        )

    if kind == "capabilities":
        if broker:
            return (
                "Ask me about follow-ups and your pipeline, draft a message to a lead, "
                "which projects to claim, or Dubai areas, prices and projects. "
                "Nothing is sent to a buyer unless you press Send."
            )
        return (
            "I can help you with Dubai project data:\n\n"
            "- Find projects in a community\n"
            "- List starting prices, bedroom ranges, and handover dates\n"
            "- Compare projects already on screen\n"
            "- Pull amenities from their documents"
        )

    if kind in ("GoodMorning", "Good Morning", "Morning"):
        if broker:
            return f"Good morning{who}. Ask about follow-ups, your pipeline, or the Dubai market."
        return (
            f"Good morning{who}, How can I help you with Dubai real estate today?"
        )

    if kind in ("GoodAfternoon", "Good Afternoon", "Afternoon"):
        if broker:
            return f"Good afternoon{who}. Ask about follow-ups, your pipeline, or the Dubai market."
        return (
            f"Good afternoon{who}, How can I help you with Dubai real estate today?"
        )

    if kind in ("GoodEvening", "Good Evening", "Evening"):
        if broker:
            return f"Good evening{who}. Ask about follow-ups, your pipeline, or the Dubai market."
        return (
            f"Good evening{who}, How can I help you with Dubai real estate today?"
        )

    if kind == "thanks":
        if broker:
            return (
                f"You're welcome{who}. Ask about a lead, your pipeline, or the market "
                "whenever you're ready."
            )
        return (
            f"You're welcome{who}. Ask me about a Dubai community or project "
            "whenever you're ready."
        )

    if kind == "ack":
        return (
            f"Glad that helped{who}. "
            "Ask anytime if you want another area, agents, recent sales, or a tighter shortlist."
        )

    if kind == "bye":
        if broker:
            return f"Goodbye{who}. I'll be here when you want to check leads or the market again."
        return (
            f"Goodbye{who}. Have a great day! I'll be here when you want to look at Dubai projects again."
        )

    if broker:
        return (
            f"Hello{who}, I'm ACOT — ask about follow-ups, your pipeline, what to claim, "
            "or the Dubai market."
        )
    return f"Hello{who}, I'm ACOT, a Dubai real estate assistant. How can I help you?"


def _empty_structured_summary():
    return {
        "community": [],
        "projects": [],
        "sub_communities": [],
        "listings": [],
        "brokers": [],
        "filter_no_match": False,
        "filter_evidence_projects": [],
    }


# =========================================================
# PROCESS QUESTION
# =========================================================

# =========================================================
# TOOL-CALLING AGENT TURN
# =========================================================
# The model chooses read-only tools (projects, brochures, rentals) and explains
# the result. It is switched on with ACOT_USE_AGENT=1. If it is off, or it
# fails for any reason, the standard pipeline below answers as before.

def _agent_enabled(components):
    on = os.getenv("ACOT_USE_AGENT", "0").strip().lower() in ("1", "true", "yes", "on")
    return on and components.get("listing_agent") is not None


# Dubai buying/renting process terms the agent may answer from general knowledge.
# Hybrid RAG refuses these ("only ACOT evidence"), so they must not skip the agent.
_GUIDANCE_TOPIC = re.compile(
    r"\b(?:"
    r"rera|ejari|oqood|escrow|freehold|leasehold|"
    r"dld(?:\s+fees?)?|dubai\s+land\s+department|"
    r"title\s+deeds?|sale\s+(?:and\s+|\&\s+)?purchase\s+agreement|"
    r"payment\s+plans?|mortgages?|off[\s-]?plan|"
    r"service\s+charges?|transfer\s+fees?|"
    r"how\s+(?:do\s+i|to|does\s+one)\s+(?:buy|purchase|rent)|"
    r"buying\s+process|purchase\s+process|steps?\s+to\s+buy"
    r")\b",
    re.I,
)
_GUIDANCE_DATA_ASK = re.compile(
    r"\b(?:show\s+me|find|list|projects?|listings?|apartments?|villas?|"
    r"townhouses?|price|prices|handover|bedrooms?|agents?|brokers?)\b",
    re.I,
)


def _agent_owns_turn(components) -> bool:
    """The understanding step called this a guidance or off-topic question: the agent answers it,
    never the default project-list browse."""
    return isinstance(components, dict) and components.get("_resolved_action") in {"guidance", "general"}


def _writer_owns_explanation(components, decision):
    """A topic label on a general explanation is not an instruction to retrieve a sale."""
    if not _agent_owns_turn(components) or decision.get("requested_action") != "general":
        return False
    sources = set(decision.get("evidence_sources") or ())
    if sources - {"guidance"} or any(decision.get(key) for key in (
            "stat", "sale_order", "secondary_actions", "entities", "constraints", "project", "developer")):
        return False
    return (bool(sources) or decision.get("information_source") == "none"
            or not (decision.get("requested_metric") or decision.get("requested_metrics")))


def _is_dubai_guidance_question(question: str) -> bool:
    """True for process/knowledge asks (RERA, escrow, how to buy) — not data browse."""
    text = question or ""
    if not _GUIDANCE_TOPIC.search(text):
        return False
    # "off-plan projects in Marina" / "RERA agents" stay on their data paths.
    if _GUIDANCE_DATA_ASK.search(text):
        return False
    return True


def _propai_sql_browse(question, conversation_memory=None) -> bool:
    """True when Prop-AI SQL / hybrid should answer, not the listings LLM.

    Clear project browses (show me 2 beds in Marina) stay on SQL — cheaper and
    accurate. Agent keeps messy / guidance / incomplete-clarify turns.
    """
    if asks_for_listings(question):
        return False
    text = question or ""
    if re.search(r"\b(?:agents?|brokers?)\b", text, re.I):
        return False
    # Sales / sold / transactions are handled by _transaction_turn, not the agent.
    if _TRANSACTION.search(text):
        return False
    if _is_dubai_guidance_question(text):
        return False
    if _is_definitional_question(text):
        return False
    if is_incomplete_home_browse(text):
        return False
    if is_no_preference_reply(text):
        return False
    items = []
    if conversation_memory is not None:
        items = getattr(conversation_memory, "active_candidates", None) or []
    if items and is_group_attribute_question(question):
        return False
    return True


def _seed_agent_history_from_memory(history, conversation_memory):
    """Copy on-screen cards into agent history after a structured browse.

    The listings agent only knows items from its own '[internal note]'. A
    Prop-AI SQL list never writes that note, so 'show me more' had nothing
    to exclude.
    """
    if history:
        return
    items = getattr(conversation_memory, "active_candidates", None) or []
    shown = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        key = item.get("id") or item.get("listing_id") or item.get("project_id")
        shown.append(f"{name} (id {key})" if key else name)
    if not shown:
        return
    prior = (
        getattr(conversation_memory, "last_user_question", None)
        or getattr(conversation_memory, "last_standalone_question", None)
        or "previous search"
    )
    history.append({"role": "user", "content": str(prior)})
    history.append({
        "role": "assistant",
        "content": (
            "Here are the options on screen.\n"
            "[internal note, not part of the reply. Shown: "
            + "; ".join(shown)
            + "]"
        ),
    })


def _agent_listing_record(card):
    """Rental card from the agent, in the row shape the frontend card builder reads."""
    return {
        "listing_id": card["listing_id"],
        "title": card.get("title"),
        "property_type": card.get("property_type"),
        "price_aed": card.get("annual_rent_aed"),
        "rent_frequency": "yearly",
        "beds": card.get("beds"),
        "baths": card.get("baths"),
        "size_sqft": card.get("size_sqft"),
        "furnishing": card.get("furnishing"),
        "community": card.get("community"),
        "sub_community": card.get("sub_community"),
        "cover_photo": card.get("cover_photo"),
        "url": card.get("path"),
    }


def _collapse_doubled_names(text, names):
    """'Samana Waves "Samana Waves" from AED...' -> 'Samana Waves from AED...' (the model wrote the name after its tag)."""
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        text = re.sub(
            rf'({re.escape(name)})[\s"“”\'*_]+{re.escape(name)}["“”\']?',
            r"\1",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _drop_repeated_name_lines(text, names):
    """Remove lines that only repeat a project name (for example "- **ID:** Samana Waves") after it was already shown."""
    wanted = {name.lower() for name in names if name}
    kept, seen_names = [], set()
    for line in text.split("\n"):
        bare = re.sub(r"^[\s>*\-•\d.)]*(?:\*{0,2}id\*{0,2}\s*:?\s*\*{0,2})?", "", line, flags=re.I).strip(" *_:")
        if bare.lower() in wanted:
            if bare.lower() in seen_names:
                continue  # a stray line that only repeats a name already written
            seen_names.add(bare.lower())
        else:
            seen_names.update(name for name in wanted if name in line.lower())
        kept.append(line)
    return "\n".join(kept)


# Everything in a document request except the project name.
_DOC_WORDS = re.compile(
    r"\b(?:uh+|um+|okay|ok|please|can|could|would|you|i|we|get|send|share|give|show|open|me|us|the|a|an|of|for|"
    r"to|about|its|it|project|brochures?|floor ?plans?|pdfs?|documents?|catalog(?:ue)?s?)\b|['’]s\b|[?.!,]",
    re.I,
)
_INVEST_ASK = re.compile(
    r"\b(?:invest\w*|should i (?:buy|get)|worth (?:it|buying|investing)|good (?:buy|deal)|roi|yields?|returns?|"
    r"appreciat\w*|capital growth|price growth)\b",
    re.I,
)
_DOC_ASK = re.compile(r"\b(?:brochures?|floor ?plans?|pdfs?|documents?|catalog(?:ue)?s?)\b", re.I)


async def _try_agent_turn(question, components, timing_ms, ask_started):
    """Answer with the agent, or return None so the standard pipeline answers."""

    if not _agent_enabled(components):
        return None

    conversation_memory = components.get("conversation_memory")
    # Simple Prop-AI browse is SQL, not the listings agent. The agent was
    # retrying search_projects until the round limit and burning tokens.
    if not _agent_owns_turn(components) and _propai_sql_browse(question, conversation_memory):
        return None
    agent = components["listing_agent"]
    history = components.setdefault("agent_history", [])
    profile = components.setdefault("profile", {})
    session_id = components.get("session_id")
    if session_id and session_id.startswith("guest:"):
        session_id = None
    if session_id and not components.get("memory_loaded"):
        # first turn of this session in this process: pick up what was saved before a restart or idle cleanup
        components["memory_loaded"] = True
        saved_history, saved_profile = await asyncio.to_thread(session_store.load, session_id)
        history[:0] = saved_history
        for key, value in saved_profile.items():
            profile.setdefault(key, value)
    _seed_agent_history_from_memory(history, conversation_memory)
    llm = components["rag_chain"].llm

    if _is_broker_question(question, conversation_memory):
        blocked = _outside_coverage_reply(question)
        if blocked:
            blocked["timing_ms"] = timing_ms
            blocked["ask_started"] = ask_started
            blocked["rag_chain"] = components.get("rag_chain")
            blocked["conversation_memory"] = conversation_memory
            return blocked

    started = time.perf_counter()
    # Same concurrency cap as every other model call, so the provider is not flooded.
    await llm._acquire_slot()
    try:
        result = await asyncio.to_thread(
            agent.answer, question, list(history), None, profile, None,
            components.get("page"), components.get("audience"),
        )
    except LLMQueueTimeoutError:
        raise
    except Exception as exc:
        # Model unreachable, out of credit, or anything unexpected.
        print(f"ACOT agent unavailable, using the standard pipeline: {exc}")
        return None
    finally:
        llm._release_slot()

    add_tokens(result.tokens)
    if not (result.answer or "").strip():
        return None
    if "couldn't pin that down" in (result.answer or "").lower() and not result.cards:
        return None

    projects, listings, brokers, labels = [], [], [], {}
    for card in result.cards:
        if card.get("kind") == "broker":
            row = card.get("row") or {}
            brokers.append(row)
            labels[card["listing_id"]] = row.get("name") or row.get("name_en") or "this agent"
        elif card.get("kind") == "project":
            row = card["row"]
            projects.append(row)
            labels[card["listing_id"]] = row.get("name") or "this project"
        else:
            listings.append(_agent_listing_record(card))
            labels[card["listing_id"]] = card.get("title") or "this rental"

    # [[id]] tags become the project or rental name; the card is in the response data.
    # Follow-ups ("which one is cheapest") tag items from earlier answers; their names are in those notes.
    known = {key: name for turn in history for name, key in EARLIER_NAME.findall(str(turn.get("content") or ""))}
    known.update(labels)
    answer = _AGENT_TAG.sub(lambda m: known.get(m.group(1), ""), result.answer)
    answer = _collapse_doubled_names(answer, set(labels.values()))
    answer = _drop_repeated_name_lines(answer, set(labels.values()))
    answer = re.sub(r"[ \t]{2,}", " ", answer).strip()

    used = {tool["name"] for tool in result.tools if tool.get("ok")}
    # Phase 3: plain browse/search must not invent an Acot Recommend section.
    from app.answers.intent_route import is_recommend_intent

    wants_recommend = is_recommend_intent(question, conversation_memory) or bool(
        re.search(
            r"\b(?:invest|buy|recommend|best|compar(?:e|ison)|which should|suggest)\b",
            question or "",
            re.I,
        )
    )
    if (
        not wants_recommend
        and "compare_projects" not in used
        and re.search(r"(?i)\b(?:acot recommend|recommendation)\b", answer)
    ):
        answer = re.split(
            r"(?im)^\s*(?:\*\*)?(?:acot recommend|recommendation)\b.*",
            answer,
            maxsplit=1,
        )[0].rstrip()
        answer = re.sub(
            r"(?is)\n+\s*(?:i suggest|i recommend|other strong options include).*$",
            "",
            answer,
        ).rstrip()

    if "compare_projects" in used and len(projects) >= 2:
        question_type = "comparison"
    elif len(projects) + len(listings) > 1:
        question_type = "search"
    elif len(projects) + len(listings) == 1:
        question_type = "information"
    else:
        question_type = "general"

    shown = "; ".join(f"{name} (id {key})" for key, name in labels.items())
    history.append({"role": "user", "content": question})
    history.append({
        "role": "assistant",
        "content": answer + (f"\n[internal note, not part of the reply. Shown: {shown}]" if shown else ""),
    })
    del history[:-12]
    if session_id and session_store.enabled() and not components.get("_judge_staged"):
        await asyncio.to_thread(session_store.save, session_id, list(history), dict(profile))

    structured_summary = _empty_structured_summary()
    structured_summary["projects"] = projects
    structured_summary["listings"] = listings
    structured_summary["brokers"] = brokers
    timing_ms["agent"] = _elapsed_ms(started)
    # "Tell me about JVC": no cards, so show the community the answer is about.
    # "Should I buy in JVC?": the same community, with its market signals from sales and rent records.
    investing = bool(_INVEST_ASK.search(question or ""))
    # A question weighing places ("JVC or Downtown?") never gets a single community card.
    if (investing or (not projects and not listings)) and not looks_like_comparison(question):
        area = mentioned_area(question)
        if not area and investing and projects:
            area = Counter(str(row.get("community") or "") for row in projects).most_common(1)[0][0] or None
        official = await asyncio.to_thread(official_area, area) if area else None
        if official:
            community = {"name": area, "official_area": official}
            if investing:
                community["focus"] = "investment"
                from app.answers.area_comparison import community_market_signals
                community["signals"] = await asyncio.to_thread(community_market_signals, area)
            structured_summary["community"] = [community]
    # "Which area has the most sales?": the ranked areas go to the screen as a list.
    if "area_sales" in used:
        ranked = await asyncio.to_thread(top_areas_by_sales, 8)
        structured_summary["community"] = [
            {"name": row["area"], "official_area": row["official_area"], "focus": "ranking", "ranking": row}
            for row in ranked
        ]
    # The agent sometimes only searches brochure text and returns no project: look the project up by name.
    if _DOC_ASK.search(question or "") and not any(row.get("brochure_url") for row in projects):
        name = re.sub(r"\s+", " ", _DOC_WORDS.sub(" ", question or "")).strip(" ?.!,")
        rows = await asyncio.to_thread(_find_projects, name) if name else []
        if len(rows) == 1:
            projects.append(rows[0])
    # "Send me the brochure": the projects' brochure links go to the screen as documents.
    documents = [
        {"id": row.get("id"), "document_title": f"{row.get('name') or 'Project'} brochure",
         "document_type": "Brochure", "document_url": row["brochure_url"]}
        for row in projects
        if row.get("brochure_url")
    ] if _DOC_ASK.search(question or "") else []

    return {
        "question": question,
        "standalone_question": question,
        "question_type": question_type,
        "structured_summary": structured_summary,
        "documents": documents,
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": question_type,
            "structured_data": {
                "community": [],
                "projects": projects,
                "sub_communities": [],
                "listings": listings,
            },
            "documents": documents,
        },
        "rag_chain": components["rag_chain"],
        "conversation_memory": components["conversation_memory"],
        "use_fast": True,
        "fast_answer": answer,
        "context": None,
        "timing_ms": timing_ms,
        "ask_started": ask_started,
        "small_talk": None,
        "agent": {
            "model": result.model,
            "tools": [tool["name"] for tool in result.tools],
            "tokens": result.tokens,
        },
    }


_LATEST_SALE_ASK = re.compile(r"\b(?:latest|most recent|last)\b[\s\S]{0,40}\b(?:sale|transaction)\b", re.I)
_COVERAGE_ASK = re.compile(r"\b(?:substantiat\w*|coverage|behind|lag|source|how far|up to date)\b", re.I)
# "Show me the latest transaction" asks for the record itself; "when was the latest sale" asks for a date.
_SHOW_SALE_RECORD_ASK = re.compile(r"^(?!.*\b(?:when|dates?|how recent|up to date|freshness)\b).*\b(?:show|give|tell|share|display|see|what (?:was|is))\b", re.I)
_SALE_RECORD_EVIDENCE_ASK = re.compile(r"\b(?:substantiat\w*|transaction (?:id|number)|(?:with|cite|include) (?:the |its )?(?:date and )?(?:record|source))\b", re.I)


def _area_clause(label):
    from app.retrieval.propai_catalog import master_siblings

    return ("(upper(area_name_prop_ai) = upper(%s) or upper(master_project_prop_ai) = any(%s::text[]))",
            [label, [str(label).upper(), *master_siblings(label)]])


def _latest_sale_turn(question):
    """One dated recorded sale with its details, and how far the feed is behind today (ACOT QA AI-025 got a median)."""
    from datetime import date

    from app.answers.area_comparison import areas_in
    from app.database.postgres import CLEAN_SALE, fetch

    if not (_LATEST_SALE_ASK.search(question or "") and _COVERAGE_ASK.search(question or "")):
        return None
    named = areas_in(question)
    if not named:
        return None
    clause, params = _area_clause(named[0])
    rows = fetch(
        f"select instance_date, sale_price, bedrooms, procedure_area_sqft, project_name_prop_ai, property_type_en "
        f"from propai_sales where {CLEAN_SALE} and {clause} order by instance_date desc, sale_price desc limit 1",
        tuple(params),
    )
    feed = fetch(f"select max(instance_date) as d from propai_sales where {CLEAN_SALE}")
    if not rows:
        return None
    r, latest_any = rows[0], (feed[0]["d"] if feed else None)
    when = r["instance_date"]
    beds = r.get("bedrooms")
    beds_text = "studio" if beds == 0 else "penthouse" if beds == 99 else (f"{int(beds)}-bed" if beds is not None else "bedrooms not recorded")
    size = f", {int(r['procedure_area_sqft']):,} sq ft" if r.get("procedure_area_sqft") else ""
    today = date.today()
    lag = (today - date.fromisoformat(str(latest_any)[:10])).days if latest_any else None
    area_lag = (today - date.fromisoformat(str(when)[:10])).days
    lines = [
        f"The latest recorded sale ACOT holds for **{named[0].title()}** is dated **{when}**: "
        f"**AED {int(r['sale_price']):,}**, {r.get('property_type_en') or 'property'}, {beds_text}{size}"
        + (f", in {r['project_name_prop_ai']}" if r.get("project_name_prop_ai") else "") + ".",
        "",
        "- **Source:** Dubai Land Department sale registrations.",
        f"- **Area coverage:** that is {area_lag} day{'s' if area_lag != 1 else ''} before {today}.",
        f"- **Dubai-wide coverage:** the newest recorded sale is dated {latest_any}"
        + (f", {lag} day{'s' if lag != 1 else ''} behind today ({today})." if lag is not None else "."),
        "- A registration date can trail the deal date; check the record on the DLD / Dubai REST transaction search before relying on it.",
    ]
    return _fast_answer(question, "\n".join(lines))


_SUPPLY_ASK = re.compile(r"\b(?:delivered|completed|completions?|handed over|handover)\b", re.I)
_PLANNED_ASK = re.compile(r"\b(?:announced|planned|upcoming|pipeline|expected|scheduled|forecast)\b", re.I)


def _supply_turn(question):
    """Projects completed in one year versus planned for another, from DLD project records (ACOT QA AI-023)."""
    from app.answers.area_comparison import areas_in
    from app.database.postgres import fetch

    text = question or ""
    years = [int(y) for y in re.findall(r"\b(20[1-4]\d)\b", text)]
    if not (_SUPPLY_ASK.search(text) and _PLANNED_ASK.search(text) and len(years) >= 2):
        return None
    named = areas_in(text)
    if not named:
        return None
    from app.answers.area_comparison import _PLAIN_NAMES

    place = named[0]
    # Project rows say "Dubai South" where sales say "Dubai South Residential District": match the buyer's words too.
    likes = [f"%{place}%"] + [f"%{k}%" for k in _PLAIN_NAMES if k in text.lower()]
    where = "(area ilike any(%s) or master_project ilike any(%s)) and not is_plot"
    rows = fetch(
        f"select extract(year from end_date)::int as y, "
        f"count(distinct upper(name)) filter (where development_status = 'FINISHED')::int as done, "
        f"count(distinct upper(name)) filter (where coalesce(development_status, '') not in ('FINISHED', 'CANCELLED'))::int as planned "
        f"from propai_projects where {where} and extract(year from end_date) = any(%s) group by 1",
        (likes, likes, years),
    )
    place = next((k.title() for k in _PLAIN_NAMES if k in text.lower()), place.title())
    by_year = {r["y"]: r for r in rows}
    lines = [
        f"I can’t verify the number of homes delivered or announced in **{place}** from these records.",
        "",
        "The Dubai Land Department project records show the following project counts by listed end year:",
        "",
    ]
    for y in sorted(set(years)):
        r = by_year.get(y) or {"done": 0, "planned": 0}
        lines.append(f"- **{y}:** {r['done']} marked completed and {r['planned']} still planned or in progress.")
    lines += ["", "The listed end year does not establish the actual handover date. A verified homes count needs "
              "dated handover records with the number of units delivered and dated announcements with the number planned."]
    return _fast_answer(question, "\n".join(lines))


_MONTH_NUM = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_PERIOD_RE = re.compile(
    r"\b(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(20\d\d)|q([1-4])\s*(20\d\d)|(?:in|during|for|of)\s+(20\d\d))\b",
    re.I)
_COHORT_METRIC = re.compile(r"\b(?:sales?|sold|median|price|count|rents?|lease|renewals?|new[\s-]contract|sq\.?\s*ft|psf|yield)\b", re.I)
_SPELLED_QUARTER = re.compile(r"\b(first|second|third|fourth) quarter (?:of|from|in)\s+(20\d\d)\b", re.I)
_MONTH_EDIT = re.compile(r"\b(" + "|".join(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
) + r")\s+(?:instead|only)\b", re.I)
_COHORT_EDIT = re.compile(
    r"\b(?:same (?:transaction cohort|cohort|period|place|property|month|size)|keep(?:ing)? the same|"
    r"renewals? only|only renewals?)\b", re.I,
)


def _periods(text):
    """Every month, quarter or year named in the question, as (label, start, end) with end exclusive."""
    from datetime import date
    text = _SPELLED_QUARTER.sub(
        lambda match: f"Q{['first', 'second', 'third', 'fourth'].index(match[1].casefold()) + 1} {match[2]}", text or "",
    )

    out = []
    for m in _PERIOD_RE.finditer(text):
        if m.group(1):
            mon, yr = _MONTH_NUM[m.group(1).lower()[:3]], int(m.group(2))
            start = date(yr, mon, 1)
            end = date(yr + (mon == 12), mon % 12 + 1, 1)
            label = start.strftime("%B %Y")
        elif m.group(3):
            q, yr = int(m.group(3)), int(m.group(4))
            start, end = date(yr, 3 * q - 2, 1), date(yr + (q == 4), (3 * q) % 12 + 1, 1)
            label = f"Q{q} {yr}"
        else:
            yr = int(m.group(5))
            start, end, label = date(yr, 1, 1), date(yr + 1, 1, 1), str(yr)
        if all(label != o[0] for o in out):
            out.append((label, start, end))
    return out


def _matched_yield_evidence(clause, params, start, end, bed, *, property_type="apartment", building_name=None):
    """Match one property type by exact project and bedroom count in a shared period."""
    from app.database.postgres import CLEAN_SALE, fetch
    from app.retrieval.propai_catalog import _browse_sale_filters

    bedroom_clause = " and bedrooms = %s" if bed is not None else ""
    building_clause = " and upper(btrim(building_name_prop_ai)) = %s" if building_name else ""
    building_values = (building_name,) if building_name else ()
    type_clause = _browse_sale_filters({"verify_apartment_type": True, "property_types": [property_type]})[0]
    values = (*params, start, end, *((bed,) if bed is not None else ()), *building_values,
              property_type, start, end, *building_values)
    rows = fetch(
        f"""
        with sale_rows as (
            select location_key_project, bedrooms, sale_price, procedure_area_sqft,
                   coalesce(price_per_sqft, sale_price / nullif(procedure_area_sqft, 0)) as price_psf
            from propai_sales
            where {CLEAN_SALE} and {clause}
              and instance_date >= %s and instance_date < %s
              and development_status = 'Existing' and {type_clause}
              and procedure_area_sqft > 0
              and coalesce(price_per_sqft, sale_price / nullif(procedure_area_sqft, 0)) > 0
              and bedrooms is not null and nullif(location_key_project, '') is not null{bedroom_clause}{building_clause}
        ), sized as (
            select location_key_project, bedrooms, count(*) as n,
                   percentile_cont(0.5) within group (order by procedure_area_sqft) as typical_size
            from sale_rows group by 1, 2
        ), sales as (
            select s.location_key_project, s.bedrooms, count(*) as n,
                   percentile_cont(0.5) within group (order by s.price_psf) as median_price_psf
            from sale_rows s join sized z using (location_key_project, bedrooms)
            where z.n < 5 or s.procedure_area_sqft >= 0.75 * z.typical_size
            group by 1, 2
            having count(*) >= 3
        ), rents as (
            select r.location_key_project, r.bedrooms, count(*) as n,
                   percentile_cont(0.5) within group (order by coalesce(nullif(r.rent_per_sqft, 0), r.annual_amount / nullif(r.actual_area_sqft, 0))) as median_rent_psf
            from propai_rents r join sales s using (location_key_project, bedrooms)
            where r.deleted_at is null and coalesce(r.outlier_flag, '') <> '1'
              and lower(btrim(r.property_type)) = %s and r.annual_amount > 0
              and coalesce(nullif(r.rent_per_sqft, 0), r.annual_amount / nullif(r.actual_area_sqft, 0)) > 0
              and r.contract_months between 11 and 13 and r.units_in_contract = 1
              and r.contract_start_date >= %s and r.contract_start_date < %s{building_clause}
            group by 1, 2
            having count(*) >= 3
        )
        select count(distinct s.location_key_project)::int as projects,
               coalesce(sum(s.n), 0)::int as sales, coalesce(sum(r.n), 0)::int as rents,
               percentile_cont(0.5) within group (order by 100.0 * r.median_rent_psf / s.median_price_psf) as yield
        from sales s join rents r using (location_key_project, bedrooms)
        """,
        values,
    )
    return rows[0]


def _cohort_turn(question, conversation_memory=None):
    """Dated cohorts from DLD records: the exact month / quarter / year, bedrooms, ready or off-plan, and the measure
    asked for (sale price, AED per sq ft, new vs renewal rents, matched gross yield). ACOT QA R05 / AI-016–AI-022
    got a trailing 12-month sale median whatever was asked."""
    from datetime import date, timedelta

    from app.answers.area_comparison import areas_in
    from app.answers.intent_route import parse_bedrooms
    from app.database.postgres import CLEAN_SALE, fetch

    text = question or ""
    periods = _periods(text)
    named = areas_in(text)
    current = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
    prior = (current.get("cohort") or {}) if _COHORT_EDIT.search(text) else {}
    if re.search(r"\b(?:hypothetical|in a sample of|made[- ]up)\b", text, re.I):
        return None
    if not (periods or prior) or not (named or prior) or not (_COHORT_METRIC.search(text) or prior):
        return None
    if not periods and prior:
        saved_periods = prior["periods"]
        if month_edit := _MONTH_EDIT.search(text):
            years = {start[:4] for _, start, _ in saved_periods}
            if len(years) != 1:
                return _fast_answer(question, f"Which year should I use for {month_edit[1].title()}?")
            periods = _periods(f"{month_edit[1]} {next(iter(years))}")
        else:
            periods = [(label, date.fromisoformat(start), date.fromisoformat(end))
                       for label, start, end in saved_periods]
    place = named[0] if named else prior["place"]
    beds = parse_bedrooms(text)
    bed = beds[0] if beds else prior.get("bed")
    clause, cparams = _area_clause(place)
    status = prior.get("status")
    if re.search(r"\b(?:ready|existing|completed\s+(?:one|two|three|four|\d+)[ -]bedroom)\b", text, re.I):
        status = "Existing"
    elif re.search(r"\boff[\s-]?plan\b", text, re.I):
        status = "Off-Plan"
    wants_rent = bool(prior.get("wants_rent") or re.search(r"\b(?:rents?|leases?|renewals?|new[\s-]contracts?|ejari)\b", text, re.I))
    wants_psf = bool(prior.get("wants_psf") or re.search(r"\b(?:sq\.?\s*ft|psf|per square foot)\b", text, re.I))
    wants_yield = bool(prior.get("wants_yield") or re.search(r"\byield\b", text, re.I))
    apartments = bool(prior.get("apartments") or re.search(r"\b(?:apartments?|flats?)\b", text, re.I))
    renewal_only = bool(prior.get("renewal_only") or re.search(r"\b(?:renewals? only|only renewals?)\b", text, re.I))
    cohort = {
        "periods": [(label, start.isoformat(), end.isoformat()) for label, start, end in periods],
        "place": place, "bed": bed, "status": status, "wants_rent": wants_rent,
        "wants_psf": wants_psf, "wants_yield": wants_yield, "apartments": apartments,
        "renewal_only": renewal_only,
    }
    today = date.today()
    rent_coverage_start = date(2025, 9, 1)
    if wants_yield:
        if status == "Off-Plan" or _browse_home_types(text):
            return _fast_answer(question, f"I can't substantiate a matched historical rental yield for **{place.title()}** "
                                          "with that property type or completion status.")
        unit = f"{_bed_label(bed)} apartments" if bed is not None else "apartments"
        lines = [f"**Matched gross rental yield for ready {unit} in {place.title()}**", ""]
        for label, start, end in periods:
            shared_start, shared_end = max(start, rent_coverage_start), min(end, today + timedelta(days=1))
            if shared_start >= shared_end:
                lines.append(f"- **{label}:** No shared period with completed sales and recorded leases. "
                             f"Rental coverage starts {rent_coverage_start:%d %b %Y}.")
                continue
            row = _matched_yield_evidence(clause, cparams, shared_start, shared_end, bed)
            dates = f"{shared_start:%d %b %Y} to {shared_end - timedelta(days=1):%d %b %Y}"
            lead = f"- **{label}** ({dates} for both sales and leases):"
            if row["projects"] < 3 or row["yield"] is None:
                lines.append(f"{lead} Insufficient matching evidence. {row['projects']} projects meet the sample requirements.")
            else:
                lines.append(f"{lead} **{row['yield']:.2f}%**, based on {row['sales']:,} sales and "
                             f"{row['rents']:,} leases across {row['projects']} projects.")
        lines += ["", "Sales and leases are matched by project and bedroom count. Each group needs at least three "
                  "sales and three leases. The estimate is the median of the groups’ median rent per sq ft divided by "
                  "median price per sq ft, ready homes only, part-share sales left out, before vacancy and ownership costs. "
                  "It is a comparable estimate for the covered dates."]
        _set_dialogue_state(conversation_memory, {"action": "market_cohort", "place": place, "beds": bed, "cohort": cohort}, replace=True)
        return _fast_answer(question, "\n".join(lines))
    head = ["Period", "Records", "Median", "Latest record"]
    rows, notes = [], []
    asking_vs_achieved = bool(wants_rent and re.search(r"\b(?:advertised|asking)\s+rents?\b", text, re.I))
    if asking_vs_achieved:
        notes.append("Use registered contracts for achieved rent. New leases and renewals are shown separately. "
                     "Advertised rents are asking prices and are excluded from both medians.")

    def sale_stats(start, end):
        where = [CLEAN_SALE, clause, "instance_date >= %s", "instance_date < %s"]
        params = [*cparams, start, end]
        if bed is not None:
            where.append("bedrooms = %s"); params.append(bed)
        if status:
            where.append("development_status = %s"); params.append(status)
        if apartments:
            where.append("property_sub_type_en = 'Flat'")
        col = "price_per_sqft" if wants_psf else "sale_price"
        r = fetch(f"select count(*)::int n, percentile_cont(0.5) within group (order by {col}) m, max(instance_date) last "
                  f"from propai_sales where {' and '.join(where)} and {col} > 0", tuple(params))
        return r[0] if r else {"n": 0}

    def rent_stats(start, end, kind=None):
        where = ["deleted_at is null", "coalesce(outlier_flag, '') <> '1'", clause.replace("area_name_prop_ai", "area_name_prop_ai"),
                 "contract_start_date >= %s", "contract_start_date < %s", "contract_start_date <= current_date",
                 "contract_months = 12", "annual_amount > 0"]
        params = [*cparams, start, end]
        if bed is not None:
            where.append("bedrooms = %s"); params.append(bed)
        if kind:
            where.append("contract_type = %s"); params.append(kind)
        r = fetch(f"select count(*)::int n, percentile_cont(0.5) within group (order by annual_amount) m, max(contract_start_date) last "
                  f"from propai_rents where {' and '.join(where)}", tuple(params))
        return r[0] if r else {"n": 0}

    aed = lambda v: f"AED {int(round(v)):,}" if v else "–"
    for label, start, end in periods:
        future = start > today
        partial = end > today
        if wants_rent:
            kinds = (("Renew", "renewals"),) if renewal_only else (("New", "new contracts"), ("Renew", "renewals"))
            for kind, name in kinds:
                r = rent_stats(start, end, kind)
                rows.append([f"{label} · {name}", f"{r['n']:,}", aed(r.get("m")), str(r.get("last") or "–")])
            if start < rent_coverage_start:
                notes.append("Registered rent coverage starts on 1 Sep 2025.")
        else:
            r = sale_stats(start, end)
            median = (f"AED {int(round(r['m'])):,} per sq ft" if wants_psf and r.get("m") else aed(r.get("m")))
            rows.append([label + (" (so far)" if partial and not future else ""), f"{r['n']:,}", median, str(r.get("last") or "–")])
        if future:
            notes.append(f"{label} has not happened yet, so there are no completed records.")
    if wants_rent:
        mapped = fetch(f"select area_name_prop_ai a, count(*)::int n from propai_rents where {clause} "
                       "and contract_start_date >= %s and contract_start_date < %s "
                       "and deleted_at is null and coalesce(outlier_flag, '') <> '1' and contract_months = 12 and annual_amount > 0 "
                       "group by 1 order by 2 desc limit 3", (*cparams, min(p[1] for p in periods), max(p[2] for p in periods)))
    else:
        mapped = fetch(f"select area_name_prop_ai a, count(*)::int n from propai_sales where {clause} and instance_date >= %s "
                       f"group by 1 order by 2 desc limit 3", (*cparams, min(p[1] for p in periods)))
    mapping = ", ".join(str(m["a"]).title() for m in mapped if m.get("a"))
    filt = [f"area: {place.title()}" + (f" (DLD area records: {mapping})" if mapping else ""), f"bedrooms: {bed}" if bed is not None else "all bedroom counts",
            ("development status not filtered in lease records" if wants_rent else
             {"Existing": "ready (existing) only", "Off-Plan": "off-plan only"}.get(status, "ready and off-plan")),
            ("property type not filtered in lease records" if wants_rent else "apartments only" if apartments else "all property types"),
            "12-month contracts only (other lengths excluded)" if wants_rent else "deleted and outlier-flagged records excluded"]
    lines = [f"Dubai Land Department records for **{place.title()}**, exactly as filtered below:", "",
             "| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
             *["| " + " | ".join(r) + " |" for r in rows], "",
             "**Filters:** " + "; ".join(filt) + ".",
             "**Measure:** " + ("median price per sq ft (DLD records area in square metres; converted at 1 m² = 10.764 sq ft; records without an area are excluded)" if wants_psf
                               else "median annual rent" if wants_rent else "median sale price") + ".",
             ]
    lines += [f"- {n}" for n in dict.fromkeys(notes)]
    if len(periods) == 1 and not wants_rent and conversation_memory is not None:
        label, start, end = periods[0]
        calendar_month = start.day == 1 and end.day == 1 and (end.year * 12 + end.month) - (start.year * 12 + start.month) == 1
        _remember_sale_query(conversation_memory, {
            "action": "sales_count", "place": place.title(), "bedrooms": bed,
            "month": start.month if calendar_month else None,
            "year": start.year if calendar_month else None,
            "count": r["n"], "source_question": question,
            "sales_scope": {"date_from": start.isoformat(), "date_to": end.isoformat(),
                            "apartments": apartments, "status": status, "metric": "psf" if wants_psf else "price"},
        })
        _set_dialogue_state(conversation_memory, {"cohort": cohort})
    else:
        _set_dialogue_state(conversation_memory, {"action": "market_cohort", "place": place, "beds": bed, "cohort": cohort}, replace=True)
    turn = _fast_answer(question, "\n".join(lines))
    from app.answers.whole_request import rental_comparison
    if wants_rent and not renewal_only and rental_comparison(question) and len(rows) == 2:
        turn["covered_evidence_family"] = "annual_rent_comparison"
        turn["advice_kind"] = "annual_rent_comparison"
    return turn


_PULSE_ASK = re.compile(r"\bmarket\s+(?:pulse|overview)\b", re.I)


def _market_pulse_turn(question):
    """Explain and reconcile a Market Overview card count: same table, same filters (ACOT QA AI-017 read
    "market" as a project called The Market)."""
    from datetime import date, timedelta

    from app.answers.area_comparison import areas_in
    from app.database.postgres import fetch

    if not _PULSE_ASK.search(question or ""):
        return None
    named = areas_in(question)
    if not named:
        return None
    rows = fetch("select area, sales_12m, last_sale from propai_area_stats where upper(area) = upper(%s)", (named[0],))
    if not rows:
        return None
    row = rows[0]
    today = date.today()
    start = today - timedelta(days=365)
    shown = None
    for raw in re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{4,6}\b", question):
        value = int(raw.replace(",", ""))
        if not 1900 <= value <= 2100:
            shown = value
            break
    lines = [
        f"The Market Overview card for **{row['area'].title()}** counts recorded Dubai Land Department sales:",
        "",
        f"- **Period:** {start:%d %b %Y} to {today:%d %b %Y} (a rolling 12 months ending today)",
        "- **Included:** every recorded sale in the area, off-plan and ready, all property types, with a sale price above zero",
        "- **Excluded:** deleted records, records flagged as outliers, and dates after today",
        f"- **Count today:** **{int(row['sales_12m']):,}** sales; latest recorded sale {row['last_sale']}",
    ]
    if shown is not None and shown != int(row["sales_12m"]):
        diff = int(row["sales_12m"]) - shown
        lines += ["", f"The {shown:,} you saw differs by {diff:+,}. Rolling dates, new registrations and corrections "
                      "can change the count. I would need the date and filters on the earlier card to reconcile this difference."]
    elif shown is not None:
        lines += ["", f"That matches the {shown:,} on the card."]
    return _fast_answer(question, "\n".join(lines))


_ANALYTICAL_ASK = re.compile(
    r"\b(?:why|which|what|how|evidence|risk|reverse|undermine|net income|net yield|appreciation|liquidity|noise|"
    r"tenant demand|costs?|thesis|hold|stress|downside)\b", re.I)


async def _two_area_analysis_turn(question, conversation_memory, components, *, decision=None):
    from types import SimpleNamespace

    from app.answers.advice_turn import advice_answer
    from app.answers.area_comparison import appreciation_evidence, areas_in
    from app.retrieval.propai_catalog import canonical_area_name

    decision = decision or {}
    specific_metric = str(decision.get("requested_metric") or "").removeprefix("long_term_")
    financial_metrics = {"appreciation", "capital_appreciation", "capital_growth", "price_appreciation",
                         "price_growth", "resale_price_growth", "price_upside", "net_income",
                         "net_rental_income", "net_operating_income", "net_yield"}
    metric = ("unit_comparison" if decision.get("metric") == "unit_comparison"
              and specific_metric.removeprefix("annual_") not in financial_metrics else specific_metric)
    forward = re.search(r"\b(?:thesis|hold(?:ing)?|outlook|upside|long[- ]term|forward)\b", question, re.I)
    appreciation = (metric in {"appreciation", "capital_appreciation", "capital_growth", "price_appreciation",
                               "price_growth", "resale_price_growth", "price_upside"}
                    and (forward or decision.get("requested_action") == "area_comparison")
                    and not any(decision.get(key) is not None for key in ("month", "year", "months")))
    appreciation = appreciation or bool(not metric and forward and re.search(
        r"\b(?:appreciation|price upside|capital growth)\b", question, re.I,
    ))
    net_income = metric.removeprefix("annual_") in {
        "net_income", "net_rental_income", "net_operating_income", "net_yield",
    }
    if not (appreciation or net_income or metric == "unit_comparison") and (
        len((question or "").split()) < 9 or not _ANALYTICAL_ASK.search(question or "")
    ):
        return None  # "Compare Marina and JVC" keeps the plain comparison path with cards
    try:
        targets = list(dict.fromkeys(
            canonical_area_name(entity["name"]) for entity in decision.get("entities") or []
            if entity.get("kind") == "area" and entity.get("role") == "target"
            and entity.get("name") and entity["name"].casefold() in question.casefold()
        ))
        areas = tuple(targets) if len(targets) == 2 else await asyncio.to_thread(parse_area_comparison, question)
        if not areas and (appreciation or net_income or metric == "unit_comparison"):
            named = await asyncio.to_thread(areas_in, question)
            if len(named) == 2:
                areas = tuple(named)
        if not areas:
            if (decision.get("requested_action") == "general" and not decision.get("comparison")
                    and decision.get("subject") in (None, "unspecified")
                    and set(decision.get("evidence_sources") or ()) == {"guidance"}
                    and not decision.get("secondary_actions") and not decision.get("deliverables")):
                return None  # A financial topic alone does not request a pair of areas.
            if net_income:
                return _fast_answer(question, "Which two Dubai communities should I compare for net rental income?")
            if metric == "unit_comparison":
                return _fast_answer(question, "Which two communities or buildings should I compare for the requested unit characteristics?")
            return None
        from app.retrieval.propai_catalog import outside_dubai_city

        if any(outside_dubai_city(area) for area in areas):
            return _fast_answer(
                question,
                f"I can’t verify a like-for-like comparison of **{areas[0]}** and **{areas[1]}** "
                "from the available market records. For each location, compare the same unit type, "
                "purchase and sale costs, achieved rent, vacancy, owner costs and financing in a common currency.\n\n"
                "Your tax residence and ownership structure, holding period, spending currency and "
                "income goals can change which option works. Confirm the applicable tax treatment "
                "for your circumstances before comparing after-tax returns.",
            )
        if net_income:
            from app.answers.net_income_comparison import answer_net_income_comparison

            answer = await asyncio.to_thread(answer_net_income_comparison, question, conversation_memory, areas=areas)
            if not answer:
                # A missing matched-cohort input must not become a generic area ranking.
                answer = ("I need a single apartment bedroom count and a comparable purchase price "
                          "to compare matched rental records for net income. Area-wide averages cannot "
                          "establish that ranking, and actual net income also needs verified owner costs.")
            turn = _fast_answer(question, answer)
            turn["advice_kind"] = "net_income_comparison"
            return turn
        if appreciation:
            rows = await asyncio.gather(*(asyncio.to_thread(appreciation_evidence, area) for area in areas),
                                        return_exceptions=True)
            trends = {area: row if isinstance(row, dict) else {"area": area, "lookup": "failed"}
                      for area, row in zip(areas, rows)}
            record_evidence("appreciation_comparison", list(trends.values()))
            turn = _fast_answer(question, _appreciation_comparison(question, areas, trends))
            turn["advice_kind"] = "appreciation_comparison"
            return turn
        if matched := await asyncio.to_thread(
            _compare_unit_markets, question, areas, metric=metric, decision=decision,
        ):
            turn = _fast_answer(question, matched)
            turn["advice_kind"] = "unit_market_comparison"
            return turn
        if metric == "unit_comparison":
            return _fast_answer(question, "Which single bedroom count should I use to compare the two communities on the same basis?")
        table = await asyncio.to_thread(build_area_comparison, *areas)
    except Exception as exc:
        print(f"two-area analysis unavailable: {exc}")
        if net_income:
            turn = _fast_answer(question, "I couldn’t load the matched sales and rental records for this net-income comparison. Please try again.")
            turn["advice_kind"] = "net_income_comparison"
            turn["timing_ms"] = {"evidence_lookup_error": True}
            return turn
        if metric == "unit_comparison":
            turn = _fast_answer(
                question, "I couldn’t load comparable unit sales and leases for the requested filters. "
                "The two flats’ noise, time to sell and tenant demand need specific building or unit evidence."
            )
            turn["timing_ms"] = {"evidence_lookup_error": True}
            return turn
        return None
    if not table:
        return None
    figures = []
    for area in areas:
        try:
            m = await asyncio.to_thread(_market_numbers, area)
        except Exception:
            m = {}
        bits = [f"{k}={v}" for k, v in (m or {}).items() if v is not None and k in {
            "price_psf", "price_psf_change_pct", "sales_12m", "sales_change_pct", "gross_yield_pct", "growth_3y_pct",
            "median_price", "median_rent"}]
        if bits:
            figures.append(f"{area.title()} (last 12 months of DLD records): " + ", ".join(bits))
    turns = list(getattr(conversation_memory, "turns", None) or [])[-6:]
    turns.append({"user_question": "(ACOT recorded data for both areas)", "answer": "\n".join(figures) + "\n" + table})
    note = await advice_answer(
        question + "\nUse the ACOT figures above for both areas; say which figures are missing. Do not list projects.",
        SimpleNamespace(turns=turns), _llm_generate_from(conversation_memory, components))
    # The plain comparison closes with "ACOT has no yield…" and a follow-up offer; here the figures follow, so drop both.
    table = "\n".join(line for line in table.splitlines()
                      if not re.search(r"no yield or price-growth data|^would you like", line.strip(), re.I)).strip()
    answer = table + (f"\n\n{note}" if note else "")
    return _fast_answer(question, answer)


def _unit_market_rows(scopes, beds, low, high, months, start=None, end=None):
    """Read both communities through one scoped sales and lease query."""
    from app.database.postgres import CLEAN_SALE, fetch

    from app.retrieval.propai_catalog import master_siblings

    # A master's other stored labels join in, separated by "|" (DUBAI HILLS ESTATE|DUBAI HILLS).
    keys, levels = zip(*[("|".join([label.upper(), *master_siblings(label)]) if level == "master" else label.upper(), level)
                         for label, level in scopes])
    return fetch(
        f"""
        with scope as (
            select * from unnest(%s::text[], %s::text[]) with ordinality as a(label, level, position)
        ), inputs as not materialized (
            select %s::int as beds, %s::numeric as low, %s::numeric as high,
                   coalesce(%s::date, (current_date - make_interval(months => %s))::date) as date_from,
                   coalesce(%s::date, current_date + 1) as date_to
        ), sales as materialized (
            select a.position, s.location_key_project, (s.last_sale_date < s.instance_date) as repeat_sale
            from propai_sales s
            join scope a on ((a.level = 'master' and upper(s.master_project_prop_ai) = any(string_to_array(a.label, '|')))
                             or (a.level = 'area' and upper(s.area_name_prop_ai) = a.label))
            cross join inputs i
            where {CLEAN_SALE} and s.bedrooms = i.beds and s.development_status = 'Existing'
              and s.property_sub_type_en = 'Flat'
              and s.instance_date >= i.date_from and s.instance_date < i.date_to
              and (i.low is null or s.sale_price >= i.low) and (i.high is null or s.sale_price <= i.high)
        ), sale_totals as (
            select position, count(*) filter (where repeat_sale) as n from sales group by position
        ), priced_projects as (
            select distinct position, location_key_project from sales where location_key_project is not null
        ), lease_records as (
            select distinct on (a.position, r.pai_contract_id) a.position, r.annual_amount
            from propai_rents r
            join scope a on ((a.level = 'master' and upper(r.master_project_prop_ai) = any(string_to_array(a.label, '|')))
                             or (a.level = 'area' and upper(r.area_name_prop_ai) = a.label))
            cross join inputs i
            where r.deleted_at is null and r.bedrooms = i.beds and r.property_type = 'Apartment'
              and r.annual_amount > 0 and r.contract_months between 11 and 13 and r.units_in_contract = 1
              and r.pai_contract_id is not null and coalesce(r.outlier_flag, '') not in ('1', 'True')
              and r.contract_start_date >= i.date_from and r.contract_start_date < i.date_to
              and ((i.low is null and i.high is null) or exists (
                  select 1 from priced_projects p where p.position = a.position
                    and p.location_key_project = r.location_key_project
              ))
            order by a.position, r.pai_contract_id, r.contract_start_date desc, r.annual_amount
        ), lease_totals as (
            select position, count(*) as n,
                   percentile_cont(0.5) within group (order by annual_amount) as median_rent
            from lease_records group by position
        )
        select coalesce(s.n, 0) as sales, coalesce(r.n, 0) as leases, r.median_rent,
               i.date_from, i.date_to - 1 as date_through
        from scope a cross join inputs i
        left join sale_totals s using (position)
        left join lease_totals r using (position)
        order by a.position
        """,
        (list(keys), list(levels), beds, low, high, start, months, end),
    )


def _compare_unit_markets(question, areas, *, metric=None, decision=None):
    """Compare regular apartment records without inferring conditions at a specific unit."""
    from datetime import date, timedelta
    from app.retrieval.propai_catalog import exact_catalog_area

    decision = decision or {}
    beds = parse_bedrooms(question)
    if not beds and type(decision.get("beds")) is int and decision["beds"] >= 0:
        beds = [decision["beds"]]
    if len(beds) != 1 or not (
        metric == "unit_comparison"
        or (re.search(r"\b(?:resale|liquidity)\b", question, re.I)
            and re.search(r"\b(?:rental demand|rents?|leases?)\b", question, re.I))
    ):
        return None
    constraints = {item["field"]: item for item in decision.get("constraints") or [] if "field" in item}
    property_type = decision.get("home_type") or constraints.get("property_type", {}).get("value")
    subject = " and ".join(f"**{area.title() if area.isupper() and len(area) > 4 else area}**" for area in areas)
    if property_type not in {None, "apartment", "flat", "unit", "studio"} or _browse_home_types(question):
        return (f"I can’t verify matched sale and lease activity for the requested property type in {subject}. "
                "Comparable records need to match the home type, size, price range and dates.")
    scopes = [exact_catalog_area(area) for area in areas]
    if any(scope is None for scope in scopes) or scopes[0] == scopes[1]:
        return f"Please confirm the two distinct communities to compare. I couldn’t verify exact areas for {subject}."

    low, high = None, None
    price = parse_budget_aed(question)
    price_filter = constraints.get("budget_aed", {})
    operator = price_filter.get("operation")
    if price is not None:
        if operator in {"lt", "lte"}:
            high = price - (0.01 if operator == "lt" else 0)
        elif operator in {"gt", "gte"}:
            low = price + (0.01 if operator == "gt" else 0)
        else:
            low, high = round(price * 0.95), round(price * 1.05)

    months = decision.get("months") or 12
    if type(months) is not int or not 1 <= months <= 60:
        return f"Which period should I use for the comparison between {subject}?"
    year, month = decision.get("year"), decision.get("month")
    start = end = None
    try:
        if type(year) is int and type(month) is int:
            start, end = date(year, month, 1), date(year + (month == 12), month % 12 + 1, 1)
        elif type(year) is int:
            start, end = date(year, 1, 1), date(year + 1, 1, 1)
        if "from_date" in constraints or "to_date" in constraints:
            start = date.fromisoformat(constraints["from_date"]["value"])
            end = date.fromisoformat(constraints["to_date"]["value"]) + timedelta(days=1)
            if end <= start:
                raise ValueError("Non-positive date window")
    except (KeyError, TypeError, ValueError):
        return f"Please confirm the start and end dates for the comparison between {subject}."

    rows = _unit_market_rows(scopes, beds[0], low, high, months, start, end)
    if len(rows) != len(areas):
        return f"I couldn’t verify comparable sale and lease activity for both {subject} in the requested period."
    unit = "studio" if beds[0] == 0 else f"{beds[0]}-bedroom"
    period = (f"{rows[0]['date_from']} to {rows[0]['date_through']}" if start else f"last {months} months")
    lines = [
        f"I can compare **{unit} apartment activity** in {subject}, but the records can’t verify either individual flat.",
        "",
        f"**Recorded activity ({period})**",
        "",
        "| Area | Recorded repeat sales | Registered leases | Median annual rent |",
        "| --- | ---: | ---: | ---: |",
    ]
    for area, row in zip(areas, rows):
        rent = f"AED {round(row['median_rent']):,}" if row["median_rent"] is not None else "Unavailable"
        label = area.title() if area.isupper() and len(area) > 4 else area
        lines.append(f"| {label} | {row['sales']:,} | {row['leases']:,} | {rent} |")
    differences = []
    for key, label in (("sales", "recorded repeat sales"), ("leases", "registered leases"), ("median_rent", "median annual rent")):
        a, b = (row.get(key) for row in rows)
        if a is not None and b is not None and a != b:
            winner = areas[0] if a > b else areas[1]
            differences.append(f"**{winner}** has the higher {label}" if key == "median_rent"
                               else f"**{winner}** has more {label}")
    if differences:
        lines += ["", ". ".join(differences) + "."]
    if low is not None or high is not None:
        band = (f"AED {low:,.0f}–{high:,.0f}" if low is not None and high is not None else
                f"{'below' if operator == 'lt' else 'up to'} AED {price:,}" if high is not None else
                f"{'above' if operator == 'gt' else 'from'} AED {price:,}")
        scope = f"The sale prices use {band}. Leases are from the same projects and bedroom category."
    else:
        scope = ("These are bedroom-matched area indicators. Share the common asking price to compare "
                 "both areas within the same price band.")
    lines += [
        "", scope,
        "- **Resale:** Repeat-sale counts show completed resales. To compare liquidity, check comparable listings, stock and time to sell.",
        "- **Rental demand:** Lease activity helps assess demand. Compare building vacancy and available units before relying on it.",
        "- **Noise:** Visit the exact unit at relevant times. Check orientation, glazing, and exposure to roads or construction.",
    ]
    record_evidence("unit_market_comparison", {
        "bedrooms": beds[0], "property_type": "apartment", "months": months,
        "price_low": low, "price_high": high, "price_operator": operator, "start": start, "end_exclusive": end,
        "sale_measure": "count of recorded repeat sales of existing flats",
        "lease_measure": "distinct registered leases and median annual rent",
        "lease_scope": "projects in sale price scope" if price is not None else "bedroom-matched area",
        "rows": [{"area": area, "verified_label": scope[0], "level": scope[1], **row}
                 for area, scope, row in zip(areas, scopes, rows)],
    })
    return "\n".join(lines)


def _appreciation_comparison(question, areas, trends):
    """Compare measured prices and describe the evidence that would test each thesis."""
    years = re.search(r"\b((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten))[ -]years?\b", question, re.I)
    horizon = f"your {years[1]}-year hold" if years else "a long hold"
    historical = [(row["change_pct"], area) for area, row in trends.items() if row.get("change_pct") is not None]
    labels = {area: area.title() if area.isupper() else area for area in areas}
    lead = f"For {horizon}, I can compare recorded price trends, but the evidence doesn’t establish a forward winner."
    if len(historical) == 2 and historical[0][0] != historical[1][0]:
        lead += f" **{labels[max(historical)[1]]}** had the stronger recent change in recorded prices."
    else:
        lead += " The recent data do not establish a difference in historical price growth."
    lines = [lead, "", "These are median prices per sq ft for recorded completed-apartment sales. "
             "The change compares the latest 12 months with the prior 12 months. Changes in the mix of homes sold can affect the median.",
             "", "| Area | Recent AED/sq ft | Change vs prior year | Recorded sales, recent / prior | Latest sale |",
             "|---|---:|---:|---:|---|"]
    prices = [row.get("recent_psf") for row in trends.values() if row.get("recent_psf") is not None]
    for area in areas:
        row = trends[area]
        price = f"{row['recent_psf']:,}" if row.get("recent_psf") is not None else "Unavailable"
        change = _pct(row["change_pct"]) if row.get("change_pct") is not None else "Unverified"
        counts = (f"{row['recent_sales']:,} / {row['previous_sales']:,}"
                  if row.get("lookup") == "completed" else "Unavailable")
        lines.append(f"| {labels[area]} | {price} | {change} | {counts} | {row.get('latest_sale') or 'Unavailable'} |")
    lines.append("")
    for area in areas:
        price = trends[area].get("recent_psf")
        if len(prices) == 2 and prices[0] != prices[1]:
            if price == max(prices):
                thesis = "The higher entry price can hold if buyers keep paying a premium for comparable completed homes."
                challenge = "I’d reconsider if that premium narrows across several quarters of like-for-like resales, especially while comparable active listings rise."
            else:
                thesis = "The lower entry price leaves room for a catch-up if buyers absorb new handovers and paid resale prices rise."
                challenge = "I’d reconsider if completions and unsold listings rise while comparable resale prices stay flat or fall, even if transaction volume increases."
        else:
            thesis = "The appreciation case depends on sustained price gains for comparable completed homes."
            challenge = "I’d reconsider if same-building repeat sales or matched bedroom and size cohorts weaken for several quarters as completed stock rises."
        lines.append(f"- **{labels[area]}:** {thesis} {challenge}")
    return "\n".join(lines)


def _area_search_lead(decision, summary):
    """Name only the communities represented on this historical project page."""
    page = summary.get("search_page") or {}
    projects = summary.get("projects") or []
    if (decision.get("requested_action") != "search" or decision.get("subject") != "area"
            or decision.get("secondary_actions") or len(decision.get("actions") or ()) > 1
            or not page or page.get("more") or summary.get("budget_miss")
            or not summary.get("show_applied_price") or not projects
            or str(summary.get("catalog_place") or "").casefold() != "dubai"
            or not all(row.get("price_kind") == "recent_sale" and row.get("community") for row in projects)):
        return ""
    areas = list(dict.fromkeys(row["community"] for row in projects))
    return ("**Areas represented by the projects shown:** " + ", ".join(areas)
            + ". Use past sale prices to decide where to start looking. Individual homes may "
              "cost more than the project's median. Current listings and unit "
              "availability need separate confirmation.\n\n")


async def _attach_search_leases(question, decision, prepared, memory, *, linked_scope=None):
    """Fulfil the lease side of a catalog search against this page's exact keys."""
    from datetime import date, timedelta
    from app.answers.analytical_context import comparison_bounds, _sale_amount
    from app.answers.semantic_contract import TurnContract
    from app.answers.plan_scope import date_scope, normalize_scope_slots
    from app.answers.turn_resolve import market_today
    from app.retrieval.propai_catalog import project_lease_comparison

    if not TurnContract.from_plan(decision).needs_leases:
        return
    summary = prepared.get("structured_summary") or {}
    rows = summary.get("projects") or []
    if (not rows or summary.get("budget_miss") or prepared.get("project_search_leases")
            or linked_scope is None and (not summary.get("search_page") or summary.get("comparison"))):
        return
    state = linked_scope if linked_scope is not None else (
        memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {})
    keys = [row.get("key") for row in rows]
    if state.get("action") != "search":
        return
    from collections import Counter

    key_counts = Counter(keys)
    verified_keys = [key for key in keys if key and key_counts[key] == 1]
    try:
        scope = normalize_scope_slots(decision, project_comparison=True)
        bounds = date_scope(question, scope, {}, carry=False)
        start, end = comparison_bounds({**scope, "sales_scope": bounds}, market_today())
    except ValueError:
        prepared["fast_answer"] += "\n\nPlease confirm the rent period and unit filters for these projects."
        return
    beds = state.get("beds") if state.get("beds") is not None else scope.get("beds")
    home = state.get("search_property_type") or scope.get("home_type")
    home = None if home == "any" else home
    through = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    existing = (linked_scope or {}).get("_rendered_leases")
    if (existing and verified_keys == keys and len(keys) > 1
            and keys == [r["key"] for r in existing["rows"]]
            and (beds, home, start, through) == (
                existing["bedrooms"], existing["property_type"], existing["date_from"], existing["through_inclusive"])):
        prepared["project_search_leases"] = existing
        prepared["_already_rendered"] = True
        return
    failed = False
    try:
        rents = (await asyncio.to_thread(project_lease_comparison, verified_keys, bedrooms=beds,
                                         property_type=home, date_from=start, date_to=end)
                 if verified_keys else {})
    except Exception:
        logging.getLogger("acot.chat").exception("Registered project lease comparison failed")
        prepared.setdefault("timing_ms", {})["evidence_lookup_error"] = True
        rents, failed = {}, True
    facts = []
    for row, key in zip(rows, keys):
        lease = rents.get(key, {}) if key in verified_keys else {}
        status = ("unresolved_project" if key not in verified_keys else "lookup_failed" if failed
                  else "verified" if lease.get("median") is not None else "no_records")
        facts.append({
            "project": row["name"], "key": key,
            "lease_status": status,
            "contracts": lease.get("count", 0) if status in {"verified", "no_records"} else None,
            "median_sale_12mo": row.get("price") if row.get("price_kind") == "recent_sale" else None,
            "median_annual_rent": lease.get("median"),
        })
    receipt = {"bedrooms": beds, "property_type": home, "date_from": start, "through_inclusive": through,
               "source": "DLD registered single-unit leases", "rows": facts}
    record_evidence("project_search_leases", receipt)
    lines = [f"**Registered rents** for {_beds_label(beds)}{home + ' ' if home else ''}units, {start} to {through}",
             "", "| Project | Median annual rent | Contracts |", "| --- | ---: | ---: |"]
    for row in facts:
        rent = row["median_annual_rent"]
        name = row["project"].replace("|", r"\|")
        label = (_sale_amount(rent) if rent is not None else
                 {"unresolved_project": "Project link unverified", "lookup_failed": "Records temporarily unavailable",
                  "no_records": "No matching records"}[row["lease_status"]])
        contracts = row["contracts"] if row["contracts"] is not None else "—"
        lines.append(f"| {name} | {label} | {contracts} |")
    lines.extend(["", "These are historical registered rents. Current asking rents may differ."])
    prepared["fast_answer"] = "\n\n".join(filter(None, (prepared["fast_answer"], "\n".join(lines))))
    prepared["project_search_leases"] = receipt
    prepared["comparison_has_internal_evidence"] = any(
        row["median_sale_12mo"] is not None or row["lease_status"] == "verified" for row in facts)


async def _prepare_acot_turn(question, components, *, semantic_decision=None, input_question=None):
    """Prepare a turn; a broker's CRM/claim part carried from a mixed question rides along with the market answer."""
    components.pop("_resolved_action", None)  # set per turn by the understanding step
    from app.agent import loop as agent

    profile = components.get("profile") or {}
    crm_companion = (
        (components.get("audience") or "buyer") == "broker"
        and isinstance(profile, dict)
        and isinstance(profile.get("companion"), dict)
        and profile["companion"].get("kind")
    )
    # A broker's Ask ACOT turn carries their CRM (leads, pipeline, the lead on screen) in profile.companion. The
    # market agent has no CRM tools: the CRM companion answers lead / pipeline questions, and only a market
    # question (or the market half of a mixed one) goes on to the agent.
    market_half = None
    if crm_companion and agent.enabled() and components.get("conversation_memory") is not None:
        from app.answers.broker_companion import prepare_companion_turn

        companion_turn = await prepare_companion_turn(question, components, profile["companion"])
        part = companion_turn.get("broker_companion") or {}
        if not part.get("market") and not part.get("alsoMarket"):
            return companion_turn
        profile.pop("companion", None)
        if part.get("alsoMarket") and not part.get("market"):
            components["_carry_companion"] = part
            # The agent gets only the market half; the leads half is answered by the companion below it.
            market_half = part.get("marketQuestion")
        crm_companion = False
    if not crm_companion and agent.enabled() and (memory := components.get("conversation_memory")) is not None:
        # The reasoning agent answers every chat turn: tools, code-checked numbers; None gives a short retry note.
        llm = _llm_client_from(memory, components)
        if llm is not None and hasattr(llm, "client"):
            done = await agent.run_agent(market_half or input_question or question, memory, llm)
            if not done:  # the chatbot never uses the old pipeline
                return _fast_answer(question, agent.WAIT_REPLY)
            if done:
                turn = _fast_answer(question, done["answer"], projects=done["projects"])
                turn.update(advice_kind="agent", action_status="verified", agent_tools=done["tools"])
                turn.setdefault("timing_ms", {}).update(done.get("timing_ms") or {})
                from app.memory.chat_digest import snapshot

                # Saved with the answer (response data), so a reload restores the chat's key facts.
                turn["structured_summary"]["chat_memory"] = snapshot(memory)
                if done["projects"]:
                    # The app draws property cards (linked to each project page) only for card response types.
                    turn["structured_summary"]["show_project_cards"] = True
                if done.get("communities"):  # a card for each community the answer names
                    turn["structured_summary"]["community"] = done["communities"]
                if (carry := components.pop("_carry_companion", None)):  # the CRM half of a mixed question
                    turn["broker_companion"] = carry
                    turn["companion_suffix"] = f"**For you:** {carry['answer']}" if carry.get("answer") else ""
                return turn
    from app.answers.query_rewrite import active_request
    from app.answers.advice_turn import school_access_note
    from app.answers.requirement_coverage import explicit_requirements

    request = active_request(question)
    if school_access_note(request):
        lookup = re.split(r"(?<=[.!?])\s+(?=(?:before|how|what|which)\b)", request, maxsplit=1, flags=re.I)[0]
        from app.answers.query_rewrite import is_fresh_filtered_browse
        if is_fresh_filtered_browse(lookup):
            request = lookup
    if semantic_decision:
        from app.answers.turn_resolve import normalize_buyer_route

        semantic_decision = normalize_buyer_route(input_question or question, semantic_decision)
    coverage_context = {"decision": semantic_decision, "input_question": input_question}
    profile = components.get("profile")
    companion = profile.get("companion") if isinstance(profile, dict) else None
    try:
        prepared = await _prepare_acot_turn_inner(request, components, original_question=question,
                                                 coverage_context=coverage_context)
    finally:
        if companion:  # the broker step takes it so sub-turns don't ask twice; a retry of this question needs it back
            profile["companion"] = companion
    decision = coverage_context.get("decision") or {}
    from app.answers.semantic_contract import TurnContract, execution_summary

    contract = TurnContract.from_plan(decision)
    prepared["_turn_contract"] = contract

    if prepared.get("use_fast") and prepared.get("fast_answer"):
        if contract.action in {"search", "page_next"} and len(contract.operations) == 1:
            await _attach_search_leases(input_question or question, decision, prepared, components.get("conversation_memory"))
        if prepared.get("project_search_leases") or prepared.get("project_market_comparison"):
            from app.answers.grounding import align_registered_rents

            align_registered_rents(prepared)
        prepared["fast_answer"] = _area_search_lead(decision, prepared.get("structured_summary") or {}) + prepared["fast_answer"]

    prepared["verified_calculation"] = prepared.get("verified_calculation", False) or coverage_context.get("verified_calculation", False)
    prepared["semantic_execution"] = execution_summary(decision, prepared, coverage_context.get("execution_path"))
    if _continues_financial_context(decision, getattr(components.get("conversation_memory"), "finance_scenario", None)):
        prepared["_keep_strategy"] = True
    if decision.get("requested_action"):
        logging.getLogger("acot.chat").debug(
            "Semantic execution action=%s route=%s status=%s contract=%s subactions=%d lookup_error=%s",
            decision.get("requested_action"), decision.get("route"), prepared.get("action_status", "rendered"),
            prepared.get("execution_contract", "existing_executor"), len(prepared.get("requested_action_coverage") or ()),
            bool((prepared.get("timing_ms") or {}).get("evidence_lookup_error")))
    prepared["requirements"] = () if decision.get("requested_action") == "repeat_answer" else explicit_requirements(question, decision)
    if components.get("_judge_staged"):
        prepared["response_judge_router"] = decision
        prepared["response_judge_requirements"] = prepared["requirements"]
        if prepared["verified_calculation"]:
            prepared.setdefault("response_judge_evidence", {})["verified_calculation"] = prepared.get("fast_answer")
    if decision.get("requested_action"):
        prepared["intent_attempt"] = {
            "action": decision["requested_action"],
            "source": decision.get("information_source"),
            "status": "lookup_failed" if (prepared.get("timing_ms") or {}).get("evidence_lookup_error") else "attempted",
        }
        page = prepared.get("structured_summary") or {}
        if prepared.get("independent_searches"):
            prepared["intent_attempt"]["displayed_searches"] = prepared["independent_searches"]
        elif (page.get("search_page") and page.get("projects") and not page.get("budget_miss")
                and contract.action in {"search", "page_next"}):
            state = components["conversation_memory"].get_dialogue_state()
            if state.get("action") == "search":
                prepared["intent_attempt"]["displayed_search"] = {
                    "budget_aed": state.get("budget_aed"), "area": state.get("place"),
                    "beds": state.get("beds"), "home_type": state.get("search_property_type"),
                    "ready": state.get("ready_only"),
                    "projects": [{"name": p.get("name"), "key": p.get("key") or p.get("id")}
                                 for p in page["projects"] if p.get("name")],
                }
        if prepared.get("_yield_cap"):
            prepared["intent_attempt"]["yield_cap"] = prepared["_yield_cap"]
        if (decision["requested_action"] == "guidance" and decision.get("purpose") == "investment"
                and not decision.get("buyer_context_hypothetical")):
            from app.answers.buyer_context import _amount
            amount = _amount(question)
            if (amount and amount == parse_budget_aed(question) and re.search(
                    r"\b(?:my|our)\s+budget\b|\b(?:I|we)(?:['’]m|['’]re| am| are)?\s+"
                    r"(?:(?:plan(?:ning)?|want|intend|looking) to|can|will)\s+invest\s+(?:AED\s*)?\d", question, re.I)):
                prepared["intent_attempt"]["purchase_budget"] = amount
                prepared["intent_attempt"]["budget_statement"] = question[:500]
                if decision.get("task_relation") == "new":
                    _forget_previous_task(components.get("conversation_memory"))
        if prepared.get("_ranked_areas") or prepared.get("project_search_leases") or decision.get("_rank_selection"):
            memory = components.get("conversation_memory")
            history = getattr(memory, "turns", None) or []
            prior = (history[-1].get("intent_attempt") or {}) if history else {}
            attempt = prepared["intent_attempt"]
            if prior.get("budget_statement") and prior.get("purchase_budget") == decision.get("budget_aed"):
                attempt.update(purchase_budget=prior["purchase_budget"], budget_statement=prior["budget_statement"])
            if decision.get("_rank_selection"):
                attempt["compared_areas"] = decision["_rank_selection"]
            if leases := prepared.get("project_search_leases"):
                browse = getattr(memory, "project_browse", None)
                pages = (browse or {}).get("pages") or []
                if (pages and [p.get("key") for p in pages[-1]] == [row["key"] for row in leases["rows"]]):
                    browse["lease_period"] = (leases["date_from"], leases["through_inclusive"])
                attempt["shortlist"] = {
                    "projects": [row["project"] for row in leases["rows"]],
                    "market_rows": leases["rows"],
                    "rent_period": [leases["date_from"], leases["through_inclusive"]],
                    "beds": leases["bedrooms"], "home_type": leases["property_type"],
                    "ready": memory.get_dialogue_state().get("ready_only"),
                    "area": memory.get_dialogue_state().get("place"),
                }
                if decision.get("_selected_ranked_area") in (prior.get("compared_areas") or ()):
                    attempt["compared_areas"] = prior["compared_areas"]
    if decision.get("information_source"):
        prepared["memory_information_source"] = decision["information_source"]
    if coverage_context.get("buyer_statements"):
        prepared["buyer_statements"] = coverage_context["buyer_statements"]
    place = decision.get("place")
    if isinstance(place, str) and place.casefold() in question.casefold():
        prepared["requested_place"] = place
    recall_anchor = decision.get("recall_anchor")
    if (not prepared.get("search_edit_explained")
            and decision.get("information_source") == "both" and decision.get("recall_fields")
            and isinstance(recall_anchor, str) and recall_anchor.strip()
            and recall_anchor.casefold() in (input_question or question).casefold()):
        from app.answers.conversation_recall import render_recall

        recall = render_recall(components.get("conversation_memory"), decision)
        prepared["companion_suffix"] = "\n\n".join(filter(None, (prepared.get("companion_suffix"), recall)))
    prepared["question"] = question
    carry = coverage_context.get("carry_companion")
    if carry and not prepared.get("broker_companion"):
        prepared["broker_companion"] = carry
        prepared["companion_suffix"] = f"**For you:** {carry['answer']}" if carry.get("answer") else ""
    # A vacancy or viewing ask gets an honest line, whichever path answered it (ACOT QA R02).
    from app.answers.advice_turn import availability_note, document_note, scope_note

    doc_note = None if prepared.get("advice_kind") else document_note(question, prepared.get("documents"))
    if doc_note:
        from app.answers.advice_turn import document_cards, documents_block
        from app.retrieval.propai_catalog import project_documents_for_question

        try:
            info = project_documents_for_question(question)
            found = documents_block(info, question)
            if found:
                prepared["documents"] = document_cards(info)
        except Exception as exc:
            print(f"project documents unavailable: {exc}")
            found = None
        doc_note = found or doc_note  # the official files when on file; "not on file" only when there are none
    if doc_note and prepared.get("use_fast") and prepared.get("fast_answer"):
        prior_answer = prepared["fast_answer"]
        unresolved = re.search(r"\b(?:do not|don't|could not|couldn't)\s+(?:have|find|identify)\s+a\s+project\b",
                               prior_answer, re.I)
        prepared["fast_answer"] = doc_note if found and unresolved else f"{doc_note}\n\n{prior_answer}"
        doc_note = None
    bus = bool(_CONSTRAINT_ASK.search(question) and re.search(r"\b(?:can use|can take|accept) a school bus\b", question, re.I))
    available_note = availability_note(question)
    if (not available_note and prepared.get("question_type") == "search"
            and (prepared.get("structured_summary") or {}).get("projects")
            and re.search(r"\b(?:find|show|list|looking for)\b.*\bfor sale\b", question, re.I)):
        available_note = "The sale prices shown are historical. Current asking prices and unit availability are unverified."
    notes = [] if prepared.get("advice_kind") else [
        available_note, doc_note,
        school_access_note(question),
        "School transport: a school bus is acceptable." if bus else None,
        scope_note(question, prepared.get("fast_answer") if prepared.get("use_fast") else None),
    ]
    if any(notes):
        prepared["companion_suffix"] = "\n\n".join(p for p in (prepared.get("companion_suffix"), *notes) if p)
    return _ensure_prepared_turn(prepared)


async def _route_market_turn(question, components, timing_ms, ask_started, *, decision=None):
    """Choose and execute one market action before any legacy query rewriting."""
    conversation_memory = components["conversation_memory"]
    rag_chain = components["rag_chain"]

    from app.answers.rental_evidence import rental_evidence_answer
    from app.answers.turn_resolve import contextual_market_resolution

    resolution = contextual_market_resolution(question, conversation_memory, decision)
    if resolution and resolution["action"] == "sales_count" and resolution.get("subject") == "area":
        from app.answers.turn_resolve import state_updates_from_resolution
        from app.retrieval.propai_catalog import exact_catalog_area, known_dubai_label

        place = resolution.get("place")
        compatible = all(item.get("field") in {"area", "bedrooms", "months", "month", "year"}
                         for item in (decision.get("constraints") or []) if isinstance(item, dict))
        if (place and compatible and not resolution.get("budget_aed")
                and (place.casefold() == "dubai" or await asyncio.to_thread(exact_catalog_area, place)
                     or await asyncio.to_thread(known_dubai_label, place))):
            _reset_market_references(conversation_memory, place)
            _set_dialogue_state(conversation_memory, state_updates_from_resolution(resolution), replace=True)
            try:
                turn = await asyncio.to_thread(_execute_sales_from_state, question, conversation_memory)
            except Exception:
                timing_ms["evidence_lookup_error"] = True
                turn = _fast_answer(question, "I couldn't retrieve the requested sale count right now. Please try again.")
            turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                        conversation_memory=conversation_memory)
            return turn

    if hasattr(conversation_memory, "get_dialogue_state"):
        rental = await asyncio.to_thread(rental_evidence_answer, question, conversation_memory)
        if rental is not None:
            _reset_market_references(conversation_memory, conversation_memory.get_dialogue_state().get("place"))
            turn = _fast_answer(question, rental)
            turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                        conversation_memory=conversation_memory, advice_kind="rental_evidence")
            return turn

    affordability = await asyncio.to_thread(_all_in_budget_turn, question, conversation_memory)
    if affordability is not None:
        affordability.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                             conversation_memory=conversation_memory)
        return affordability

    from app.answers.developer_inventory import answer_developer_inventory

    inventory_answer = await asyncio.to_thread(answer_developer_inventory, question, conversation_memory)
    if inventory_answer is not None:
        if _dialogue_action(conversation_memory) == "developer_inventory":
            _reset_market_references(conversation_memory, conversation_memory.get_dialogue_state()["place"])
        timing_ms["rewrite"] = 0
        turn = _fast_answer(question, inventory_answer)
        turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                    conversation_memory=conversation_memory, advice_kind="developer_inventory")
        return turn

    area_turn = await asyncio.to_thread(_catalog_area_turn, question, conversation_memory)
    if area_turn is not None:
        timing_ms["rewrite"] = 0
        area_turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                         conversation_memory=conversation_memory)
        return area_turn

    from app.answers.project_facts import explicit_fact_subject
    from app.retrieval.project_hyde import is_project_content_question

    named_checked = explicit_fact_subject(question) is not None or is_project_content_question(question)
    if named_checked:
        named = await _named_project_turn(question, conversation_memory, components, decision=decision)
        if named is not None:
            named.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                         conversation_memory=conversation_memory)
            return named

    knowledge = await _knowledge_turn(question, conversation_memory, components)
    if knowledge is not None:
        knowledge.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                         conversation_memory=conversation_memory)
        return knowledge

    # Explicit references to displayed properties retain their transaction action.
    if (_TRANSACTION.search(question) and _TX_DEIXIS.search(question)
            and await asyncio.to_thread(_transaction_subject, question, conversation_memory)):
        transaction = await asyncio.to_thread(_transaction_turn, question, conversation_memory)
        if transaction is not None:
            transaction.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                               conversation_memory=conversation_memory)
            return transaction

    # Two named areas plus an analytical ask ("Rank Arjan and JVC for net income… which costs could reverse it?"):
    # the area table from the database, then a short answer to the actual question over those figures (ACOT QA
    # AI-004, AI-005, AI-010 got a citywide ranking or only one of the two areas).
    from app.answers.advice_turn import advice_kind as _ak

    try:
        cohort = await asyncio.to_thread(_supply_turn, question)
        if cohort is None and _ak(question) != "calc":
            cohort = await asyncio.to_thread(_cohort_turn, question, conversation_memory)
    except Exception as exc:
        print(f"market evidence lookup unavailable: {type(exc).__name__}")
        timing_ms["evidence_lookup_error"] = True
        cohort = _fast_answer(question, "I couldn’t check the requested market records right now. Please try again.")
    if cohort is not None:
        cohort.update({"timing_ms": timing_ms, "ask_started": ask_started, "rag_chain": rag_chain,
                       "conversation_memory": conversation_memory})
        return cohort
    pulse = await asyncio.to_thread(_market_pulse_turn, question)
    if pulse is not None:
        pulse.update({"timing_ms": timing_ms, "ask_started": ask_started, "rag_chain": rag_chain,
                      "conversation_memory": conversation_memory})
        return pulse
    for record_turn in (_latest_sale_turn,):
        record = await asyncio.to_thread(record_turn, question)
        if record is not None:
            record.update({"timing_ms": timing_ms, "ask_started": ask_started, "rag_chain": rag_chain,
                           "conversation_memory": conversation_memory})
            return record
    two_areas = await _two_area_analysis_turn(question, conversation_memory, components, decision=decision)
    if two_areas is not None:
        two_areas.update({"timing_ms": timing_ms, "ask_started": ask_started, "rag_chain": rag_chain,
                          "conversation_memory": conversation_memory})
        return two_areas

    # A named project ("starting price of Serenz by Danube", "What is Sartoria") or amenities of the
    # cards on screen: answer that project from its own facts, never re-list the last browse. Before the
    # place-inheritance rewrite below, which turns "recent sale of Gallery Villas" into a Sports City browse.
    named_project = None if named_checked else await _named_project_turn(question, conversation_memory, components, decision=decision)
    if named_project is not None:
        named_project["timing_ms"] = timing_ms
        named_project["ask_started"] = ask_started
        named_project["rag_chain"] = rag_chain
        named_project["conversation_memory"] = conversation_memory
        return named_project

    # Today / latest sale date: calendar + Prop-AI max(instance_date), no LLM.
    freshness = await asyncio.to_thread(_data_freshness_turn, question)
    if freshness is not None:
        freshness["timing_ms"] = timing_ms
        freshness["ask_started"] = ask_started
        freshness["rag_chain"] = rag_chain
        freshness["conversation_memory"] = conversation_memory
        return freshness

    # "Top 5 developers by sales value": a ranking, answered from the sales table. Before the interpreter step, which
    # read it as "the highest single sale". Only citywide; a named community goes the normal way.
    if _DEVELOPER_VALUE_RANK.search(question or ""):
        _place = extract_place(question)
        if not _place or str(_place).strip().lower() == "dubai":
            developer_early = await asyncio.to_thread(_developer_rank_turn, question)
            if developer_early is not None:
                developer_early["timing_ms"] = timing_ms
                developer_early["ask_started"] = ask_started
                developer_early["rag_chain"] = rag_chain
                developer_early["conversation_memory"] = conversation_memory
                return developer_early

    # "Show me that in a bar chart": draw what is on screen, before the interpreter step repeats the old answer.
    if _CHART_ASK.search(question or ""):
        chart_early = await asyncio.to_thread(_chart_turn, question, conversation_memory)
        if chart_early is not None:
            chart_early["timing_ms"] = timing_ms
            chart_early["ask_started"] = ask_started
            chart_early["rag_chain"] = rag_chain
            chart_early["conversation_memory"] = conversation_memory
            return chart_early

    # Projects ranked by rental yield: before the interpreter step, which sent it to "ACOT does not have rental yield".
    if _YIELD_RANK_ASK.search(question or ""):
        yield_early = await asyncio.to_thread(_yield_projects_turn, question, conversation_memory)
        if yield_early is not None:
            yield_early["timing_ms"] = timing_ms
            yield_early["ask_started"] = ask_started
            yield_early["rag_chain"] = rag_chain
            yield_early["conversation_memory"] = conversation_memory
            return yield_early

    # On-screen compare / best-of-shown before sticky followup/understood —
    # otherwise LLM resolve re-runs the prior afford with Business Bay + budget.
    compare_shown_early = await asyncio.to_thread(
        _compare_shown_turn, question, conversation_memory
    )
    if compare_shown_early is not None:
        compare_shown_early["timing_ms"] = timing_ms
        compare_shown_early["ask_started"] = ask_started
        compare_shown_early["rag_chain"] = rag_chain
        compare_shown_early["conversation_memory"] = conversation_memory
        return compare_shown_early
    shortlist_early = await asyncio.to_thread(
        _shortlist_recommend_turn, question, conversation_memory
    )
    if shortlist_early is not None:
        shortlist_early["timing_ms"] = timing_ms
        shortlist_early["ask_started"] = ask_started
        shortlist_early["rag_chain"] = rag_chain
        shortlist_early["conversation_memory"] = conversation_memory
        return shortlist_early

    # Deterministic state patches handle paging and explicit filter edits.
    # The shared resolver interprets remaining messages once, using the original question.
    followup_turn = None if resolution or (decision and decision.get("requested_action")) else await _dialogue_followup_turn(
        question, conversation_memory, components
    )
    if followup_turn is not None:
        merged = dict(timing_ms)
        merged.update(followup_turn.get("timing_ms") or {})
        followup_turn["timing_ms"] = merged
        followup_turn["ask_started"] = ask_started
        followup_turn["rag_chain"] = rag_chain
        followup_turn["conversation_memory"] = conversation_memory
        return followup_turn

    if resolution is None and decision and decision.get("route") == "guidance":
        resolution = {"action": "guidance", "source": "contextual", "confidence": 1.0, "place": decision.get("place")}
    interpreted = bool(decision and decision.get("requested_action"))
    understood = (await _understood_turn(question, conversation_memory, components, semantic_resolution=resolution,
                                        interpreted=interpreted)
                  if resolution or interpreted else await _understood_turn(question, conversation_memory, components))
    if understood is not None:
        merged = dict(timing_ms)
        merged.update(understood.get("timing_ms") or {})
        understood["timing_ms"] = merged
        understood["ask_started"] = ask_started
        understood["rag_chain"] = rag_chain
        understood["conversation_memory"] = conversation_memory
        return understood

    if components.get("_resolved_action") in {"search", "sales_list", "sales_count", "sales_stat", "project_count"}:
        unavailable = _fast_answer(question, "I couldn't retrieve the requested records right now. Please try again.")
        unavailable.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                           conversation_memory=conversation_memory)
        return unavailable
    return None


_DISPLAYED_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
}


def _displayed_community_reference(memory, decision):
    """Resolve a follow-up against the last displayed community list."""
    if not decision or not hasattr(memory, "get_dialogue_state"):
        return None
    state = memory.get_dialogue_state() or {}
    names = [name for name in ((state.get("last_result") or {}).get("communities") or []) if name]
    continuing = (decision.get("task_relation") in {"continue", "switch", "review"}
                  or decision.get("result_mode") == "reuse")
    if not continuing:
        return None
    positions = decision.get("result_positions") or []
    place = str(decision.get("place") or "").strip()
    entity_names = [str(item.get("name") or "").strip() for item in decision.get("entities") or ()
                    if item.get("kind") == "area" and item.get("name")]
    if state.get("action") in {"recommend", "area_rank"} and names:
        if len(positions) == 1 and type(positions[0]) is int and 1 <= positions[0] <= len(names):
            return {"name": names[positions[0] - 1], "position": positions[0], "communities": names}
        matched = next((name for name in names if place and name.casefold() == place.casefold()), None)
        if matched and (not entity_names or any(matched.casefold() == item.casefold() for item in entity_names)):
            position = next((index for index, name in enumerate(names, 1) if name.casefold() == matched.casefold()), None)
            return {"name": matched, "position": position, "communities": names}
        return None
    # Keep a planner-resolved community when the displayed list is missing but
    # the follow-up still carries the same position and area identity.
    if (len(positions) == 1 and type(positions[0]) is int and positions[0] > 0 and place
            and any(place.casefold() == item.casefold() for item in entity_names)):
        return {"name": place, "position": positions[0], "communities": []}
    return None


def _evidence_metric_turn(question, memory, decision):
    from app.answers.area_comparison import areas_in
    from app.answers.plan_scope import referenced_area
    from app.answers.market_evidence import asks_to_verify_unidentified_source, evidence_limitation, stock_share
    from app.answers.public_language import wants_one_sentence

    project = decision.get("project")
    if decision.get("requested_metric") == "project_existence" and project and project.casefold() in question.casefold():
        from app.retrieval.propai_catalog import exact_project_candidates

        candidates = exact_project_candidates(project)
        record_evidence("project_existence", {"requested_project": project, "matches": candidates})
        if len(candidates) == 1:
            row = candidates[0]
            details = " · ".join(filter(None, (row.get("master_project") or row.get("area"), row.get("developer"))))
            name = row["name"] + (f" · {details}" if details else "")
            text = f"I found a project record for **{name}**. That verifies the project identity in the catalogue. A completed unit and its current asking price still need dated unit-level confirmation."
        elif candidates:
            text = f"Several project records match **{project}**. Please confirm the developer or community before I quote a price."
        else:
            text = (f"I couldn’t verify a project named **{project}**. I can’t confirm that the requested unit "
                    "exists or give a price without a matching project record. Check the exact registered project "
                    "name or number in Dubai Land Department’s Project Status service or Dubai REST. "
                    "Even a project match would still need dated confirmation for that unit.")
        result = _fast_answer(question, text)
        if not candidates:
            result["covered_evidence_family"] = "unverified_project_source"
        return result
    metric = "source_verification" if asks_to_verify_unidentified_source(question) else decision.get("metric")
    if metric == "asking_inventory" and decision.get("requested_metric") == "current_rent":
        metric = "current_rent"
    raw_timing = decision.get("timing") or ""
    timing = raw_timing if raw_timing.casefold() in question.casefold() else ""
    if metric == "stock_share" and (share := stock_share(question, decision)):
        result = _fast_answer(question, share)
        result["advice_kind"] = "market_evidence"
        return result
    areas = areas_in(question)
    displayed = _displayed_community_reference(memory, decision)
    named_place = decision.get("place") or ""
    if named_place and named_place.casefold() not in question.casefold() and not (
            displayed and named_place.casefold() == displayed["name"].casefold()):
        named_place = displayed["name"] if displayed else ""
    elif not named_place and displayed:
        named_place = displayed["name"]
    place = " and ".join(areas) if len(areas) > 1 else (named_place or next(iter(areas), None) or extract_place(question) or "")
    state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    inherited = referenced_area(question, decision, state, areas or named_place)
    scope = inherited or (displayed["name"] if displayed else "") or (
        place if areas or place.casefold() in question.casefold() else "")
    if scope.isupper():
        scope = scope.title()
    if metric == "unit_availability" and scope:
        from app.retrieval.propai_catalog import known_dubai_label

        scope = known_dubai_label(scope) or scope
    concise_availability = (metric == "unit_availability" and wants_one_sentence(question)
                            and not any(decision.get(key) for key in ("qualifiers", "budget_aed", "comparison"))
                            and not decision.get("ready") and decision.get("beds") is None)
    limitation = evidence_limitation(metric, scope=scope, timing=timing, one_sentence=concise_availability)
    if not limitation:
        return None
    single_area = (scope and len(areas) < 2 and not decision.get("project")
                   and decision.get("subject") not in {"named_project", "shown_projects"})
    if single_area and (metric == "stock_share" or concise_availability):
        _reset_market_references(memory, scope, preserve_cards=scope == state.get("place"))
        _set_dialogue_state(memory, {
            "action": "market_evidence", "place": scope, "beds": decision.get("beds"),
            "source_question": question,
        }, replace=True)
    if metric == "unit_availability":
        if concise_availability:
            result = _fast_answer(question, limitation)
            result["advice_kind"] = "market_evidence"
            result["evidence_limitation_metric"] = metric
            return result
        from app.answers.advice_turn import availability_clarifier

        stated_beds = parse_bedrooms(question)
        bed = stated_beds[0] if len(stated_beds) == 1 else decision.get("beds")
        cap = parse_budget_aed(question) or decision.get("budget_aed")
        total = any(item.get("field") == "all_in" and item.get("value") == "true"
                    and item.get("operation") in {"set", "keep"} for item in decision.get("constraints") or [])
        total = total or bool(re.search(r"\b(?:all[- ]in|including (?:all )?(?:closing )?(?:fees|costs))\b", question, re.I))
        requested_count = decision.get("record_limit")
        counted_request = type(requested_count) is int and requested_count > 0
        record_evidence("viewing_evidence_coverage", {
            "area": scope or None, "bedrooms": bed, "budget_aed": cap, "all_in_budget": total,
            "requested_options": requested_count,
            "displayed_community": displayed["name"] if displayed else None,
            "displayed_position": displayed["position"] if displayed else None,
            "displayed_result_type": "community" if displayed else None,
            "available_sources": ["recorded transactions", "project catalogue"],
            "live_vacancy_or_booking_source_available": False,
            "availability_confirmation_dates": [],
        })
        if counted_request:
            vacant = any(item.get("field") == "vacant" and item.get("value") == "true"
                         for item in (decision.get("constraints") or []) if isinstance(item, dict))
            noun = "home" if requested_count == 1 else "homes"
            unit = " ".join(part for part in ("vacant" if vacant else "", _bed_label(bed) if type(bed) is int else "", noun) if part)
            where = f" in **{scope}**" if scope else ""
            budget = f" within **AED {cap:,}{' all-in' if total else ''}**" if type(cap) is int and cap > 0 else ""
            limitation = (
                f"Availability for **{requested_count} {unit}**{where}{budget}"
                + (f" (**{timing}**)" if timing else "")
                + " and the viewing time still need confirmation from the listing agent. "
                "Recorded sales and project details cover past transactions and the building itself.\n\n"
                "Ask for the building and unit number, "
                f"a written {'vacancy' if vacant else 'availability'} confirmation dated as of the check, "
                "the name of the person who confirmed it, and the agreed viewing date and time."
            )
            if total:
                limitation += " Get an itemized purchase price and closing costs before treating it as within budget."
        detail = []
        if type(bed) is int and 0 <= bed <= 20:
            detail.append(_bed_label(bed))
        if type(cap) is int and cap > 0:
            detail.append(f"AED {cap:,}{' all-in' if total else ''}")
        if decision.get("ready") is True:
            detail.append("ready home")
        if detail and not counted_request:
            limitation += f" I kept your search criteria: {', '.join(detail)}."
        qualifiers = [part for part in decision.get("qualifiers") or [] if isinstance(part, str)
                      and 2 <= len(part) <= 60 and part.casefold() in question.casefold()]
        if qualifiers:
            limitation += f" Please also confirm these unit features: {', '.join(dict.fromkeys(qualifiers))}."
        close = re.search(r"\b(?:buy|purchase|close|complete) (?:within|in) (\d{1,3}) days\b", question, re.I)
        if close and f"{close[1]} days" not in timing:
            limitation += f" Confirm that the seller can close within your {close[1]}-day deadline."
        limitation += availability_clarifier(question, scope, cap, total)
        if displayed:
            ordinal = _DISPLAYED_ORDINALS.get(displayed["position"], f"number {displayed['position']}")
            limitation = (
                f"The {ordinal} result was **{displayed['name']}**, a community from the previous shortlist, "
                "not a specific property or unit. "
                + limitation
            )
            single_area = False
        if single_area:
            _reset_market_references(memory, scope)
            _set_dialogue_state(memory, {
                "action": "availability", "place": scope, "beds": bed, "budget_aed": cap,
                "availability": {"all_in": total, "timing": timing},
                "source_question": question,
            }, replace=True)
    if metric == "asking_inventory" and decision.get("comparison"):
        supported = _cohort_turn(question, memory)
        if supported:
            limitation += "\n\n" + supported["fast_answer"]
        else:
            limitation += " Match asking ads and signed lease records by area, home type and observation dates. Keep their figures separate."
    result = _fast_answer(question, limitation)
    result["advice_kind"] = "market_evidence"
    result["evidence_limitation_metric"] = metric
    if single_area or displayed:
        result["resolved_market_area"] = scope
    return result


def _execute_reviewed_sales(question, memory, decision):
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.answers.turn_resolve import contextual_market_resolution, state_updates_from_resolution

    resolved = contextual_market_resolution(question, memory, decision) or {}
    projects = resolved.get("project_refs") or []
    named = resolved.get("project") or (projects[0].get("name") if len(projects) == 1 else None)
    if not (named or (resolved.get("subject") == "area" and resolved.get("place"))):
        return None
    if named and " by " in named.casefold():
        from app.retrieval.propai_catalog import project_mention_candidates

        # A developer-qualified label may be longer than the catalog name.
        # Only shorten it when the retrieved developer supports the qualifier.
        matches = []
        for candidate in project_mention_candidates(named):
            prefix = candidate["name"].casefold() + " by "
            developer = str(candidate.get("developer") or "").casefold()
            if named.casefold().startswith(prefix) and named[len(prefix):].strip().casefold() in developer:
                matches.append(candidate)
        if len(matches) == 1:
            named = matches[0]["name"]
    updates = state_updates_from_resolution(resolved)
    updates["place"] = named or resolved["place"]
    if named:
        updates["catalog_place_level"] = None
    cap_operator = next((constraint.get("operation") for constraint in decision.get("constraints", [])
                         if constraint.get("field") == "budget_aed"
                         and constraint.get("operation") in {"lt", "lte"}), None)
    if cap_operator is None and decision.get("task_relation") == "continue" and decision.get("budget_aed") is None:
        updates["strict_budget"] = memory.get_dialogue_state().get("strict_budget", False)
    else:
        updates["strict_budget"] = cap_operator == "lt" or has_exclusive_price_cap(question)
    _set_dialogue_state(memory, updates, replace=True)
    return _execute_sales_from_state(question, memory)


def _execute_contextual_market(question, memory, decision):
    """Execute a validated scope change without reclassifying the user's wording."""
    from app.answers.area_comparison import areas_in
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.retrieval.propai_catalog import exact_catalog_area, known_dubai_label

    state = memory.get_dialogue_state()
    prior = state.get("action")
    if decision["route"] == "project_browse" and prior == "affordability" and decision.get("scope") == "continue":
        return _all_in_budget_turn(question, memory, {**decision, "route": "all_in_search"})
    fresh_area_sales = decision["route"] == "area_sales" and bool(decision.get("place"))
    explain_edit = (
        decision.get("requested_action") in {"search", "project_browse", "all_in_search"}
        and decision.get("task_relation") in {"continue", "switch"}
        and ("recall" in (decision.get("secondary_actions") or []) or _CONSTRAINT_ASK.search(question))
        and bool(decision.get("place"))
    )
    if prior not in {"search", "sales_list"} and not (fresh_area_sales or explain_edit):
        return None
    action = "sales_list" if decision["route"] == "area_sales" else "search"
    place = decision.get("place")
    beds = decision.get("beds")
    constraints = {item["field"]: item for item in decision.get("constraints") or [] if item.get("field")}
    bedroom_edit = constraints.get("bedrooms", {})
    bedroom_op = bedroom_edit.get("operation")
    preference = bedroom_edit.get("value")
    preference = int(preference) if isinstance(preference, str) and preference.isdecimal() else None
    requested_beds = parse_bedrooms(question) if action == "sales_list" else []
    if len(requested_beds) == 1:
        beds = requested_beds[0]
    if beds is not None and (type(beds) is not int or not 0 <= beds <= 20):
        return _fast_answer(question, "Which bedroom count should I use?")

    level = state.get("catalog_place_level")
    if place:
        area = exact_catalog_area(place)
        literal = place.casefold() in question.casefold()
        if area and (literal or area[0].casefold() in {name.casefold() for name in areas_in(question)}):
            place, level = area
        elif literal and (known := known_dubai_label(place)):
            place, level = known, None
        elif action == "sales_list" and area and state.get("catalog_place_level") and (
            area[0].casefold() == str(state.get("place") or "").casefold()
            and area[1] == state["catalog_place_level"]
        ):
            place, level = area
        else:
            if action == "sales_list":
                _set_dialogue_state(memory, {
                    "action": "clarify", "pending_action": "sales_list",
                    "source_question": question, "beds": beds, "limit": decision.get("record_limit"),
                    "budget_aed": decision.get("budget_aed"), "strict_budget": has_exclusive_price_cap(question),
                }, replace=True)
                return _fast_answer(question, "Which Dubai area or project should I use for the recorded sales?")
            return _fast_answer(question, "Which Dubai area should I use for this request?")
    else:
        place = state.get("place")
    if not place:
        return None

    continues = prior == action and decision.get("scope") == "continue"
    if continues and place == state.get("place") and beds is None and decision.get("ready") is None and decision.get("budget_aed") is None:
        return None
    updates = {**(state if continues else {}), "action": action, "place": place,
               "catalog_place_level": level, "offset": 0, "exclude_names": [], "last_result": None}
    if beds is not None:
        updates["beds"] = beds
    if action == "sales_list":
        count = decision.get("record_limit")
        if type(count) is int and 1 <= count <= 15:
            updates["limit"] = count
        maximum = decision.get("budget_aed")
        if type(maximum) is int and maximum > 0 and maximum == parse_budget_aed(question):
            updates["budget_aed"] = maximum
            updates["strict_budget"] = has_exclusive_price_cap(question)
        if type(decision.get("year")) is int and 1900 <= decision["year"] <= 2100:
            updates["year"] = decision["year"]
            month = decision.get("month")
            updates["month"] = month if type(month) is int and 1 <= month <= 12 else None
        elif type(decision.get("months")) is int and 1 <= decision["months"] <= 60:
            updates.update(year=None, month=None, sales_window={"months": decision["months"]})
    if action == "search":
        if type(decision.get("ready")) is bool:
            updates["ready_only"] = decision["ready"]
        if type(decision.get("budget_aed")) is int and decision["budget_aed"] > 0:
            updates["budget_aed"] = decision["budget_aed"]
        if bedroom_op in {"prefer", "clear", "remove"}:
            updates["beds"] = None
            updates["preferred_beds"] = preference if bedroom_op == "prefer" else None
        elif beds is not None:
            updates["preferred_beds"] = None
        preferences = dict(updates.get("search_preferences") or {})
        for field in ("budget_aed", "ready", "property_type", "developer"):
            instruction = constraints.get(field, {})
            if instruction.get("operation") == "prefer":
                preferences[field] = instruction.get("value")
            elif instruction.get("operation") in {"set", "clear", "remove", "lt", "lte", "gt", "gte"}:
                preferences.pop(field, None)
        if "budget_aed" in preferences:
            updates["budget_aed"] = None
        if "ready" in preferences:
            updates["ready_only"] = False
        updates["search_preferences"] = preferences
    constraint_note = None
    if action == "search" and explain_edit:
        previous = state.get("source_question") or getattr(memory, "last_user_question", None) or ""
        updated_types = _browse_home_types(question)
        previous_types = _browse_home_types(previous) or [state.get("search_property_type")]
        previous_beds = parse_bedrooms(previous)
        current_beds = parse_bedrooms(question)
        type_changed = bool(updated_types and not set(updated_types).issubset(previous_types))
        if type_changed and not current_beds and bedroom_op not in {"keep", "prefer"}:
            updates["beds"] = None
        elif bedroom_op not in {"prefer", "clear", "remove"} and not current_beds and len(previous_beds) == 1:
            updates["beds"] = previous_beds[0]
        if bedroom_op not in {"prefer", "clear", "remove"} and len(current_beds) == 1:
            updates["beds"] = current_beds[0]
        updates["source_question"] = question
        updates["strict_budget"] = has_exclusive_price_cap(question)
        kept = []
        previous_ready = (state.get("ready_only") or _READY_ONLY_ASK.search(previous)
                          or re.search(r"\bcompleted\s+(?:studio|flat|apartment|home|unit|property|villa|townhouse)\b",
                                       previous, re.I))
        if updates.get("ready_only") and previous_ready:
            kept.append("ready status, which applies to the new home type")
        if previous_beds and updates.get("beds") in previous_beds:
            kept.append("the previous bedroom count, which still applies")
        if re.search(r"\b(?:proof|evidence|source)\b|\bverify\b.{0,90}\bbefore\b", previous, re.I):
            kept.append("the requirement to verify evidence before quoting a price")
        constraint_note = ("**Carried forward:** " + "; ".join(kept) + "." if kept else
                           "The new location, property type and price limit come from your latest request.")
        if bedroom_op == "prefer" and preference is not None:
            constraint_note += f" {_bed_label(preference).capitalize()} is a preference. I kept other bedroom counts eligible."
        elif previous_beds and updates.get("beds") is None:
            constraint_note += " I left the bedroom count open because you changed the property type without specifying bedrooms."
    if prior != action or place != state.get("place"):
        _reset_market_references(memory, place)
    memory.pending_place_choice = None
    if not continues:
        updates["source_question"] = question
    _set_dialogue_state(memory, updates, replace=True)
    if action == "sales_list":
        return _execute_sales_from_state(question, memory)
    turn = _execute_search_from_state(
        question, memory, **({"constraint_note": constraint_note} if constraint_note else {}),
    )
    if turn is None:
        turn = _fast_answer(question, f"I couldn’t complete the project lookup for **{place}**. "
                            "Current availability and the result count are unverified.")
        turn["timing_ms"] = {"evidence_lookup_error": True}
        if constraint_note:
            turn["fast_answer"] += f"\n\n{constraint_note}"
    if constraint_note:
        turn["search_edit_explained"] = True
        turn["covered_evidence_family"] = "search_edit"
        turn["search_edit_note"] = constraint_note
        turn["search_edit_scope"] = _applied_filters({
            "ready_only": updates.get("ready_only"),
            "property_types": [] if "property_type" in updates.get("search_preferences", {}) else _browse_home_types(question),
            "max_price": updates.get("budget_aed"),
            "exclusive_max_price": updates.get("strict_budget"),
        }, updates.get("beds"), place)
    return turn


def _store_analytical_result(memory, question, context):
    """Commit a verified pair and its cohort separately from one-area searches."""
    scope = context["scope"]
    _reset_market_references(memory, None)
    _set_dialogue_state(memory, {
        "action": "area_comparison", "goal": "compare", "source_question": question,
        "beds": scope.get("bedrooms"), "sale_property_type": scope.get("property_type"),
        "year": scope.get("year"), "month": scope.get("month"),
        "sales_window": {"months": scope["months"]} if scope.get("months") else None,
        "budget_aed": scope.get("max_price"), "strict_budget": scope.get("exclusive_max_price", False),
        "sales_scope": scope.get("sales_scope"), "analysis_context": context,
        "displayed_sales": None,
    }, replace=True)


def _analytical_reply(question, answer, *, chart=None, verified=False):
    turn = _fast_answer(question, answer)
    turn["retrieval_result"]["_analytical_result"] = True
    turn["advice_kind"] = "contextual_analysis"
    turn["action_status"] = "verified" if verified else "unverified"
    if chart:
        turn["structured_summary"]["chart"] = chart
    return turn


def _analytical_chart_turn(question, context, *, metric=None):
    from app.answers.analytical_context import analysis_chart, NET_METRICS

    if not metric:
        if re.search(r"\b(?:net(?: rental| operating)? income|net yield|after expenses)\b", question, re.I):
            metric = "net_income"
        elif re.search(r"\b(?:sales count|number of sales|transaction count|sales volume)\b", question, re.I):
            metric = "sale_count"
        elif re.search(r"\b(?:median sale price|selling price|sale prices?)\b", question, re.I):
            metric = "median_sale_price"
    if context.get("latest_kind") == "sales" and metric in {"count", "recorded_sales_count", "transaction_volume"}:
        metric = "sale_count"
    chart = analysis_chart(context, metric)
    if chart is None:
        if metric in NET_METRICS or context.get("latest_kind") == "net_income":
            answer = ("I do not have verified net-income figures for these communities. "
                      "A chart of net income needs the annual owner costs and vacancy losses for each unit. "
                      "I won’t substitute earlier sale prices for net income.")
        else:
            answer = "I don’t have two comparable verified values for that chart. Please specify the measure to chart."
        return _analytical_reply(question, answer)
    record_evidence("analytical_chart", {"context": context, "chart": chart})
    answer = f"Here is the comparison of **{chart['title'].lower()}** for the same communities. {chart['caption']}"
    if not metric and context.get("latest_kind") == "sales":
        answer += " Transaction counts are a different unit; ask for a sales-count chart to see those separately."
    return _analytical_reply(question, answer, chart=chart, verified=True)


async def _contextual_analysis_turn(question, components, decision):
    """Execute an aggregate comparison or its immediate financial/chart continuation.

    Use verified catalog areas and one shared filter set. Never send an understood
    comparison to a one-area transaction-list handler.
    """
    from app.answers.analytical_context import (
        NET_METRICS, REFERENCE, active_analysis, wants_scoped_comparison,
        scope_from_state, edited_scope, sales_comparison_rows, render_sales_comparison,
        make_analysis, scope_label, is_explicit_area_sales_comparison, explain_sales_comparison, is_saved_sales_filter_edit,
    )
    from app.answers.area_comparison import areas_in
    from app.retrieval.propai_catalog import exact_catalog_area, known_dubai_label, latest_sales

    memory = components.get("conversation_memory")
    if not hasattr(memory, "get_dialogue_state"):
        return None
    state = memory.get_dialogue_state()
    decision = decision or {}
    action, metric = decision.get("requested_action"), decision.get("requested_metric")
    prior = active_analysis(state)
    # Some plans express a comparison as its aggregate operation. Keep the
    # full target set before a single-area handler can consume the first name.
    if (action in {"sales_stat", "sales_count", "registered_rents", "rent_stat"}
            and decision.get("subject") == "area" and decision.get("information_source") == "market"
            and not decision.get("project") and not decision.get("actions") and not decision.get("secondary_actions")):
        targets = {e["name"].strip().casefold() for e in decision.get("entities") or ()
                   if e.get("kind") == "area" and e.get("role") in {"target", "reference"} and e.get("name")}
        same_group = (prior and decision.get("task_relation") in {"continue", "switch"}
                      and targets == {area["name"].strip().casefold() for area in prior["areas"]})
        if len(targets) > 1 and (decision.get("comparison") or same_group):
            action = "area_comparison"
            decision = {**decision, "requested_action": action}
    if (action == "area_comparison" and prior and decision.get("task_relation") in {"continue", "switch"}
            and decision.get("home_type") == "any"
            and not any(edit.get("field") == "property_type" and edit.get("operation") != "keep"
                        for edit in decision.get("constraints") or ())):
        decision = {**decision, "home_type": prior["scope"].get("property_type")}
    comparison_review = action == "area_comparison" and (
        metric == "explain_comparison" and decision.get("information_source") in {"conversation", "both"}
        or prior and prior.get("market_measures") and decision.get("task_relation") == "review"
        and decision.get("information_source") in {"conversation", "both"}
        and metric in {None, prior.get("market_metric")}
    )
    if comparison_review:
        if not (prior and prior.get("status") == "verified"
                and (prior.get("latest_kind") == "sales" and prior.get("sales_rows") or prior.get("market_measures"))
                and decision.get("task_relation") in {"review", "continue"}):
            return _analytical_reply(question, "I don’t have a verified market comparison to explain. Which communities would you like me to compare?")
        if decision.get("actions") or decision.get("secondary_actions"):
            return None
        try:
            changed = edited_scope(prior["scope"], decision) != prior["scope"]
        except (ValueError, TypeError, KeyError):
            changed = True
        def area_label(name):
            return (known_dubai_label(name) or name).casefold()

        known = {area_label(row["name"]) for row in prior["areas"]}
        new_area = any(row.get("kind") == "area" and area_label(row.get("name") or "") not in known
                       for row in decision.get("entities") or [])
        if changed or new_area or decision.get("project") or decision.get("developer"):
            return _analytical_reply(question, "The new filters or subjects need a fresh comparison before I can explain the results.")
        if prior.get("market_measures"):
            from app.answers.analytical_context import area_comparison_evidence, render_area_market_comparison

            record_evidence("area_market_comparison", area_comparison_evidence(prior))
            turn = _analytical_reply(question, render_area_market_comparison(prior, explanation=True), verified=True)
            turn["comparison_has_internal_evidence"] = True
            return turn
        record_evidence("contextual_sales_comparison", prior)
        return _analytical_reply(question, explain_sales_comparison(prior), verified=True)
    if prior and action == "chart":
        # A new place or changed filter needs fresh evidence rather than cached figures.
        try:
            from app.answers.plan_scope import comparison_date_decision
            chart_decision = comparison_date_decision(question, decision, state)
            changed = edited_scope(prior["scope"], chart_decision) != prior["scope"]
        except (ValueError, TypeError, KeyError):
            changed = True
        named = await asyncio.to_thread(areas_in, question)
        pair = {row["name"].casefold() for row in prior["areas"]}
        if decision.get("project") or changed or (named and {a.casefold() for a in named} != pair):
            return _analytical_reply(question, "The requested chart changes the previous scope. Please compare the updated filters first.")
        return _analytical_chart_turn(question, prior, metric=metric)
    if prior and metric in NET_METRICS and action in {"area_comparison", "market_evidence", "area_market", "recommend"}:
        if decision.get("secondary_actions") or decision.get("actions") or decision.get("information_source") in {"conversation", "both", "none"}:
            return None
        named = await asyncio.to_thread(areas_in, question)
        known = {row["name"].casefold() for row in prior["areas"]}
        # A genuinely new geography must be resolved by the normal path.
        if any(name.casefold() not in known for name in named):
            return None
        if not (decision.get("task_relation") in {"continue", "switch"} or action == "area_comparison" or REFERENCE.search(question)):
            return None
        areas = [(row["name"], row["level"]) for row in prior["areas"]]
        context = {**prior, "latest_kind": "net_income", "status": "unverified", "rental_rows": []}
        try:
            scope = edited_scope(prior["scope"], decision)
        except (ValueError, TypeError, KeyError) as exc:
            _store_analytical_result(memory, question, context)
            return _analytical_reply(question, f"For **{areas[0][0]}** and **{areas[1][0]}**: {exc}")
        context["scope"] = scope
        # Only reuse sale aggregates if their filters still match exactly.
        if scope != prior["scope"]:
            context["sales_rows"] = []
        beds = scope.get("bedrooms")
        if beds is None or scope.get("property_type") != "apartment":
            _store_analytical_result(memory, question, context)
            return _analytical_reply(question, f"For **{areas[0][0]}** and **{areas[1][0]}**, I need the apartment bedroom count to compare registered annual rents. Actual net income also requires verified annual owner costs and vacancy.")
        dates = scope.get("sales_scope") or {}
        from datetime import date
        start = end = None
        if dates.get("date_from") and dates.get("date_to"):
            start, end = date.fromisoformat(str(dates["date_from"])), date.fromisoformat(str(dates["date_to"]))
        elif scope.get("year"):
            y, m = scope["year"], scope.get("month")
            start = date(y, m or 1, 1)
            end = date(y + (m in {None, 12}), 1 if m in {None, 12} else m + 1, 1)
        months = scope.get("months")
        if not (start and end) and not months:
            _store_analytical_result(memory, question, context)
            return _analytical_reply(question, "Which rental-record period should I compare for these two communities?")
        try:
            # This existing query provides same-bedroom registered annual rent.
            # It uses completed-flat sale matches if a price cap applies.
            cap = scope.get("max_price")
            high = cap - 0.01 if cap and scope.get("exclusive_max_price") else cap
            data = await asyncio.to_thread(_unit_market_rows, areas, beds, None, high, months or 12, start, end)
            if len(data) != 2:
                raise ValueError("Missing comparable rental rows")
            rows = [{"area": a[0], "lease_count": int(r.get("leases") or 0),
                     "median_annual_rent": float(r["median_rent"]) if r.get("median_rent") is not None else None}
                    for a, r in zip(areas, data)]
        except Exception:
            logging.getLogger("acot.chat").exception("Contextual rental comparison unavailable")
            _store_analytical_result(memory, question, context)
            turn = _analytical_reply(question, f"I couldn’t verify comparable annual rents for {areas[0][0]} and {areas[1][0]}. I cannot establish net income without those records and owner costs.")
            turn["timing_ms"] = {"evidence_lookup_error": True}
            return turn
        context["rental_rows"] = rows
        context["status"] = "gross_rent_only"
        _store_analytical_result(memory, question, context)
        record_evidence("contextual_rent_comparison", {"scope": scope, "rows": rows,
                        "basis": "registered annual leases, same bedroom count; price cap matched to projects with completed-flat sales if supplied", "net_income_verified": False})
        lead = "The available registered leases do not establish a comparable gross-rent lead."
        limits = ["Calculating actual net income requires unit-specific costs."]
        lines = [f"Rental scope: {scope_label(scope, rental=True)}.", "",
                 "| Community | Registered leases | Median annual rent (gross) |", "|---|---:|---:|"]
        for row in rows:
            rent = row["median_annual_rent"]
            lines.append(f"| {row['area']} | {row['lease_count']:,} | {f'**AED {rent:,.0f}**' if rent is not None else 'Unavailable'} |")
        if all(r["median_annual_rent"] is not None for r in rows):
            winner, other = sorted(rows, key=lambda r: r["median_annual_rent"], reverse=True)
            gap = winner["median_annual_rent"] - other["median_annual_rent"]
            if gap > 0:
                lead = f"**{winner['area']}** had a higher median gross annual rent by **AED {gap:,.0f}**."
                limits.append(f"With full rent collection, that lead reverses if annual owner costs exceed {other['area']}'s by more than that amount. If a unit is vacant for part of the year, compare the rent actually collected.")
            else:
                lead = "The two communities had the same median gross annual rent."
                limits.append("Lower vacancy and owner costs would decide the net-income ranking.")
        lines = [lead, "", *lines, "", *(f"- {limit}" for limit in limits)]
        if cap:
            lines += ["", "With the price cap, leases are matched to projects with qualifying completed-flat sales, not individual units."]
        else:
            lines += ["", "These are bedroom-matched area rent indicators, not a matched purchase-price or building-level cohort."]
        if dates.get("status") or dates.get("repeat_sales"):
            lines += ["", "Registered leases are area-level rental indicators; they do not independently confirm the previous sale-status or repeat-sale filter for each rented unit."]
        lines += ["", "Net annual income = collected rent minus service charges, owner-paid cooling, management, maintenance and other owner expenses. Share the costs and expected vacancy for each unit to calculate net income."]
        if metric == "net_yield":
            lines.append("Net yield also requires each property's verified purchase cost.")
        return _analytical_reply(question, "\n".join(lines))
    from app.answers.analytical_context import area_market_measures

    market_measures = area_market_measures(decision, prior)
    if market_measures:
        return await _community_market_comparison(question, memory, decision, prior, market_measures)
    explicit = is_explicit_area_sales_comparison(decision)
    if prior and decision.get("task_relation") == "continue" and decision.get("areas_add"):
        def canonical_label(name):
            return (known_dubai_label(name) or name).casefold()

        active = {canonical_label(row["name"]) for row in prior["areas"]}
        if {canonical_label(name) for name in decision["areas_add"]} <= active:
            decision = {**decision, "areas_add": []}
    saved_edit = is_saved_sales_filter_edit(decision, prior)
    if not (explicit or saved_edit or wants_scoped_comparison(question, state, decision)):
        return None
    from app.answers.plan_scope import comparison_names, resolve_sales_comparison_area
    from app.retrieval import propai_catalog as _catalog
    aliases = getattr(_catalog, "_REGISTERED_SALE_MASTERS", {})
    named = comparison_names(question, decision, await asyncio.to_thread(areas_in, question), aliases)
    if not saved_edit:
        named = _with_conversation_targets(named, memory, decision, lambda name: known_dubai_label(name) or name)
    if saved_edit:
        scopes = [(row["name"], row["level"]) for row in prior["areas"]]
        def canonical_area(name):
            return (known_dubai_label(name) or name).casefold()

        known = {canonical_area(name) for name, _ in scopes}
        if named and {canonical_area(name) for name in named} != known:
            return None
        targets = [item.get("name") for item in decision.get("entities") or ()
                   if item.get("kind") == "area" and item.get("name")]
        if decision.get("place"):
            targets.append(decision["place"])
        if any(canonical_area(name) not in known for name in targets):
            return None
        requested = [name for name, _ in scopes]
    else:
        # Only carry forward the verified previous area, not the previous operation.
        requested = list(dict.fromkeys([state["place"], *named])) if not explicit and len(named) == 1 else named
    if explicit and len(requested) < 2:
        return None
    if not (explicit or saved_edit) and len(requested) != 2:
        if not named:
            return _fast_answer(question, f"Which other community should I compare with {state['place']} using the same sales filters?")
        return _fast_answer(question, "Please specify two distinct communities for the same-filter comparison.")
    if not saved_edit:
        scopes = await asyncio.gather(*(asyncio.to_thread(resolve_sales_comparison_area, name, exact_catalog_area, aliases) for name in requested))
    if any(scope is None for scope in scopes):
        return _fast_answer(question, "I couldn’t verify distinct community labels for this comparison.")
    if explicit:
        scopes = list(dict.fromkeys(scopes))
    if len(scopes) < 2 or len(set(scopes)) != len(scopes):
        return _fast_answer(question, "I couldn’t verify distinct community labels for this comparison.")
    try:
        from app.answers.plan_scope import comparison_date_decision
        base_state = {} if explicit else state
        base_scope = prior["scope"] if saved_edit else scope_from_state(base_state)
        scope = edited_scope(base_scope, comparison_date_decision(question, decision, base_state))
        if explicit and not (scope.get("year") or scope.get("months") or scope["sales_scope"].get("date_from")):
            scope["months"] = 12
    except (ValueError, TypeError, KeyError) as exc:
        return _fast_answer(question, str(exc))
    # Clear stale evidence even if a new comparison fails; keep its intended pair.
    context = make_analysis(scopes, scope, [], status="unverified")
    period = decision.get("sales_group_by")
    try:
        rows = await asyncio.to_thread(sales_comparison_rows, scopes, scope, latest_sales, period=period)
    except Exception:
        logging.getLogger("acot.chat").exception("Same-cohort sales comparison unavailable")
        _store_analytical_result(memory, question, context)
        turn = _analytical_reply(question, "I couldn’t load comparable sale figures for the requested communities. A sample of recent transactions would not answer this comparison.")
        turn["timing_ms"] = {"evidence_lookup_error": True}
        return turn
    context = make_analysis(scopes, scope, rows)
    _store_analytical_result(memory, question, context)
    record_evidence("contextual_sales_comparison", context)
    if period:
        from app.answers.analytical_context import comparison_bounds
        from app.answers.turn_resolve import market_today
        from app.retrieval.dld_query import _timeline_table, _SERIES_CAP

        start, end = comparison_bounds(scope, market_today())
        from datetime import date, timedelta
        last = min(market_today(), date.fromisoformat(end) - timedelta(days=1))
        series = [{period: stamp, "place": row["area"], **values}
                  for row in rows for stamp, values in row["periods"].items()]
        if len(series) > _SERIES_CAP:
            return _analytical_reply(question, "Please choose fewer communities or a shorter comparison period.")
        answer = (f"**Registered sales and median prices** from {start} to {last} (DLD).\n\n"
                  f"Filters: {scope_label(scope)}. Only dates inside this window are included.")
        if series:
            answer += "\n\n" + _timeline_table(series, period, "place")
        for row in rows:
            if not row["periods"]:
                answer += f"\n\nNo matching sales were recorded for **{row['area']}**."
    else:
        answer = render_sales_comparison(rows, scope, include_source=not saved_edit)
    for name in requested:
        if registered := aliases.get(name.casefold()):
            answer += f"\n\n{name} uses the recorded sales master label {registered}."
    turn = _analytical_reply(question, answer, verified=True)
    # Only attest the scoped comparison, not additional independent requests.
    # _with_requirement_coverage can match its grounded request quote.
    if not decision.get("secondary_actions") and not decision.get("actions"):
        turn["requested_action_coverage"] = [{"request": question, "action": "area_comparison", "status": "verified", "exact_quote_only": True}]
    return turn


_SHOWN_CARD_ATTRIBUTES = frozenset({"developer", "price", "handover", "bedrooms", "amenities", "status", "size"})


def _planner_targets_in_conversation(memory, decision, kind):
    """Planner target names of one kind that this conversation's recent turns actually contain."""
    try:
        recent = json.dumps((memory.context() or {}).get("recent_turns") or [], default=str).casefold()
    except Exception:
        return []
    recent = " ".join(recent.split())
    return [item["name"] for item in decision.get("entities") or ()
            if item.get("kind") == kind and item.get("role") in {"target", "replace"}
            and isinstance(item.get("name"), str) and item["name"].strip()
            and re.search(r"(?<!\w)" + re.escape(" ".join(item["name"].casefold().split())) + r"(?!\w)", recent)]


def _with_conversation_targets(names, memory, decision, canonical):
    """A comparison follow-up ("which one is cheaper?") names nothing: add the planner's resolved area targets
    that this conversation named, so the user is not asked again for names already given."""
    names = list(names or [])
    if len(names) >= 2 or decision.get("task_relation") not in {"continue", "switch"}:
        return names
    seen = {str(canonical(name)).casefold() for name in names}
    for name in _planner_targets_in_conversation(memory, decision, "area"):
        label = canonical(name)
        if str(label).casefold() not in seen:
            names.append(label)
            seen.add(str(label).casefold())
    return names


async def _community_market_comparison(question, memory, decision, prior, measures):
    """Use the existing analytical scope for matching sales and registered leases."""
    from app.answers.analytical_context import (
        area_comparison_evidence, area_median_yields, comparison_bounds, edited_scope, make_analysis,
        render_area_market_comparison, scope_from_state,
    )
    from app.answers.area_comparison import areas_in
    from app.answers.plan_scope import comparison_date_decision, comparison_names, resolve_sales_comparison_area
    from app.answers.turn_resolve import market_today
    from app.retrieval import propai_catalog as catalog

    aliases = catalog._REGISTERED_SALE_MASTERS
    names = comparison_names(question, decision, await asyncio.to_thread(areas_in, question), aliases)
    names = list({catalog.canonical_area_name(name).casefold(): catalog.canonical_area_name(name) for name in names}.values())
    carry = bool(prior and decision.get("task_relation") in {"continue", "switch"})
    if carry and not names:
        names = [row["name"] for row in prior["areas"]]
    names = _with_conversation_targets(names, memory, decision, catalog.canonical_area_name)
    if len(names) < 2:
        return _analytical_reply(question, "Which communities should I compare using the same market filters?")
    scopes = await asyncio.gather(*(asyncio.to_thread(resolve_sales_comparison_area, name, catalog.exact_catalog_area, aliases)
                                    for name in names))
    scopes = list(dict.fromkeys(scopes))
    if None in scopes or len(scopes) < 2:
        return _analytical_reply(question, "Please confirm the distinct community names so I can compare their own records.")
    previous = prior["scope"] if carry else scope_from_state({})
    try:
        scope = edited_scope(previous, comparison_date_decision(question, decision, previous))
        if not (scope.get("year") or scope.get("months") or scope["sales_scope"].get("date_from")):
            scope["months"] = 12
        if "yield" in measures and not scope.get("property_type"):
            scope["property_type"] = "apartment"
        start, end = comparison_bounds(scope, market_today())
    except (ValueError, TypeError, KeyError) as exc:
        return _analytical_reply(question, str(exc))
    home, beds = scope["property_type"], scope["bedrooms"]
    sale_scope = {**scope["sales_scope"], "date_from": start, "date_to": end}
    if home == "townhouse":
        sale_scope["townhouse_catalog_scope"] = True

    async def sales_for(name, level):
        stats = ("mean",) if "mean" in measures else ()
        row = await asyncio.to_thread(catalog.latest_sales, place=name, catalog_place_level=level, bedrooms=beds,
                                     property_type=home, max_price=scope["max_price"], exclusive_max_price=scope["exclusive_max_price"],
                                     sales_scope=sale_scope, statistic="median", statistics=stats)
        return {"area": name, "level": level, "sales_count": row["count"], "median_sale_price": row.get("value"),
                "mean_sale_price": (row.get("statistics") or {}).get("mean"), "latest_sale": row.get("last_sale")}

    async def leases_for(name, level):
        lease_target = await asyncio.to_thread(catalog.exact_catalog_area, name) if name.casefold() in aliases else (name, level)
        row = (await asyncio.to_thread(catalog.area_lease_comparison, *lease_target, bedrooms=beds, property_type=home,
                                       date_from=start, date_to=end)) if lease_target == (name, level) else {}
        return {"area": name, "lease_count": row.get("count"), "median_annual_rent": row.get("median"),
                "latest_lease": row.get("latest")}

    async def yield_for(name, level):
        parts, values = catalog._cohort_sales_scope({}, name, catalog_place_level=level)
        return await asyncio.to_thread(_matched_yield_evidence, " and ".join(parts), values, start, end, beds, property_type=home)

    jobs = [("leases", name, leases_for(name, level)) for name, level in scopes]
    if "sales" in measures:
        jobs += [("sales", name, sales_for(name, level)) for name, level in scopes]
    if ("yield" in measures and not scope["max_price"] and not sale_scope.get("repeat_sales")
            and sale_scope.get("status") in {None, "Existing"}):
        jobs += [("yield", name, yield_for(name, level)) for name, level in scopes if name.casefold() not in aliases]
    results = {"sales": {}, "leases": {}, "yield": {}}
    for (source, name, _), value in zip(jobs, await asyncio.gather(*(job for _, _, job in jobs), return_exceptions=True)):
        if isinstance(value, Exception):
            logging.getLogger("acot.chat").warning("Community comparison %s lookup failed for %s: %s", source, name, type(value).__name__)
        else:
            results[source][name] = value
    rows = list(results["sales"].values())
    rents = list(results["leases"].values())
    found = any(row.get("sales_count") for row in rows) or any(row.get("lease_count") for row in rents)
    context = make_analysis(scopes, scope, rows, kind="market", status="verified" if found else "unverified", rental_rows=rents)
    context.update(market_measures=sorted(measures), market_metric=decision.get("requested_metric"),
                   yield_rows=results["yield"], date_from=start, date_to=end)
    if "yield" in measures:
        context["yield_method"] = {
            "sale_status": "Existing (ready homes)", "lease_period_months": [11, 13], "lease_units": 1,
            "matched_by": ["exact project key", "bedroom count", "property type"],
            "minimum_per_group": {"sales": 3, "leases": 3},
            "calculation": "100 × median annual registered rent / median recorded sale price in each matched group",
            "reported_statistic": "median of group yields", "owner_costs_or_vacancy_deducted": False,
        }
    if home == "townhouse":
        context["townhouse_basis"] = ("Explicitly typed townhouse records, plus Villa-labelled records linked by exact project key "
                                      "to a catalog development explicitly designated as townhouses. Coverage is limited to identifiable records.")
        if (not all((results["yield"].get(name) or {}).get("yield") is not None for name, _ in scopes)
                and len(results["sales"]) == len(scopes) and not scope["max_price"]
                and not (sale_scope.get("status") or sale_scope.get("repeat_sales"))
                and (proxy := area_median_yields(results["sales"], results["leases"]))):
            context["matched_yield_rows"] = context["yield_rows"]
            context["yield_rows"] = proxy
            context["yield_method"] = {
                "calculation": "100 × median registered annual rent / median recorded sale price",
                "reported_statistic": "ratio of area medians",
                "same_filters": ["community", "property type", "bedrooms", "period"],
                "same_individual_homes": False, "owner_costs_or_vacancy_deducted": False,
            }
    _store_analytical_result(memory, question, context)
    record_evidence("area_market_comparison", area_comparison_evidence(context))
    turn = _analytical_reply(question, render_area_market_comparison(context), verified=found)
    turn["comparison_has_internal_evidence"] = bool(found)
    return turn


def _project_bedroom_comparison_reply(question, projects, keys, groups, bedrooms, home, start, end, *,
                                      sales, leases, income, gross_yield, metric, measures, sale_status=None):
    from datetime import date, timedelta
    from app.answers.analytical_context import _sale_amount

    labels = ["Project", "Bedrooms"]
    if sales:
        labels += ["Median recorded sale", "Recorded sales"]
        if "mean_sale_price" in measures:
            labels.append("Average recorded sale")
        if measures & {"latest_sale_date", "latest_sale_record", "latest_recorded_sale", "latest_transaction_date"}:
            labels.append("Latest sale")
    if leases:
        labels += ["Median annual registered rent", "Registered leases"]
        if "latest_lease_date" in measures:
            labels.append("Latest lease start")
    if gross_yield:
        labels.append("Indicative gross yield")
    def money(value):
        return f"**{_sale_amount(value)}**" if value is not None else "Unavailable"

    def count(row):
        return f"{row.get('count', 0):,}" if row is not None else "Unverified"

    rows = [labels, ["---"] * len(labels)]
    for group in groups:
        sale, lease = group["sales"] or {}, group["leases"] or {}
        values = [group["project"].replace("|", "\\|"), _bed_label(group["bedrooms"])]
        if sales:
            values += [money(sale.get("value")), count(group["sales"])]
            if "mean_sale_price" in measures:
                values.append(money((sale.get("statistics") or {}).get("mean")))
            if "Latest sale" in labels:
                values.append(str(sale.get("last_sale") or "Unavailable"))
        if leases:
            values += [money(lease.get("median")), count(group["leases"])]
            if "latest_lease_date" in measures:
                values.append(str(lease.get("latest") or "Unavailable"))
        if gross_yield:
            value = group["gross_yield"]
            values.append(f"{value:.1f}%" if value is not None else "Unavailable")
        rows.append(values)
    found = any((group[source] or {}).get("count") for group in groups for source in ("sales", "leases"))
    period = f"{start} to {(date.fromisoformat(end) - timedelta(days=1)).isoformat()}"
    metrics = "recorded sales and registered annual rents" if sales and leases else "recorded sales" if sales else "registered annual rents"
    lead = f"Here are the {metrics} by bedroom count for {', '.join(row['name'] for row in projects)}."
    sale_label = f"{sale_status} sales, " if sales and sale_status else ""
    notes = [f"**Scope:** {home + ', ' if home else ''}{sale_label}{period}.",
             "Each row covers one bedroom category. Prices and rents are historical. Zero means no matching records for that row. Unverified means the scope or lookup could not be confirmed."]
    if income:
        notes.append("Net income also requires actual vacancy and owner costs. The recorded rents are before those costs.")
    if gross_yield:
        notes.append("Gross yield uses only groups with comparable ready-property sales and registered annual rents. It excludes vacancy and costs. Where there is insufficient matched evidence, no yield is shown.")
    if home == "townhouse":
        notes.append("Townhouse coverage includes explicitly typed records and villa-labelled records linked to projects designated as townhouses.")
    answer = "\n".join([lead, "", *("| " + " | ".join(row) + " |" for row in rows), "", *(f"- {note}" for note in notes)])
    turn = _fast_answer(question, answer, projects=projects, question_type="comparison")
    turn["structured_summary"]["comparison"] = True
    turn["shown_comparison"] = {"compared_count": len(projects), "recorded_sales_basis": sales and not leases}
    receipt = {"projects": [{**project, "verified_sale_key": key} for project, key in zip(projects, keys)],
               "bedrooms": None, "bedroom_groups": list(bedrooms), "home_type": home, "sale_status": sale_status,
               "date_from": start, "date_to": end, "sales": sales, "leases": leases,
               "metric": metric, "metrics": sorted(measures - {""})}
    turn["retrieval_result"]["_project_market_comparison"] = receipt
    turn["comparison_has_internal_evidence"] = bool(found)
    turn["action_status"] = "verified" if found else "unverified"
    record_evidence("scoped_project_market_comparison", {
        "scope": receipt, "end_date_exclusive": end, "bedroom_breakdown": groups,
        "sales_value_statistic": "median recorded sale price" if sales else None,
        "lease_value_statistic": "median registered annual rent" if leases else None,
    })
    return turn


def _referenced_project_rows(memory, decision, question, *, options=None):
    """Resolve a position or entity against the exact displayed result set."""
    from app.answers.plan_scope import project_page_reference, select_displayed_candidates

    active = _active_projects(memory)
    if options is None:
        page = decision.get("result_page") or project_page_reference(question)
        if page is not None:
            pages = (getattr(memory, "project_browse", None) or {}).get("pages") or []
            options = pages[page - 1] if type(page) is int and 1 <= page <= len(pages) else []
        else:
            turns = getattr(memory, "turns", None) or []
            previous = turns[-1] if turns else {}
            saved = (previous.get("project_market_comparison") or {}).get("projects") or previous.get("compared_projects")
            options = saved or active
    positions = decision.get("result_positions") or []
    if positions:
        if len(set(positions)) != len(positions) or not all(type(pos) is int and 1 <= pos <= len(options) for pos in positions):
            return []
        options = [options[pos - 1] for pos in positions]
    names, excluded = [], []
    for entity in decision.get("entities") or ():
        name, role = entity.get("name"), entity.get("role")
        if entity.get("kind") != "project" or not name:
            continue
        if role == "exclude":
            excluded.append(name)
        elif role in {"target", "replace", "reference"} and (not positions or name.casefold() in question.casefold()):
            names.append(name)
    if not names and not positions and decision.get("project"):
        names.append(decision["project"])
    selected = select_displayed_candidates(options, names, excluded)
    by_id = {row.get("key") or row.get("id"): row for row in active if row.get("key") or row.get("id")}
    return [{**by_id.get(row.get("key") or row.get("id"), {}), **row} for row in selected]


def _records_for_displayed_project(displayed, records):
    from app.retrieval.propai_catalog import _agent_id

    ids = {displayed.get(field) for field in ("id", "key", "location_key")} - {None, ""}
    if not ids:
        return records
    return [record for record in records if ids & {
        record.get("key"), record.get("catalog_key"), record.get("id"),
        _agent_id(record["catalog_key"]) if record.get("catalog_key") else None,
    }]


def _explicit_project_community(decision, question):
    project = str(decision.get("project") or "").casefold()
    places = [decision.get("place"), *(item.get("name") for item in decision.get("entities") or ()
                                      if item.get("kind") == "area" and item.get("role") in {"target", "replace", "reference"})]
    return next((place for place in places if place and place.casefold() != project
                 and place.casefold() in question.casefold()), None)


def _focused_project_reference(memory, decision, question):
    """Use the last verified project key for an implicit, singular project reference."""
    name = decision.get("project")
    if (decision.get("subject") != "named_project" or not name
            or decision.get("task_relation") not in {"continue", "switch", "review"}
            or decision.get("result_positions") or decision.get("result_page")
            or name.casefold() in question.casefold() or _explicit_project_community(decision, question)):
        return None
    turns = getattr(memory, "turns", None) or ()
    previous = turns[-1] if turns else {}
    identity = previous.get("project_identity")
    if not identity:
        scope = previous.get("sales_search_scope") or {}
        if scope.get("sale_project_key"):
            identity = {"name": scope.get("place"), "verified_sale_key": scope["sale_project_key"]}
        else:
            compared = (previous.get("project_market_comparison") or {}).get("projects") or ()
            if len(compared) == 1:
                identity = compared[0]
            elif len(compared) > 1:
                # A follow-up can name one member of the last comparison.
                matches = [row for row in compared if row["name"].casefold() == name.casefold()]
                if len(matches) == 1:
                    identity = matches[0]
    if (identity and (identity.get("name") or "").casefold() == name.casefold()
            and identity.get("verified_sale_key")):
        return identity
    return None


def _project_market_comparison_lead(projects, figures, field, label, *, currency):
    from app.answers.analytical_context import _sale_amount

    values = [row.get(field) for row in figures]
    if any(value is None for value in values):
        if all(value is None for value in values):
            return f"I couldn’t verify {label} for these projects under the selected filters."
        return f"There isn’t enough evidence to compare {label} across all these projects."
    highest = max(values)
    lowest = min(values)
    if highest == lowest:
        value = _sale_amount(highest) if currency else f"{highest:,}"
        return f"These projects had the same {label} (**{value}**)."
    leaders = " and ".join(project["name"] for project, value in zip(projects, values) if value == highest)
    others = " and ".join(project["name"] for project, value in zip(projects, values) if value == lowest)
    high = _sale_amount(highest) if currency else f"{highest:,}"
    low = _sale_amount(lowest) if currency else f"{lowest:,}"
    return f"**{leaders}** had the highest {label} (**{high}**). **{others}** had the lowest (**{low}**)."


def _recommendation_rental_followup(memory, decision, question):
    from app.answers.analytical_context import RENT_COMPARISON_FIELDS

    if (memory is None or not hasattr(memory, "get_dialogue_state")
            or decision.get("task_relation") not in {"continue", "switch", "review"}
            or decision.get("requested_action") not in {"project_comparison", "rent_stat", "registered_rents"}):
        return False
    state = memory.get_dialogue_state()
    if state.get("action") != "recommend" or not _active_projects(memory):
        return False
    measures = {decision.get("requested_metric"), *(decision.get("requested_metrics") or ())}
    sources = set(decision.get("evidence_sources") or ())
    current_area = str(state.get("place") or "").casefold()
    explicit_area = any(item.get("kind") == "area" and item.get("name")
                        and item["name"].casefold() != current_area
                        and item["name"].casefold() in question.casefold()
                        for item in decision.get("entities") or ())
    requested_place = decision.get("place")
    explicit_area |= bool(requested_place and requested_place.casefold() != current_area
                          and requested_place.casefold() in question.casefold())
    return (not explicit_area and (decision.get("subject") == "shown_projects" or not decision.get("project"))
            and (decision.get("requested_action") in {"rent_stat", "registered_rents"}
                 or bool(measures & RENT_COMPARISON_FIELDS) or "leases" in sources))


async def _scoped_project_market_comparison(question, memory, decision, *, pending=None, verified_project=None):
    from calendar import monthrange
    from datetime import date, timedelta

    from app.answers.plan_scope import date_scope, normalize_scope_slots, period_label
    from app.answers.analytical_context import RENT_COMPARISON_FIELDS, SALE_COMPARISON_FIELDS, _sale_amount, comparison_bedrooms
    from app.answers.sales_window import sales_window
    from app.answers.turn_resolve import market_today
    from app.retrieval.propai_catalog import (
        building_lease_comparison, comparison_building_candidates, exact_project_candidates, latest_sales, project_lease_comparison,
    )

    try:
        decision = normalize_scope_slots(decision, project_comparison=True)
    except ValueError:
        # A planner filter this path can't read (e.g. "equal price" as a budget): let the other comparison
        # handlers answer instead of failing the whole turn with "couldn't load the evidence".
        return None
    action = decision.get("requested_action")
    metric = decision.get("requested_metric") or ""
    measures = set(decision.get("requested_metrics") or ()) | {metric}
    sources = set(decision.get("evidence_sources") or ())
    gross_yield = bool(measures & {"gross_yield", "gross_rental_yield"})
    income = bool(measures & {"net_income", "net_rental_income", "rental_income", "rental_income_potential",
                              "net_yield", "net_operating_income"})
    leases = "leases" in sources or bool(measures & RENT_COMPARISON_FIELDS)
    newest = bool(measures & {"latest_sale_date", "latest_sale_record", "latest_recorded_sale", "latest_transaction_date"})
    leases = leases or gross_yield
    sales = "sales" in sources or action in {"sales_list", "sales_stat", "sales_count"} or newest or gross_yield or bool(measures & SALE_COMPARISON_FIELDS)
    history = getattr(memory, "turns", ())
    previous = history[-1] if history else {}
    saved = previous.get("project_market_comparison") or {}
    # Supporting sales or lease sources do not turn a displayed-project shortlist
    # into a market comparison. Keep that follow-up on the recommendation path
    # unless the request asks for comparison measures or continues a comparison.
    if action == "recommend":
        comparison_request = bool(measures & (
            RENT_COMPARISON_FIELDS | SALE_COMPARISON_FIELDS | {
                "gross_yield", "gross_rental_yield", "investment_performance", "investment_comparison",
                "latest_sale_date", "latest_sale_record", "latest_recorded_sale", "latest_transaction_date",
                "net_income", "net_rental_income", "rental_income", "rental_income_potential",
                "net_yield", "net_operating_income",
            }
        ))
        continuing_comparison = bool(saved) and decision.get("subject") in {"shown_projects", "named_project"} and (
            decision.get("task_relation") in {"continue", "switch", "review"} or decision.get("result_mode") == "reuse")
        if not comparison_request and not continuing_comparison:
            return None
    # A suitability question about the compared projects needs their financial
    # measures, not a fresh price-only comparison inferred from a source tag.
    if (action == "recommend" and decision.get("subject") == "shown_projects"
            and not income and not newest and not gross_yield):
        if (decision.get("purpose") == "investment" or decision.get("goal") == "invest") and (
                set(saved.get("metrics") or ()) & {"gross_yield", "gross_rental_yield"}
                and not decision.get("result_page") and not saved.get("bedroom_groups")
                and decision.get("task_relation") in {"continue", "switch", "review"}
                and not measures - {"", "investment_performance"}):
            gross_yield = sales = leases = True
            metric = "gross_yield"
            measures.update(saved["metrics"])
    ordinal_limit = _shown_compare_limit(question)
    subject = decision.get("subject")
    named = decision.get("project")
    explicit_projects = []
    if action == "project_comparison":
        from app.answers.project_facts import project_choice
        from app.retrieval.propai_catalog import canonical_area_name

        asked = question.casefold()
        names = sorted(
            (name for name in _information_project_names(decision) if name.casefold() in asked),
            key=lambda name: asked.index(name.casefold()),
        )
        if len(names) >= 2 and (sales or leases or income):
            async def find_candidates(name):
                rows = await asyncio.to_thread(exact_project_candidates, name)
                return rows or await asyncio.to_thread(comparison_building_candidates, name)

            matches = await asyncio.gather(*(find_candidates(name) for name in names))
            peer_places = [
                canonical_area_name(rows[0]["master_project"]).casefold() for rows in matches
                if len(rows) == 1 and rows[0].get("master_project")
            ]
            shared_place = (peer_places[0] if len(peer_places) >= 2 and len(set(peer_places)) == 1 else None)
            for name, rows in zip(names, matches):
                # A marketing label of the form "The X" may be registered as "X Tower".
                # Resolve only a unique exact registry name within the verified group location.
                article_name = re.fullmatch(r"the\s+([\w][\w -]*)", name.strip(), re.I)
                if not rows and shared_place and article_name:
                    normalized_name = article_name.group(1).strip()
                    candidates = await asyncio.to_thread(exact_project_candidates, f"{normalized_name} Tower")
                    scoped = [row for row in candidates if row.get("master_project") and
                              canonical_area_name(row["master_project"]).casefold() == shared_place]
                    if len(scoped) == 1:
                        rows = scoped
                chosen, _clarification, _ = project_choice(name, rows) if rows else (None, None, [])
                if not chosen or not chosen.get("key"):
                    explicit_projects.append({"name": name, "comparison_identity_unverified": True})
                    continue
                identity = (chosen["key"], chosen.get("building_name"))
                if identity in {(item.get("verified_sale_key"), item.get("verified_building_name")) for item in explicit_projects}:
                    turn = _fast_answer(question, "The supplied names match the same development. Which other project should I compare?")
                    turn.update(action_status="clarification", advice_kind="project_information_clarification")
                    return turn
                explicit_projects.append({**_verified_project_card(chosen), "name": name, "verified_sale_key": chosen["key"],
                                          "verified_building_name": chosen.get("building_name"),
                                          "registered_project_name": chosen["name"]})
            if not any(row.get("verified_sale_key") for row in explicit_projects):
                turn = _fast_answer(question, "Which exact developments should I use? I couldn’t verify the recorded-sales or lease identities for the names supplied.")
                turn.update(action_status="clarification", advice_kind="project_information_clarification")
                return turn
    reuse_comparison = (action == "project_comparison" and saved and not explicit_projects
                        and decision.get("task_relation") == "continue"
                        and (subject == "shown_projects" or decision.get("result_mode") == "reuse"))
    scope_edit = reuse_comparison and (not (sales or leases or income) or
                 not (set(decision.get("requested_metrics") or ()) - set(saved.get("metrics") or ()))
                 and metric in {"", saved.get("metric"), "sale_statistics"}
                 and (decision.get("months") or decision.get("year") or any(
                     item.get("field") in {"bedrooms", "property_type", "from_date", "to_date", "months", "year", "month"}
                     and item.get("operation") != "keep" for item in decision.get("constraints") or ())))
    if scope_edit:
        sales, leases = sales or saved.get("sales", False), leases or saved.get("leases", False)
        metric = metric or saved.get("metric", "")
        measures.update(saved.get("metrics") or ())
        gross_yield = bool(measures & {"gross_yield", "gross_rental_yield"})
    focus = verified_project or (None if pending else _focused_project_reference(memory, decision, question))
    if focus and action in {"sales_list", "sales_stat", "sales_count"} and not leases:
        return None  # The named sales executor keeps the verified key and its own filters.
    referenced_card = (subject == "named_project" and named and decision.get("task_relation") in {"continue", "switch"}
                       and not _explicit_project_community(decision, question)
                       and any(named.casefold() == row["name"].casefold() for row in _active_projects(memory)))
    if subject == "area" and action == "area_comparison":
        return None
    shown = (subject == "shown_projects" or bool(decision.get("result_positions")) or bool(decision.get("result_page"))
             or referenced_card)
    named_rent = (not explicit_projects and (focus is not None or not shown) and subject == "named_project"
                  and (leases or action in {"rent_stat", "registered_rents"}))
    named_options = []
    if named_rent:
        from app.answers.project_facts import project_choice

        name = decision.get("project") or getattr(memory, "active_entities", {}).get("project")
        if focus:
            named_options = [focus]
        else:
            matches = await asyncio.to_thread(exact_project_candidates, name) if name else []
            chosen, clarification, _ = await asyncio.to_thread(project_choice, question, matches) if matches else (None, None, [])
            if not chosen:
                turn = _fast_answer(question, clarification or "Which exact project should I use for the registered leases?")
                turn["action_status"] = "clarification"
                return turn
            named_options = [{**_verified_project_card(chosen), "verified_sale_key": chosen["key"]}]
        leases = True
    if not (shown or named_rent or explicit_projects or reuse_comparison) or action not in {"project_comparison", "area_comparison", "sales_list", "sales_stat", "sales_count",
                                  "rent_stat", "registered_rents", "recommend", "data_freshness", "market_evidence"}:
        return None
    scope_question = pending["question"] if pending else question
    period = sales_window(scope_question, default_recent=False)
    period.update({key: decision[key] for key in ("year", "month", "months") if decision.get(key)})
    if not (leases or income or newest or sales and (explicit_projects or reuse_comparison or period or ordinal_limit or action != "project_comparison"
                                                   or decision.get("beds") is not None or saved
                                                   and decision.get("result_mode") == "reuse")):
        return None
    options = named_options or (pending["options"] if pending else _active_projects(memory))
    if decision.get("result_page"):
        pages = (getattr(memory, "project_browse", None) or {}).get("pages") or []
        index = decision["result_page"] - 1
        options = pages[index] if 0 <= index < len(pages) else []
    explicit_positions = memory._extract_ordinal_pair(question) if shown and not ordinal_limit and hasattr(memory, "_extract_ordinal_pair") else None
    positions = explicit_positions or decision.get("result_positions") or []
    reuse = decision.get("result_mode") == "reuse" or decision.get("task_relation") in {"continue", "switch"}
    new_target = any(row.get("role") in {"target", "replace"} and row.get("name")
                     and row["name"].casefold() in question.casefold() for row in decision.get("entities") or ())
    if saved and reuse and not (pending or named_rent or new_target or decision.get("result_page")):
        options = saved["projects"]
        # Ordinals on a browse page have already selected these IDs. A planner
        # can echo them on a metric-only follow-up. Don't index the subset twice.
        if (positions and not explicit_positions and not ordinal_limit
                and positions == saved.get("source_positions")
                and len(options) == len(positions)
                and all(row.get("verified_sale_key") for row in options)):
            from app.answers.plan_scope import select_displayed_candidates

            targets = [row["name"] for row in decision.get("entities") or ()
                       if row.get("kind") == "project" and row.get("role") in {"target", "reference"}
                       and row.get("name")]
            if targets and select_displayed_candidates(options, targets, []) == options:
                positions = []
    elif reuse and not (positions or pending or named_rent or new_target or decision.get("result_page")) and previous.get("compared_projects"):
        options = previous["compared_projects"]
    limit = ordinal_limit or (decision.get("record_limit") if action == "project_comparison" else None)
    selection = {} if named_rent else {**decision, "result_positions": positions}
    projects = explicit_projects or _referenced_project_rows(memory, selection, question, options=options)
    if not positions and not explicit_projects:
        projects = projects[:max(2, min(limit or 8, 8))]
    selected = positions or decision.get("entities") or decision.get("project") or limit
    # Several rental measures for a single verified target need just that key.
    single_lease = (named_rent and focus and leases and not sales and not decision.get("comparison")
                    and not positions and not decision.get("result_page")
                    and not any(e.get("kind") == "project" and e.get("name") != focus["name"]
                                for e in decision.get("entities") or ()))
    minimum = 2 if action in {"project_comparison", "area_comparison"} and not single_lease else 1
    if len(projects) < minimum or (pending and pending["missing"] == "projects" and not selected):
        memory.pending_project_comparison = {"question": scope_question, "decision": decision,
                                             "options": options, "missing": "projects"}
        choices = ", ".join(f"{i}. **{row['name']}**" for i, row in enumerate(options[:8], 1))
        turn = _fast_answer(question, "Which displayed projects should I use for this recorded-market comparison?"
                            + (f" You can choose from {choices}." if choices else ""))
        turn["action_status"] = "clarification"
        return turn
    edits = {item["field"] for item in decision.get("constraints") or () if item.get("operation") != "keep"}
    if edits - {"project", "bedrooms", "property_type", "months", "month", "year", "from_date", "to_date", "record_limit", "ready"}:
        return _fast_answer(question, "I couldn’t verify a comparable cohort with every requested filter for these projects.")
    newest = newest or action == "data_freshness" and sales
    beds_in_question = comparison_bedrooms(question)
    typed_beds = list(dict.fromkeys(int(item["value"]) for item in decision.get("constraints") or ()
                                   if item.get("field") == "bedrooms" and item.get("operation") == "set"
                                   and str(item.get("value", "")).isdecimal() and 0 <= int(item["value"]) <= 20))
    grouped_beds = (beds_in_question if len(beds_in_question) > 1 else typed_beds if len(typed_beds) > 1 else
                    saved.get("bedroom_groups") if reuse_comparison and not beds_in_question
                    and "bedrooms" not in edits and decision.get("beds") is None else None)
    if len(beds_in_question) > 1 and action != "project_comparison":
        memory.pending_project_comparison = {"question": scope_question, "decision": decision, "options": projects,
                                             "missing": "bedrooms"}
        turn = _fast_answer(question, "Which bedroom count should I use for the comparison of "
                            + " and ".join(f"**{row['name']}**" for row in projects) + "?")
        turn["action_status"] = "clarification"
        return turn
    beds = beds_in_question[0] if len(beds_in_question) == 1 else decision.get("beds")
    state = memory.get_dialogue_state()
    browse_scope = (getattr(memory, "project_browse", None) or {}).get("scope") or {}
    source_scope = browse_scope if decision.get("result_page") else state
    # Keep the sale cohort of the selected cards. A purchase budget selected
    # projects, but is not a cap on transactions or on registered rents.
    sale_segment = {}
    if not explicit_projects and not named_rent:
        if saved and reuse and not decision.get("result_page"):
            if saved.get("sale_status"):
                sale_segment["status"] = saved["sale_status"]
        elif shown and source_scope.get("action") in {"search", "recommend"}:
            if source_scope.get("ready_only"):
                sale_segment["status"] = "Existing"
            elif source_scope.get("offplan_only"):
                sale_segment["status"] = "Off-Plan"
    from app.answers.latest_sale_evidence import apply_sale_segment
    if decision.get("ready") is True:
        sale_segment["status"] = "Existing"
    apply_sale_segment(sale_segment, decision, {
        item["field"]: item for item in decision.get("constraints") or () if item["field"] == "ready"
    }, scope_question)
    if beds is None and "bedrooms" not in edits and not explicit_projects:
        beds = saved.get("bedrooms") if saved and reuse else source_scope.get("beds")
    home = decision.get("home_type")
    if home is None and "property_type" not in edits and not explicit_projects:
        home = saved.get("home_type") if saved and reuse else (
            source_scope.get("sale_property_type") or source_scope.get("search_property_type")
        )
    home = None if home in {None, "any"} else home
    if gross_yield and not home:
        home = "apartment"
    today = market_today()
    previous_period = ({"sales_scope": {field: saved[field] for field in ("date_from", "date_to")}}
                       if saved and reuse and not explicit_projects else
                       source_scope if reuse and not explicit_projects and source_scope.get("sale_project_key") else {})
    if previous_period and not period:
        period = previous_period.get("sales_window") or {field: previous_period[field] for field in ("year", "month")
                                                          if previous_period.get(field)}
    bounds = date_scope(scope_question, decision, previous_period, carry=bool(previous_period))
    if bounds:
        start, end = bounds["date_from"], bounds["date_to"]
    elif period.get("year"):
        year, month = period["year"], period.get("month")
        start = date(year, month or 1, 1).isoformat()
        last_month = month or 12
        end = (date(year, last_month, monthrange(year, last_month)[1]) + timedelta(days=1)).isoformat()
    elif saved and reuse and not explicit_projects and not period.get("months"):
        start, end = saved["date_from"], saved["date_to"]
    else:
        index = today.year * 12 + today.month - 1 - (period.get("months") or 12)
        year, month = divmod(index, 12)
        start = date(year, month + 1, min(today.day, monthrange(year, month + 1)[1])).isoformat()
        end = (today + timedelta(days=1)).isoformat()

    async def resolve(row):
        if row.get("comparison_identity_unverified"):
            return None
        if row.get("verified_sale_key"):
            return row["verified_sale_key"]
        matches = await asyncio.to_thread(exact_project_candidates, row["name"])
        matching = _records_for_displayed_project(row, matches)
        return matching[0].get("key") if len(matching) == 1 else None

    keys = await asyncio.gather(*(resolve(row) for row in projects))
    buildings = [row.get("verified_building_name") for row in projects]
    if action == "sales_list" and not (leases or income):
        if len(projects) != 1:
            return _fast_answer(question, "Which displayed project should I use for the individual sale records? I can compare sales summaries across the group.")
        if not keys[0]:
            return _fast_answer(question, f"I couldn’t verify the sales record link for **{projects[0]['name']}**.")
        segment = sale_segment.get("status")
        return await asyncio.to_thread(
            _planned_project_sales, question, memory,
            {**decision, "beds": beds, "home_type": home, "constraints": [
                *(item for item in decision.get("constraints") or () if item["field"] not in {"from_date", "to_date"}),
                *([{"field": "sale_segment", "operation": "set", "value": segment}] if segment else []),
                {"field": "from_date", "operation": "set", "value": start},
                {"field": "to_date", "operation": "set", "value": (date.fromisoformat(end) - timedelta(days=1)).isoformat()},
            ]}, selection=[{"name": projects[0]["name"], "key": keys[0],
                            **({"building_name": buildings[0]} if buildings[0] else {})}],
        )
    async def sales_for(key, building, bedrooms=beds):
        if not key:
            return {}
        sale_scope = {"date_from": start, "date_to": end, **sale_segment}
        if home == "townhouse":
            sale_scope["townhouse_catalog_scope"] = True
        return await asyncio.to_thread(latest_sales, project_key=key, bedrooms=bedrooms, property_type=home,
                                       sales_scope=sale_scope, statistic="median",
                                       **({"building_name": building} if building else {}),
                                       **({"statistics": ("mean",)} if "mean_sale_price" in measures else {}))

    valid = list(dict.fromkeys(key for key in keys if key))

    async def lease_rows(bedrooms=beds):
        if not (income or leases):
            return [{} for _ in keys]
        lease_scope = {"bedrooms": bedrooms, "property_type": home, "date_from": start, "date_to": end}
        full_projects = list(dict.fromkeys(key for key, building in zip(keys, buildings) if key and not building))
        async def fetch_full_projects():
            return await asyncio.to_thread(project_lease_comparison, full_projects, **lease_scope) if full_projects else {}

        building_targets = [(key, building) for key, building in zip(keys, buildings) if key and building]
        full, *parts = await asyncio.gather(fetch_full_projects(), *(asyncio.to_thread(
            building_lease_comparison, key, building, **lease_scope,
        ) for key, building in building_targets), return_exceptions=True)
        matched = dict(zip(building_targets, parts))
        return [matched.get((key, building), {}) if building else
                full if key and isinstance(full, Exception) else (full.get(key) or {}) if key else {}
                for key, building in zip(keys, buildings)]

    async def sale_rows():
        return await asyncio.gather(*(sales_for(key, building) for key, building in zip(keys, buildings)),
                                    return_exceptions=True) if sales else []

    async def yields_for_keys():
        if not gross_yield:
            return []
        if sale_segment.get("status") == "Off-Plan":
            return [{} for _ in keys]
        return await asyncio.gather(*(asyncio.to_thread(
            _matched_yield_evidence, "location_key_project = %s", [key], start, end, beds,
            property_type=home, building_name=building,
        ) for key, building in zip(keys, buildings)), return_exceptions=True)

    if grouped_beds and action == "project_comparison":
        groups = []
        for bedroom in grouped_beds:
            sale_results, rent_results, gross_results = await asyncio.gather(
                asyncio.gather(*(sales_for(key, building, bedroom) for key, building in zip(keys, buildings)),
                               return_exceptions=True) if sales else asyncio.sleep(0, result=[{} for _ in keys]),
                lease_rows(bedroom),
                asyncio.gather(*(asyncio.to_thread(
                    _matched_yield_evidence, "location_key_project = %s", [key], start, end, bedroom,
                    property_type=home, building_name=building,
                ) for key, building in zip(keys, buildings)), return_exceptions=True)
                if gross_yield and sale_segment.get("status") != "Off-Plan" else asyncio.sleep(0, result=[{} for _ in keys]),
            )
            for project, key, sale, rent, gross in zip(projects, keys, sale_results, rent_results, gross_results):
                groups.append({"project": project["name"], "project_key": key, "bedrooms": bedroom,
                               "sales": None if not key or isinstance(sale, Exception) else sale,
                               "leases": None if not key or isinstance(rent, Exception) else rent or {"count": 0, "median": None},
                               "gross_yield": None if isinstance(gross, Exception) else gross.get("yield")})
        return _project_bedroom_comparison_reply(question, projects, keys, groups, grouped_beds, home, start, end,
                                                 sales=sales, leases=leases, income=income, gross_yield=gross_yield,
                                                 metric=metric, measures=measures, sale_status=sale_segment.get("status"))

    sale_figures, rental_evidence, yield_figures = await asyncio.gather(
        sale_rows(), lease_rows(), yields_for_keys(),
    )
    sale_unavailable = [isinstance(row, Exception) for row in sale_figures]
    sale_figures = [{} if failed else row for failed, row in zip(sale_unavailable, sale_figures)]
    lease_failures = [isinstance(row, Exception) for row in rental_evidence]
    lease_unavailable = any(lease_failures)
    # A completed lookup against the exact key from a previous sales turn
    # carries the same empty-set evidence as a verified project detail.
    scoped_lease = bool(leases and len(keys) == 1 and keys[0] and not lease_unavailable
                        and (verified_project or (named_rent and focus and focus.get("verified_sale_key") == keys[0]
                                                 and not (income or gross_yield or sales))))
    yield_figures = [{} if isinstance(row, Exception) else row for row in yield_figures]
    if income or leases:
        figures = [{} if failed else row for failed, row in zip(lease_failures, rental_evidence)]
        if scoped_lease and not figures[0]:
            figures[0] = {"count": 0, "median": None}
        header = ["Project", "Median annual rent", "Registered contracts"]
        format_rent = _sale_amount if len(projects) > 1 else _aed
        values = [[format_rent(row["median"]) if row.get("median") is not None else "Unavailable",
                   str(row.get("count", 0)) if key and not failed else "Unverified"]
                  for key, row, failed in zip(keys, figures, lease_failures)]
        if "latest_lease_date" in measures:
            header.append("Latest lease start")
            for values_row, row in zip(values, figures):
                values_row.append(str(row.get("latest") or "Unavailable"))
        lead = "Here’s how the projects compare on registered leases."
        if verified_project:
            lead = ("Here is the registered lease evidence for this project." if figures[0].get("count")
                    else "No qualifying registered leases were found for this project in the period shown.")
        if income:
            priced = [index for index, row in enumerate(figures) if row.get("median") is not None]
            if len(priced) == len(projects):
                best = max(priced, key=lambda i: figures[i]["median"])
                leaders = [projects[i]["name"] for i in priced if figures[i]["median"] == figures[best]["median"]]
                lead = (f"**{leaders[0]}** has the highest recorded median annual rent." if len(leaders) == 1
                        else f"**{' and '.join(leaders)}** tie on recorded median annual rent.")
            else:
                lead = "There isn’t enough comparable rent evidence to rank these projects."
            lead += "\n\n**What could change the ranking:** service charges, vacancy, management fees and maintenance costs. These figures show gross rent, so net income remains unverified."
            if metric in {"gross_yield", "net_yield"}:
                lead += " I’d need comparable acquisition costs to calculate yield."
        method = "Contracts are counted once per project. Figures use annualised rents on registered single-unit leases."
    else:
        figures = sale_figures
        header = ["Project"]
        values = [[] for _ in projects]
        lead = "Here’s how the projects compare on recorded sales."
        dates = [(str(row["last_sale"]), project["name"]) for project, row in zip(projects, figures) if row.get("last_sale")]
        if newest:
            latest = max((sold for sold, _ in dates), default=None)
            leaders = [name for sold, name in dates if sold == latest]
            lead = (f"**{' and '.join(leaders)}** {'share' if len(leaders) > 1 else 'had'} the latest verified sale on **{latest}**."
                    if latest else "I couldn’t verify the latest sale date for these projects.")
        method = "The figures use recorded sales for each development."
    if sale_figures:
        header.extend(("Median recorded sale", "Recorded sales", "Latest sale"))
        if "mean_sale_price" in measures:
            header.append("Mean recorded sale")
        for key, row, values_row, failed in zip(keys, sale_figures, values, sale_unavailable):
            values_row.extend((_sale_amount(row["value"]) if row.get("value") is not None else "Unavailable",
                               str(row.get("count", 0)) if key and not failed else "Unverified", str(row.get("last_sale") or "Unavailable")))
            if "mean_sale_price" in measures:
                mean = (row.get("statistics") or {}).get("mean")
                values_row.append(_sale_amount(mean) if mean is not None else "Unavailable")
    indicative = {}
    if (income and not gross_yield and sale_figures and beds is not None and home and len(projects) > 1
            and sale_segment.get("status") == "Existing" and all(keys) and len(set(keys)) == len(keys)):
        from app.answers.analytical_context import area_median_yields

        indicative = area_median_yields(
            {key: {"median_sale_price": row.get("value")} for key, row in zip(keys, sale_figures)},
            {key: {"median_annual_rent": row.get("median")} for key, row in zip(keys, figures)})
        if indicative:
            header.append("Indicative gross yield")
            rates = [f"{indicative[key]['yield']:.2f}" for key in keys]
            for values_row, rate in zip(values, rates):
                values_row.append(f"{rate}%")
            top = max(rates, key=float)
            leaders = [p["name"] for p, rate in zip(projects, rates) if rate == top]
            lead += f"\n\n**{' and '.join(leaders)}** led on rent per dirham invested at **{top}%**."
            method += " Indicative gross yield divides median rent per sq ft by median ready-home price per sq ft for the selected unit type."
    if gross_yield:
        header.append("Indicative gross yield")
        for values_row, row in zip(values, yield_figures):
            values_row.append(f"{row['yield']:.1f}%" if row.get("yield") is not None else "Unavailable")
        method += " The yield estimate uses ready-property sales matched to registered rents by bedroom count. It excludes vacancy and owner costs."
    table = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for project, row in zip(projects, values):
        cells = [project["name"].replace("|", "\\|")]
        for column, cell in zip(header[1:], row):
            highlight = cell.startswith("AED ") or (column in {"Latest sale", "Latest lease start"} and cell != "Unavailable")
            cells.append(f"**{cell}**" if len(projects) > 1 and highlight else cell)
        table.append("| " + " | ".join(cells) + " |")
    scope = f"{_bed_label(beds)}, " if beds is not None else ""
    scope += f"{home}, " if home else ""
    if sales and sale_segment.get("status"):
        scope += f"{sale_segment['status']} sales, "
    period = period_label(start, (date.fromisoformat(end) - timedelta(days=1)).isoformat())
    yield_leader = None
    if len(projects) == 1 and leases and not income and not sales:
        name = projects[0]["name"]
        rent, count, *dates = values[0]
        count_line = f"- **Registered contracts:** {count}"
        rent_line = f"- **Median annual rent:** {rent}" + (" per year" if rent != "Unavailable" else "")
        latest_line = f"- **Latest lease start:** {dates[0]}" if dates else None
        if not keys[0] or lease_unavailable:
            lead = f"The registered rent for **{name}** could not be verified for this search."
        elif not figures[0].get("count"):
            lead = f"I found no matching registered rental contracts for **{name}** in this period, so there is no median rent to report."
        else:
            lead = f"The median registered rent at **{name}** was **{rent} per year**." if rent != "Unavailable" else (
                f"The median annual rent for **{name}** was unavailable for these registered contracts."
            )
        if keys[0] and metric in {"rental_contract_count", "rent_count"}:
            lead = f"I found **{count} registered rental {'contract' if count == '1' else 'contracts'}** for **{name}** in this period."
            count_line = None
        elif metric == "latest_lease_date" and dates and dates[0] != "Unavailable":
            lead = f"The latest registered lease for **{name}** started on **{dates[0]}**."
            latest_line = None
        elif rent != "Unavailable":
            rent_line = None
        bedroom_scope = _bed_label(beds) if beds is not None else "All bedroom types"
        unit_scope = f"{bedroom_scope} ({home})" if home else bedroom_scope
        details = [count_line, rent_line, latest_line, f"- **Unit type:** {unit_scope}", f"- **Period:** {period}"]
        meaning = ("The median is the middle yearly rent agreed in these contracts. " if rent != "Unavailable" else "")
        meaning += "These are past registered rents. Current asking rents may differ." if rent != "Unavailable" else (
            "This search does not establish current asking rents or rental income."
        )
        plain_method = "Each registered contract for one unit is counted once, and rents are shown per year."
        answer = f"{lead}\n\n" + "\n".join(line for line in details if line) + f"\n\n{meaning} {plain_method}"
    else:
        if len(projects) > 1:
            if not (income or newest):
                rent_metrics = {"registered_rent", "median_rent", "annual_median_rent", "median_annual_rent",
                                "rent_count", "rental_contract_count", "latest_lease_date"}
                if leases and (not sales or metric in rent_metrics) and metric != "latest_lease_date":
                    by_count = metric in {"rent_count", "rental_contract_count"}
                    field, label = ("count", "registered rental contract count") if by_count else ("median", "median annual rent")
                    compared = ([{"count": row.get("count", 0) if key else None} for key, row in zip(keys, figures)]
                                if by_count else figures)
                    lead = _project_market_comparison_lead(projects, compared, field, label, currency=not by_count)
                elif sales:
                    by_count = metric in {"sales_count", "sale_count", "transaction_count"} or action == "sales_count"
                    field, label = ("count", "recorded sales count") if by_count else ("value", "median recorded sale price")
                    compared = ([{"count": row.get("count", 0) if key else None} for key, row in zip(keys, sale_figures)]
                                if by_count else sale_figures)
                    if metric == "mean_sale_price":
                        field, label = "mean", "average recorded sale price"
                        compared = [row.get("statistics") or {} for row in sale_figures]
                    lead = _project_market_comparison_lead(projects, compared, field, label, currency=not by_count)
            if sale_figures and leases:
                method += " Sale prices and annual rents are historical figures. Use comparable units when checking today's asking prices."
                if lease_unavailable:
                    method += " Registered lease records could not be loaded for this comparison."
                elif not any(row.get("count") for row in figures) and all(keys):
                    method += " No matching registered leases were found. The sales comparison is still useful, but the lease records do not establish rental income."
                else:
                    rent_lead = _project_market_comparison_lead(projects, figures, "median", "typical yearly rent", currency=True)
                    if rent_lead != lead and not income:
                        lead += f" {rent_lead}"
            elif sale_figures:
                method += " Use recorded prices as a guide when comparing current asking prices for similar homes."
            elif leases:
                method += " These are past registered rents. Current asking rents may differ."
            if home == "townhouse":
                method += " Townhouse coverage includes explicitly typed records and Villa-labelled records tied to developments designated as townhouses."
            if leases and measures & {"rent_count", "rental_contract_count"}:
                counts = [row.get("count") for row in figures]
                if all(count is not None and count > 0 for count in counts) and len(set(counts)) > 1:
                    sample = [f"{project['name']}: {count:,}" for project, count in zip(projects, counts)]
                    method += f" The medians are based on different numbers of leases ({', '.join(sample)})."
                method += " A median based on fewer leases can be more sensitive to individual contracts. Counts show how much evidence supports each rent figure and do not measure rent or current demand."
            if any(cell in {"Unavailable", "Unverified"} for row in values for cell in row):
                method += " An unavailable figure means the records did not establish it under these filters."
            if unresolved := [row["name"] for row, key in zip(projects, keys) if not key]:
                method += f" Confirm the full development name or community for {' and '.join(unresolved)} to include their records."
            if building_names := [f"{project['name']} ({building.title()})" for project, building in zip(projects, buildings) if building]:
                method += f" Building-only records were used for {', '.join(building_names)}."
            if alternate_names := [
                f"{row['name']} is registered as {row['registered_project_name']}" for row in projects
                if row.get("registered_project_name") and not row.get("verified_building_name")
                and row["name"].casefold() != row["registered_project_name"].casefold()
            ]:
                method += f" {'. '.join(alternate_names)}."
        if action == "recommend" and gross_yield and len(projects) > 1:
            rates = [row.get("yield") for row in yield_figures]
            if len(rates) == len(projects) and all(rate is not None for rate in rates):
                best = max(rates)
                leaders = [project["name"] for project, rate in zip(projects, rates) if round(rate, 1) == round(best, 1)]
                if len(leaders) == 1:
                    yield_leader = leaders[0]
                lead = (f"**{leaders[0]}** leads on indicative gross yield at **{best:.1f}%**. "
                        "That means more annual rent per dirham of purchase price before costs."
                        if len(leaders) == 1 else
                        f"**{' and '.join(leaders)}** are tied on displayed gross yield at **{best:.1f}%**.")
            else:
                lead = "I can’t rank all these projects by gross yield without comparable recorded rents and completed sales."
            method += " Compare service charges and likely vacancy before deciding. Net returns can rank differently."
        answer = f"{lead}\n\n" + "\n".join(table) + f"\n\n- **Scope:** {scope}{period}.\n- {method}"
        if income and len(projects) > 1:
            amounts = [r["median"] for r in figures if r.get("median") is not None]
            for index, (project, rent) in enumerate(zip(projects, figures)):
                if rent.get("median") is None:
                    detail = "Matching registered rent is unavailable, so its rental potential remains open."
                else:
                    relative = ("Highest observed typical rent" if rent["median"] == max(amounts)
                                else "Lower typical rent than the leading figure")
                    detail = f"{relative}. "
                    if indicative:
                        detail += ("Top displayed gross yield. " if rates[index] == top
                                   else "Less rent per dirham than the leading yield. ")
                    detail += ("Only one contract supports it, so one lease sets the figure."
                               if rent["count"] == 1 else f"The median reflects {rent['count']} contracts.")
                    if any(other.get("count", 0) > rent["count"] for other in figures):
                        detail += " A smaller sample makes this estimate more sensitive to individual leases."
                answer += f"\n- **{project['name']}:** {detail}"
    turn = _fast_answer(question, answer, projects=projects, question_type="comparison")
    turn["structured_summary"]["comparison"] = True
    turn["shown_comparison"] = {"compared_count": len(projects), "recorded_sales_basis": bool(sales and not leases and not income)}
    receipt = {"projects": [{**row, "verified_sale_key": key} for row, key in zip(projects, keys)],
               "bedrooms": beds, "home_type": home, "sale_status": sale_segment.get("status"), "date_from": start, "date_to": end,
               "sales": bool(sales), "leases": bool(leases or income), "metric": metric, "metrics": sorted(measures - {""})}
    if positions and not explicit_projects and len(positions) == len(projects):
        receipt["source_positions"] = list(positions)
    elif (saved.get("source_positions") and reuse and all(keys)
          and keys == [row.get("verified_sale_key") for row in saved["projects"]]):
        receipt["source_positions"] = list(saved["source_positions"])
    if yield_leader:
        receipt["yield_leader"] = yield_leader
    turn["retrieval_result"]["_project_market_comparison"] = receipt
    turn["project_market_comparison"] = {**receipt, "leases": bool(leases or income), "addresses_income": income,
                                       "latest_sale": newest, "figures": figures}
    turn["action_status"] = ("verified" if scoped_lease
                             or all(row.get("count") for row in [*figures, *sale_figures]) else "unverified")
    if len(projects) > 1 and any(keys) and any(row.get("count") for row in [*figures, *sale_figures]):
        turn["comparison_has_internal_evidence"] = True
    record_evidence("scoped_project_market_comparison", {"scope": receipt, "date_to_is_exclusive": True,
                                                        "period_displayed": period, "figures": figures, "sales": sale_figures,
                                                        "indicative_gross_yield_by_key": indicative,
                                                        "sales_value_statistic": "median recorded sale price" if sales else None,
                                                        "lease_value_statistic": "median registered annual rent" if leases or income else None,
                                                        "yields": yield_figures, "lease_lookup_failed": lease_unavailable,
                                                        "sales_lookup_failed": sale_unavailable})
    return turn


def _developers_on_sales_page(question, memory, decision):
    from concurrent.futures import ThreadPoolExecutor

    from app.retrieval.place_lock import norm_place
    from app.retrieval.propai_catalog import exact_project_candidates, known_dubai_label

    state = memory.get_dialogue_state()
    page = state.get("displayed_sales") or {}
    turns = getattr(memory, "turns", None) or []
    recent = (turns[-1].get("displayed_sale_projects") or {}) if turns else {}
    options = recent.get("projects")
    if not options and state.get("action") in {"sales_list", "sales_count", "sales_stat"} and page.get("records"):
        options = _remember_sale_projects(None, page["records"])
    if not options:
        return None
    # The latest sales page supplies implicit entities. Planner names copied from older cards
    # cannot narrow this page unless the buyer actually named them.
    selection = {**decision, "entities": [item for item in decision.get("entities") or ()
                                           if item.get("name") and item["name"].casefold() in question.casefold()]}
    if selection.get("project") and selection["project"].casefold() not in question.casefold():
        selection.pop("project")
    if not re.search(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+)\b", question, re.I):
        selection.pop("result_positions", None)
    projects = _referenced_project_rows(memory, selection, question, options=options)
    if not projects:
        return _fast_answer(question, "I couldn’t identify that selection on the latest sales page. Which project should I check?")
    area = recent.get("place") or page.get("place") or state.get("place") or "Dubai"
    area_key = norm_place(known_dubai_label(area) or area)

    def developer(project):
        matches = exact_project_candidates(project["name"])
        scoped = [row for row in matches if area_key in {norm_place(known_dubai_label(row.get(field)) or row.get(field) or "")
                                                          for field in ("master_project", "area")}]
        matches = matches if area_key == "dubai" else scoped
        return matches[0].get("developer") if len(matches) == 1 else None

    with ThreadPoolExecutor(max_workers=min(4, len(projects))) as pool:
        names = list(pool.map(developer, projects))
    text = "**Developers for the projects on the latest sales page**\n\n" + "\n".join(
        f"- **{project['name'].title()}** — {name or 'Developer could not be verified'}"
        for project, name in zip(projects, names)
    )
    record_evidence("sales_page_developers", {"area": area, "projects": [
        {"project": project["name"].title(), "developer": name} for project, name in zip(projects, names)
    ]})
    turn = _fast_answer(question, text)
    turn["advice_kind"] = "sales_page_developers"
    return turn


def _recommend_from_buyer_requirements(question, memory, decision):
    from app.answers.buyer_context import purchase_context_values, references_buyer_requirements
    from app.answers.intent_turns import recommend_data_turn
    from app.retrieval.propai_catalog import exact_catalog_area

    context = getattr(memory, "buyer_context", None) or {}
    if (not context or decision.get("requested_action") not in {"search", "recommend"}
            or not references_buyer_requirements(question) or decision.get("result_positions") or decision.get("project")
            or decision.get("result_page")):
        return None
    if any(item.get("kind") == "project" and item.get("name", "").casefold() in question.casefold()
           for item in decision.get("entities") or () if item.get("name")):
        return None
    values = purchase_context_values(context)
    location = (context.get("location") or context.get("other_requirement") or {}).get("value")
    requested = decision.get("place")
    if not requested or requested.casefold() not in question.casefold():
        requested = location
    verified = exact_catalog_area(requested) if requested else None
    if not verified:
        return _fast_answer(question, "Which community should I use for the shortlist? I’ll keep your saved apartment, bedroom and budget requirements.")
    basis = str((context.get("budget_basis") or {}).get("value") or "")
    if re.search(r"all[- ]?in|including|inclusive", basis, re.I):
        return _fast_answer(question, "What purchase-price ceiling should I use after allowing for your closing costs? Your saved budget includes fees.")
    route = {"intent": "recommend", "kind": "filtered", "subject": verified[0],
             "bedrooms": decision.get("beds") if decision.get("beds") is not None else values["beds"],
             "property_type": decision.get("home_type") or values["home_type"],
             "budget_aed": decision.get("budget_aed") or values["budget_aed"],
             "ready_only": decision.get("ready") if decision.get("ready") is not None else values["ready"],
             "goal": values["goal"], "source_question": question}
    reply = recommend_data_turn(question, memory, route)
    if reply is None:
        return None
    # An empty search also supersedes the previous display for subsequent references.
    memory.active_candidates = []
    memory.project_browse = None
    projects = reply["structured_summary"]["projects"]
    if projects:
        notes = []
        for project in projects:
            if project.get("price_kind") != "recent_sale" or not project.get("price"):
                continue
            beds = project.get("bedroom_min")
            cohort = f"{_bed_label(beds)} " if beds is not None and project.get("bedroom_max") == beds else ""
            price = project["price"]
            price_note = f"{cohort}recorded median {_aed(price)}"
            if route["budget_aed"] and price <= route["budget_aed"]:
                headroom = route["budget_aed"] - price
                price_note += f", {_aed(headroom)} below your price cap" if headroom else ", at your price cap"
            ready = "Completed. " if route["ready_only"] and project.get("sale_evidence_scoped") else ""
            notes.append(f"- **{project['name']}** — {ready}{price_note}; "
                         f"{int(project.get('sales_count') or 0):,} matching sales in the last 12 months.")
        if notes:
            reply["fast_answer"] += "\n\n**Why these match your brief**\n\n" + "\n".join(notes)
        if len(notes) == len(projects):
            reply["buyer_match_reasons"] = [project["name"] for project in projects]
    return reply


async def _displayed_space_value(question, memory, decision):
    from app.answers.plan_scope import ALL_TIME_START, date_scope, period_label
    from app.answers.sales_window import sales_window
    from app.answers.turn_resolve import market_today
    from app.retrieval.propai_catalog import exact_project_candidates, latest_sales

    projects = _referenced_project_rows(memory, decision, question)
    if len(projects) < 2:
        return _fast_answer(question, "I need at least two matching projects before I can compare space for your money.")
    saved = memory.get_dialogue_state()
    beds = decision.get("beds") if decision.get("beds") is not None else saved.get("beds")
    home = decision.get("home_type") or saved.get("search_property_type")
    if beds is None:
        return _fast_answer(question, "Which bedroom count should I compare? Mixing unit types would make the price-per-square-foot figures misleading.")
    period = sales_window(question, default_recent=False)
    period.update({key: decision[key] for key in ("year", "month", "months") if decision.get(key) is not None})
    bounds = date_scope(question, decision, {}, carry=False)
    scope = {**(bounds or {})}
    if saved.get("ready_only"):
        scope["status"] = "Existing"
    if bounds:
        label = (period_label(bounds["date_from"], market_today().isoformat()) if bounds["date_from"] == ALL_TIME_START.isoformat()
                 else f"{bounds['date_from']} to {bounds['date_to']} (end excluded)")
        period = {}
    elif period.get("year"):
        label = f"{period['year']}-{period['month']:02d}" if period.get("month") else str(period["year"])
    else:
        period = {"months": period.get("months") or 12}
        label = f"the last {period['months']} months"

    def evidence(project):
        key = project.get("verified_sale_key") or project.get("location_key")
        if not key:
            rows = _records_for_displayed_project(project, exact_project_candidates(project["name"]))
            key = rows[0]["key"] if len(rows) == 1 else None
        return latest_sales(project_key=key, bedrooms=beds, property_type=home, sales_scope=scope,
                            statistic="median_price_per_sqft", **period) if key else {}

    figures = await asyncio.gather(*(asyncio.to_thread(evidence, row) for row in projects))
    comparable = [(row["value"], project["name"]) for project, row in zip(projects, figures) if row.get("value") is not None]
    if len(comparable) < 2:
        lead = "I couldn’t verify comparable recorded prices and sizes for at least two of these projects."
        explanation = ""
    else:
        lowest = min(value for value, _ in comparable)
        leaders = " and ".join(name for value, name in comparable if value == lowest)
        lead = f"**{leaders}** recorded the lowest median price per sq ft among the projects with comparable sales."
        explanation = ("\n\n- **What that means:** At the same spend, a lower price per sq ft generally buys more floor area. "
                       "Use it to shortlist units, then compare the actual floor area and asking price of each one.")
    rows = ["| Project | Median recorded price per sq ft | Sales with size |", "| --- | ---: | ---: |"]
    for project, figure in zip(projects, figures):
        price = _aed(figure["value"]) if figure.get("value") is not None else "Unavailable"
        rows.append(f"| {project['name']} | {price} | {figure.get('count', 'Unverified')} |")
    cohort = " ".join(value for value in ("completed" if saved.get("ready_only") else "", _bed_label(beds), home) if value)
    return _fast_answer(question, f"{lead}\n\n" + "\n".join(rows) + f"\n\nScope: {cohort} sales, {label}." + explanation)


def _edit_catalog_purchase_search(question, memory, decision, raw_request, prior):
    """Apply the typed edits to the current verified purchase scope."""
    from app.answers.buyer_context import contains_span, property_type_value
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.retrieval.propai_catalog import developers_in_question, exact_catalog_area, known_dubai_label

    def clarify(message):
        turn = _fast_answer(question, message)
        turn["action_status"] = "clarification"
        return turn

    def area_key(name):
        return (known_dubai_label(name) or name).casefold()

    area_edits = []
    filters = {}
    supported = {
        "budget_aed": {"set", "lt", "lte", "increase", "decrease", "clear"},
        "bedrooms": {"set", "clear"}, "ready": {"set", "clear"},
        "property_type": {"set", "clear"}, "developer": {"set", "clear"}, "record_limit": {"set"},
    }
    for item in decision.get("constraints") or ():
        field, op = item["field"], item["operation"]
        if op == "keep":
            continue
        if field == "project" and op == "exclude" and not contains_span(raw_request, item.get("value")):
            continue  # A copied pagination exclusion belongs to the previous scope.
        if field == "area" and op in {"set", "add", "remove", "exclude"}:
            area_edits.append((op, item["value"]))
        elif op in supported.get(field, ()):
            filters[field] = item
        else:
            return clarify(f"Could you confirm how the {field.replace('_', ' ')} filter should change?")

    for op, field in (("remove", "areas_remove"), ("add", "areas_add")):
        area_edits.extend((op, name) for name in decision.get(field) or () if (op, name) not in area_edits)
    if "budget_aed" not in filters and decision.get("budget_aed") is not None:
        if parse_budget_aed(raw_request) == decision["budget_aed"]:
            filters["budget_aed"] = {"operation": "set"}
    if "bedrooms" not in filters and decision.get("beds") is not None:
        if parse_bedrooms(raw_request) == [decision["beds"]]:
            filters["bedrooms"] = {"operation": "set"}
    if not area_edits and decision.get("replace_areas"):
        area_edits = [("set", item["name"]) for item in decision.get("entities") or ()
                      if item.get("kind") == "area" and item.get("role") in {"target", "replace"}]
    if not area_edits:
        named = [item["name"] for item in decision.get("entities") or ()
                 if item.get("kind") == "area" and item.get("role") in {"target", "replace"}
                 and contains_span(raw_request, item["name"])]
        if named:
            area_edits = [("set", name) for name in dict.fromkeys(named)]

    areas = {area_key(label): (label, level) for label, level in prior["catalog_areas"]}
    swap = False
    if area_edits:
        from app.answers.area_comparison import areas_in

        mentioned = {area_key(name) for name in areas_in(raw_request)}
        if any(not name or (not contains_span(raw_request, name) and area_key(name) not in mentioned)
               for _, name in area_edits):
            return clarify("Which communities would you like to add, remove or replace?")
        removals = {area_key(name) for op, name in area_edits if op in {"remove", "exclude"}}
        # A verified removal names the part of the set being replaced.
        # A conflicting whole-set flag must not erase unmentioned members.
        swap = bool(removals and removals <= areas.keys() and any(op in {"set", "add"} for op, _ in area_edits))
        if (decision.get("replace_areas") and not swap) or (not removals and any(op == "set" for op, _ in area_edits)):
            areas.clear()
        else:
            for name in removals:
                areas.pop(name, None)
        for op, name in area_edits:
            if op in {"set", "add"}:
                target = exact_catalog_area(name)
                if not target:
                    return clarify(f"I couldn't verify **{name}** as a community. Could you confirm its name?")
                areas[area_key(target[0])] = target
        if not areas:
            return clarify("Which community should I use for the revised search?")

    updates = dict(prior)
    preferences = dict(prior.get("search_preferences") or {})
    for field, (slot, value) in {
        "bedrooms": ("beds", decision.get("beds")),
        "ready": ("ready_only", decision.get("ready") is True),
        "property_type": ("search_property_type", property_type_value(decision.get("home_type"))),
    }.items():
        if field in filters:
            if field == "property_type" and filters[field]["operation"] == "set" and not value:
                return clarify("Which property type should I use for the revised search?")
            updates[slot] = value
            preferences.pop(field, None)
    if "developer" in filters:
        edit = filters["developer"]
        developers = developers_in_question(f"projects by {edit['value']}") if edit["operation"] == "set" else []
        if edit["operation"] == "set" and not developers:
            return clarify("Which developer should I use for the revised search?")
        updates["search_developers"] = developers
        preferences.pop("developer", None)
    if "budget_aed" in filters:
        edit = filters["budget_aed"]
        op = edit["operation"]
        cap = decision.get("budget_aed")
        if op in {"increase", "decrease"}:
            delta = parse_budget_aed(raw_request)
            if not delta or str(delta) != str(edit["value"]) or not prior.get("budget_aed"):
                return clarify("What purchase-price cap should I use for the revised search?")
            cap = prior["budget_aed"] + (delta if op == "increase" else -delta)
        if op != "clear" and (type(cap) is not int or cap <= 0):
            return clarify("What purchase-price cap should I use for the revised search?")
        explicit_operator = ("lt" if has_exclusive_price_cap(raw_request) else "lte" if re.search(
            r"\b(?:at or below|at most|up to|inclusive|no more than|maximum)\b", raw_request, re.I
        ) else None)
        operator = explicit_operator or prior.get("search_budget_operator") or (op if op in {"lt", "lte"} else "lte")
        updates.update(budget_aed=cap, strict_budget=cap is not None, search_budget_operator=operator if cap is not None else None)
        preferences.pop("budget_aed", None)
    if decision.get("record_limit") is not None:
        updates["limit"] = decision.get("record_limit")
    targets = tuple(areas.values())
    updates.update(place=" or ".join(name for name, _ in targets), catalog_areas=targets,
                   catalog_place_level=None, search_preferences=preferences, exclude_names=[], offset=0,
                   last_result=None, source_question=raw_request)
    _set_dialogue_state(memory, updates, replace=True)
    note = None
    if swap:
        previous = dict(prior["catalog_areas"])
        retained = [name for name, _ in targets if name in previous and area_key(name) not in removals]
        if retained:
            removed = [name for name in previous if area_key(name) in removals]
            added = [name for name, _ in targets if name not in previous]
            if added:
                note = f"I replaced {', '.join(removed)} with {', '.join(added)} and kept {', '.join(retained)}."
                record_evidence("catalog_area_edit", {"previous": list(previous), "removed": removed,
                                                       "added": added, "retained": retained})
    return _execute_search_from_state(question, memory, preserve_browse=True, **({"constraint_note": note} if note else {}))


def _execute_multi_area_budget_search(question, memory, decision, raw_request):
    """Use exact catalog scopes for one purchase search across several communities."""
    from app.answers.buyer_context import contains_span, property_type_value
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.retrieval.propai_catalog import developers_in_question, exact_catalog_area, known_dubai_label

    if (decision.get("subject") not in {None, "area", "unspecified"} or decision.get("project")
            or decision.get("actions") or decision.get("secondary_actions")
            or decision.get("buyer_context_hypothetical") or not hasattr(memory, "get_dialogue_state")):
        return None
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS

    # The catalog already enforces this rolling sale window. Consume only
    # matching edits here, keeping the original dates on the lease operation.
    edits = [edit for edit in decision.get("constraints") or ()
             if not (edit.get("field") == "months" and edit.get("operation") == "set"
                     and str(edit.get("value")) == str(RECENT_SALE_MONTHS))]
    if decision.get("months") in (None, RECENT_SALE_MONTHS):
        decision = {**decision, "months": None, "constraints": edits}
    prior = memory.get_dialogue_state()
    continuing = decision.get("task_relation") == "continue" or (
        decision.get("task_relation") == "switch" and decision.get("result_mode") == "reuse"
    )
    if continuing and prior.get("action") == "search":
        # The planner may encode the addition only in areas_add. Require
        # the existing area as a target too before carrying a single-area scope.
        additions = {name.casefold() for name in decision.get("areas_add") or () if name}
        current = str(prior.get("place") or "").casefold()
        targets = {e["name"].casefold() for e in decision.get("entities") or ()
                   if e.get("kind") == "area" and e.get("role") == "target" and e.get("name")}
        extend_single = (current in targets and bool((targets & additions) - {current})
                         and not decision.get("replace_areas") and not decision.get("areas_remove")
                         and not any(item.get("field") == "area" and item.get("operation") != "keep" for item in edits))
        if not prior.get("catalog_areas") and prior.get("catalog_place_level") and (extend_single or any(
            item.get("field") == "area" and item.get("operation") == "add" for item in edits
        )):
            prior = {**prior, "catalog_areas": ((prior["place"], prior["catalog_place_level"]),)}
        if prior.get("catalog_areas"):
            if decision.get("months") or decision.get("year") or decision.get("month"):
                return _fast_answer(question, f"This project screen uses {RECENT_SALE_MONTHS} months of sales. "
                                    "Would you like a separate transaction comparison for the other period?")
            return _edit_catalog_purchase_search(question, memory, decision, raw_request, prior)
    names = list(dict.fromkeys(
        [item["name"] for item in decision.get("entities") or ()
         if item.get("kind") == "area" and item.get("role") in {"target", "replace"} and item.get("name")]
        + [item["value"] for item in edits if item.get("field") == "area"
           and item.get("operation") in {"set", "add", "replace"} and item.get("value")]
    ))
    if len(names) < 2 or decision.get("budget_aed") is None:
        return None

    def clarify(message):
        turn = _fast_answer(question, message)
        turn["action_status"] = "clarification"
        return turn

    def area_key(name):
        return (known_dubai_label(name) or name).casefold()

    def mentioned_in(source):
        grounded = {area_key(name) for name in names if contains_span(source, name)}
        if len(grounded) < len({area_key(name) for name in names}):
            from app.answers.area_comparison import areas_in

            grounded.update(area_key(name) for name in areas_in(source))
        return grounded

    requested = {area_key(name) for name in names}
    current = mentioned_in(raw_request)
    if not requested <= current:
        location = ((getattr(memory, "buyer_context", None) or {}).get("location") or {}).get("value")
        # A named area in the current request takes precedence over older buyer preferences.
        if current or not location or not requested <= mentioned_in(location):
            return None
    resolved = {name: exact_catalog_area(name) for name in names}
    if missing := [name for name, area in resolved.items() if not area]:
        return clarify(f"I couldn't verify these communities for your search: {', '.join(missing)}. Could you confirm their names?")
    catalog_areas = tuple(dict.fromkeys(resolved.values()))
    if len(catalog_areas) < 2:
        return None

    supported = {
        "area": {"set", "add", "replace"}, "bedrooms": {"set", "clear"},
        "budget_aed": {"set", "lt", "lte"}, "ready": {"set", "clear"},
        "property_type": {"set", "clear"}, "developer": {"set", "clear"},
        "record_limit": {"set"},
    }
    if decision.get("months") or decision.get("month") or decision.get("year") or any(
        item.get("operation") != "keep" and item.get("operation") not in supported.get(item.get("field"), ())
        for item in edits
    ):
        return clarify("I can search the selected communities together using the purchase budget and property filters. Could you confirm the additional filter for that search?")
    constraints = {item["field"]: item for item in edits}
    home_type = decision.get("home_type")
    if home_type == "studio":
        home_type = "apartment"
    elif home_type and home_type != "any" and not property_type_value(home_type):
        return clarify("Which property type should I use for the search across these communities?")
    developer = constraints.get("developer") or {}
    developers = []
    if developer.get("operation") != "clear" and (developer.get("value") or decision.get("developer")):
        developers = developers_in_question(f"projects by {developer.get('value') or decision['developer']}")
        if not developers:
            return clarify("Which developer should I use for the search across these communities?")

    budget_operator = constraints.get("budget_aed", {}).get("operation")
    exclusive = has_exclusive_price_cap(raw_request) or budget_operator == "lt"
    place = " or ".join(name for name, _ in catalog_areas)
    _reset_market_references(memory, place)
    _set_dialogue_state(memory, {
        "action": "search", "place": place, "catalog_areas": catalog_areas, "budget_aed": decision["budget_aed"],
        "strict_budget": True, "search_budget_operator": "lt" if exclusive else "lte",
        "beds": 0 if decision.get("home_type") == "studio" else decision.get("beds"),
        "ready_only": decision.get("ready") is True, "search_property_type": property_type_value(home_type),
        "search_developers": developers, "source_question": raw_request, "limit": decision.get("record_limit"),
    }, replace=True)
    return _execute_search_from_state(question, memory)


def _income_affordability_turn(question, decision, limits):
    """Borrowing limit from a stated income, matched against the named place's registered sale prices."""
    from app.answers.finance_calc import render_affordability
    from app.answers.turn_resolve import market_today
    from app.database.postgres import fetch
    from app.retrieval.dld_query import compile_spec

    place = decision.get("place") or next((item["name"] for item in decision.get("entities") or ()
                                           if item.get("kind") == "area" and item.get("role") == "target"), None)
    market = within = None
    if place and str(place).strip().lower() != "dubai":
        today = market_today()
        price = limits["rows"][len(limits["rows"]) // 2][2]
        m = lambda fn, field="none": {"fn": fn, "field": field}
        spec = {"mode": "aggregate", "table": "sales", "places": [place], "group_by": ["bedrooms"],
                "metrics": [m("count"), m("median", "price")], "filters": [], "order_by": "", "limit": 10}
        try:
            market = fetch(*compile_spec(spec, today))
            capped = fetch(*compile_spec({**spec, "metrics": [m("count")],
                                          "filters": [{"field": "price", "op": "lte", "value": str(round(price))}]}, today))
            within = {row["bedrooms"]: row["metric_1_count_none"] for row in capped}
        except Exception as exc:
            logging.getLogger("acot.chat").warning("affordability market lookup failed: %s", exc)
            market = None
    answer = render_affordability(limits, place, market, within)
    record_evidence("verified_affordability", {
        "monthly_income_aed": limits["income"], "max_monthly_repayment_aed": limits["installment"],
        "rule": "CBUAE: debt repayments at most 50% of income; expat first home up to AED 5m at most 80% loan-to-value, "
                "70% above; tenor at most 25 years",
        "scenarios": [{"rate_pct": r, "max_loan_aed": round(l), "max_price_aed": round(p)} for r, l, p in limits["rows"]],
        "place": place, "sales_last_12_months_by_bedrooms": market, "sales_within_limit_by_bedrooms": within,
    })
    return _fast_answer(question, answer)


def _fresh_purchase_location(decision, previous, question):
    """Drop a copied location only on independent searches without a location reference."""
    from app.answers.area_comparison import areas_in
    from app.answers.plan_scope import referenced_area
    from app.answers.query_rewrite import named_location

    place = previous.get("place")
    if (not place or decision.get("task_relation") != "new" or decision.get("requested_action") != "search"
            or decision.get("subject") in {"named_project", "shown_projects"} or decision.get("project")
            or decision.get("result_positions") or decision.get("areas_add") or decision.get("areas_remove")
            or decision.get("place") and decision["place"].casefold() != place.casefold()):
        return decision
    edits = decision.get("constraints") or ()
    entities = decision.get("entities") or ()
    if (place.casefold() in question.casefold()
            or any(c.get("field") == "area" and (c.get("operation") not in {"keep", "set"}
                    or (c.get("value") or place).casefold() != place.casefold()) for c in edits)
            or any(e.get("kind") == "area" and (e.get("role") == "exclude"
                    or (e.get("name") or "").casefold() != place.casefold()) for e in entities)):
        return decision
    named = areas_in(question)
    if named or named_location(question) or referenced_area(question, decision, previous, named):
        return decision
    return {**decision, "place": "Dubai", "scope": "fresh", "subject": "area",
            "constraints": [c for c in edits if c.get("field") != "area"],
            "entities": [e for e in entities if e.get("kind") != "area"]}


async def _execute_plan_action(question, components, decision, *, input_question=None):
    """Run the planner's action. A place or project name with no exact match is first matched to its stored label
    (exact SQL, then pgvector checked by spelling: app/retrieval/name_resolver.py), and the answer says so."""
    from app.retrieval.name_resolver import correct_plan, correction_note

    if isinstance(decision, dict) and os.getenv("ACOT_VECTOR_NAMES", "1").strip().lower() not in {"0", "false", "no"}:
        try:
            decision = await asyncio.to_thread(correct_plan, decision)
        except Exception:
            logging.getLogger("acot.validation").warning("name resolver failed", exc_info=True)
    result = await _execute_plan_action_inner(question, components, decision, input_question=input_question)
    note = correction_note(decision, input_question or question) if isinstance(decision, dict) else ""
    if note and isinstance(result, dict) and isinstance(result.get("fast_answer"), str) and result["fast_answer"]:
        result["fast_answer"] = note + result["fast_answer"]
    return result


async def _execute_plan_action_inner(question, components, decision, *, input_question=None):
    """Run a validated action directly when its existing executor accepts the scope."""
    from app.answers.intent_route import _property_type_from_text
    from app.answers.turn_resolve import contextual_market_resolution, state_updates_from_resolution
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.retrieval.propai_catalog import exact_catalog_area, exact_sales_area
    from app.answers.plan_scope import (normalize_scope_slots, normalize_sale_operation, date_scope,
                                        carry_task_scope, referenced_purchase_cap, same_sale_page_scope, project_page_reference,
                                        SALE_AGGREGATES, SALE_ORDERS)
    from app.answers.semantic_contract import normalize_subject

    memory = components["conversation_memory"]
    raw_request = input_question or question
    decision = normalize_subject(normalize_sale_operation(decision))
    if decision.get("requested_action") == "agents" and decision.get("task_relation") != "new":
        # "What is their BRN?" right after agent cards: answer from the cards the buyer saw.
        if (shown_agents := await asyncio.to_thread(_shown_agents_followup, raw_request, memory)) is not None:
            shown_agents["action_status"] = "verified"
            return shown_agents
    if (decision.get("subject") == "shown_projects" and decision.get("task_relation") != "new"
            and _COMMUNITY_PLAN_ASK.search(f"{raw_request} {decision.get('attribute') or ''}")):
        rows = _referenced_project_rows(memory, decision, raw_request)
        if rows and (planned := await asyncio.to_thread(_shown_payment_plans_turn, question, rows)) is not None:
            return planned
    if decision.get("_unresolved_cap"):
        turn = _fast_answer(question, "What purchase budget should I use for the yield ranking?")
        turn["action_status"] = "clarification"
        return turn
    if decision.get("_invalid_area_positions"):
        return _fast_answer(question, "Which communities from the displayed ranking would you like to use?")
    if decision.get("_rank_selection"):
        compared = _ranked_area_comparison(question, memory, decision)
        if compared is not None:
            return compared
    from app.answers.finance_calc import affordability_limits

    if limits := affordability_limits(raw_request):
        turn = await asyncio.to_thread(_income_affordability_turn, question, decision, limits)
        turn["verified_calculation"] = True
        turn["action_status"] = "verified"
        return turn
    turns = getattr(memory, "turns", None) or []
    ranked_area = (turns[-1].get("dld_ranked_area") or {}) if turns else {}
    if _uses_ranked_area_for_project_browse(decision, ranked_area, raw_request):
        if linked := await asyncio.to_thread(
            _ranked_area_project_list, question, ranked_area, limit=decision.get("record_limit") or 8,
        ):
            return linked
    if decision.get("requested_action") == "search":
        cohort = (turns[-1].get("project_market_comparison") or {}) if turns else {}
        if (cohort and not any(decision.get(field) for field in ("developer", "project", "budget_aed", "actions", "secondary_actions"))
                and not any(item.get("field") != "record_limit" and item.get("operation") != "keep"
                            for item in decision.get("constraints") or ())
                and decision.get("result_mode") != "advance"
                and decision.get("subject") in {None, "unspecified", "shown_projects"}
                and not (decision.get("place") or any(
                    item.get("name") and item["name"].casefold() in raw_request.casefold()
                    for item in decision.get("entities") or () if item.get("kind") in {"area", "project"}
                ))):
            from app.answers.area_comparison import areas_in

            if not await asyncio.to_thread(areas_in, raw_request):
                projects = cohort["projects"]
                details = [f"- **{row['name']}**" + (f" · {row['community']}" if row.get("community") else "")
                           for row in projects]
                verified = [row for row in projects if row.get("verified_sale_key")]
                turn = _fast_answer(question, "These are the projects from the latest comparison.\n\n" + "\n".join(details),
                                    projects=verified, question_type="search")
                turn["retrieval_result"]["_project_market_comparison"] = cohort
                turn["comparison_has_internal_evidence"] = bool(verified)
                record_evidence("scoped_project_market_comparison", {"scope": cohort, "operation": "display compared projects"})
                return turn
    if (decision.get("requested_action") == "sales_list" and decision.get("stat") in {"cheapest", "highest"}
            and not decision.get("sale_order")):
        decision = {**decision, "requested_action": "sales_stat"}
    if (decision.get("requested_action") == "data_freshness"
            and decision.get("requested_metric") == "latest_sale_record"
            and re.fullmatch(r"\s*(?:please\s+)?(?:show|list|give)\b[^.!?]*\b(?:sales|transactions)\s*[.!?]*",
                             raw_request, re.I)):
        decision = {**decision, "requested_action": "sales_list", "requested_metric": "recorded_sale_price"}
    if decision.get("requested_action") in {"sales_list", "sales_count", "sales_stat"}:
        active = (getattr(memory, "active_entities", None) or {}).get("project")
        prior_question = getattr(memory, "last_user_question", None) or ""
        # The current request can refer to the exact development just discussed,
        # even if the planner copied its parent area into the sales scope.
        if (active and active.casefold() in prior_question.casefold()
                and decision.get("subject") in {None, "area", "unspecified"}
                and re.search(r"\b(?:its|this (?:project|development|building)|that (?:project|development|building))\b", raw_request, re.I)
                and _last_turn_project_stub(raw_request, memory)):
            decision = {**decision, "subject": "named_project", "project": active, "task_relation": "switch",
                        "constraints": [item for item in decision.get("constraints") or () if item.get("field") != "area"]}
        beds = parse_bedrooms(raw_request)
        if len(beds) == 1:
            decision = {**decision, "beds": beds[0], "constraints": [
                *(item for item in decision.get("constraints") or () if item.get("field") != "bedrooms"),
                {"field": "bedrooms", "operation": "set", "value": str(beds[0])},
            ]}
        if decision.get("requested_action") == "sales_list" and (count := _REQUESTED_SALE_ROWS.search(raw_request)):
            token = count[1].casefold()
            quantity = int(token) if token.isdecimal() else _SALE_QUANTITIES[token]
            decision = {**decision, "record_limit": max(1, min(quantity, 15))}
    elif decision.get("requested_action") in {"search", "page_next"} and (count := _REQUESTED_PROJECT_ROWS.search(raw_request)):
        token = count[1].casefold()
        quantity = int(token) if token.isdecimal() else _SALE_QUANTITIES[token]
        decision = {**decision, "record_limit": max(1, min(quantity, 15))}
    try:
        decision = normalize_scope_slots(decision)
    except ValueError as exc:
        turn = _fast_answer(question, str(exc))
        turn["action_status"] = "clarification"
        return turn
    selected_community = False
    if decision.get("requested_action") == "search" and hasattr(memory, "get_dialogue_state"):
        from app.answers.buyer_context import bind_purchase_context

        state = memory.get_dialogue_state()
        if decision.get("task_relation") == "new" and state.get("place") and decision.get("place"):
            decision = await asyncio.to_thread(_fresh_purchase_location, decision, state, raw_request)
        areas = (state.get("last_result") or {}).get("communities") or []
        positions = decision.get("result_positions") or []
        if (state.get("action") == "recommend" and areas and positions
                and decision.get("subject") == "area" and not decision.get("result_page")
                and decision.get("task_relation") in {"switch", "continue", "review"}):
            if (len(positions) != 1 or type(positions[0]) is not int or not 1 <= positions[0] <= len(areas)):
                turn = _fast_answer(question, "Which recommended community should I search? " + ", ".join(areas))
                turn["action_status"] = "clarification"
                return turn
            selected_area = areas[positions[0] - 1]
            if decision.get("place") and decision["place"].casefold() != selected_area.casefold():
                turn = _fast_answer(question, f"Did you mean **{selected_area}**, or **{decision['place']}**?")
                turn["action_status"] = "clarification"
                return turn
            decision = {**decision, "place": selected_area, "task_relation": "continue", "result_positions": []}
        selected_community = (state.get("action") in {"recommend", "area_rank"} and decision.get("place") in areas
                              and decision.get("task_relation") in {"continue", "switch", "review"})
        decision = bind_purchase_context(decision, memory, state, raw_request)
        if (selected_community and state.get("search_budget_operator") in {"lt", "lte"}
                and state.get("budget_aed") and decision.get("budget_aed") == state["budget_aed"]
                and not any(c.get("field") == "budget_aed" and c.get("operation") != "keep"
                            for c in decision.get("constraints") or ())):
            decision = {**decision, "constraints": [
                *(c for c in decision.get("constraints") or () if c.get("field") != "budget_aed"),
                {"field": "budget_aed", "operation": state["search_budget_operator"], "value": str(state["budget_aed"])},
            ]}
    action = decision.get("requested_action")
    if action == "area_rank" and (
        decision.get("requested_metric") == "gross_yield"
        or decision.get("requested_metric") is None and decision.get("kind") == "best_yield"
    ):
        # The existing ranker covers Dubai apartments over the last 12 months.
        # Leave other scopes to the detailed DLD query instead of dropping filters.
        try:
            scope = normalize_scope_slots(decision, project_comparison=True)
        except ValueError as exc:
            return _fast_answer(question, str(exc))
        citywide = str(scope.get("place") or "Dubai").strip().casefold() == "dubai"
        apartments = {"apartment", "apartments", "flat", "flats"}
        for entity in scope.get("entities") or ():
            name = str(entity.get("name") or "").strip().casefold()
            if entity.get("role") != "target":
                citywide = False
            elif entity.get("kind") == "property_type":
                # Use the same studio/bedroom binding for entity and constraint representations.
                typed = normalize_scope_slots({"constraints": [
                    {"field": "property_type", "operation": "set", "value": name}
                ]}, project_comparison=True)
                if typed.get("home_type") not in apartments:
                    citywide = False
                if typed.get("beds") is not None:
                    if scope.get("beds") not in (None, typed["beds"]):
                        citywide = False
                    scope["beds"] = typed["beds"]
            elif entity.get("kind") != "area" or name != "dubai":
                citywide = False
        supported_filters = {"area", "bedrooms", "property_type", "months", "record_limit", "ready"}
        prior = (turns[-1].get("intent_attempt") or {}) if turns else {}
        if (decision.get("task_relation") == "continue" and prior.get("yield_cap")
                and prior.get("action") == "area_rank" and scope.get("home_type") in apartments):
            scope["constraints"] = [
                c for c in scope.get("constraints") or ()
                if not (c.get("field") == "property_type" and c.get("operation") == "keep"
                        and str(c.get("value")).casefold() in apartments)]
        budget = scope.get("budget_aed")
        # A completed-home cap applies to matched project/bedroom medians.
        ready = scope.get("ready")
        ready_edits = [c for c in scope.get("constraints") or () if c.get("field") == "ready"]
        if (ready is not None and type(ready) is not bool
                or ready and budget is not None and not (parse_budget_aed(raw_request) or any(
                    c.get("field") == "budget_aed" and str(c.get("value")) == str(budget)
                    for c in scope.get("constraints") or ()))
                or decision.get("ready") is not None and decision["ready"] is not ready
                or len(ready_edits) > 1 or scope.get("offplan_only") or _OFF_PLAN_ASK.search(raw_request)):
            return _fast_answer(question, "The yield ranking needs comparable sales and leases for the requested filters. "
                                "Please confirm the completion requirement and purchase price limit.")
        caps = [item for item in scope.get("constraints") or () if item.get("field") == "budget_aed"]
        quoted_cap = parse_budget_aed(raw_request)
        if (not citywide or scope.get("home_type") not in {None, *apartments}
                or scope.get("months") not in {None, 12}
                or any(scope.get(key) is not None for key in ("month", "year"))
                or len(caps) > 1 or any(c.get("operation") not in {"set", "lt", "lte"} for c in caps)
                or quoted_cap is not None and quoted_cap != budget
                or (budget is not None and (type(budget) is not int or budget <= 0
                    or budget != (decision.get("budget_aed") or quoted_cap)))
                or scope.get("project") or scope.get("developer")
                or scope.get("subject") in {"named_project", "shown_projects"}
                or any(item.get("field") not in supported_filters or item.get("operation") != "set"
                       for item in scope.get("constraints") or () if item.get("field") != "budget_aed")):
            return _fast_answer(question, "I couldn’t verify a rental-yield ranking for the requested filters.")
        turn = await asyncio.to_thread(_area_rank_turn, question, {
            "kind": "best_yield", "beds": scope.get("beds"), "limit": scope.get("record_limit"),
            "ready": ready,
            "budget_aed": budget, "exclusive": has_exclusive_price_cap(raw_request) or any(
                c["operation"] == "lt" for c in caps),
        })
        if turn and turn.get("_ranked_areas") and hasattr(memory, "set_dialogue_state"):
            rows = turn["_ranked_areas"]
            _forget_previous_task(memory)
            _reset_market_references(memory, None)
            memory.set_dialogue_state({
                "action": "area_rank", "place": "Dubai", "beds": scope.get("beds"), "budget_aed": budget,
                "ready_only": bool(ready), "limit": scope.get("record_limit") or 8, "source_question": raw_request,
                "last_result": {"metric": "gross_yield", "home_type": "apartment",
                                "operator": (turn.get("_yield_cap") or {}).get("operator", "lte"),
                                "communities": [r["place"] for r in rows],
                                "rows": [{k: float(v) if k in {"price", "rent", "yield_pct"} else v
                                          for k, v in r.items()} for r in rows]},
            })
        return turn
    if (action in {"page_next", "search"} and decision.get("task_relation") == "continue"
            and _EACH_PLACE_ASK.search(raw_request) and hasattr(memory, "get_dialogue_state")):
        size = decision.get("record_limit")
        each = await asyncio.to_thread(_search_each_area, question, memory,
                                       size if type(size) is int and 1 <= size <= 10 else 3)
        if each is not None:
            return each
    if (action in {"page_next", "search"} and decision.get("task_relation") == "continue"
            and hasattr(memory, "get_dialogue_state") and (bound := _handover_bound(raw_request))
            and memory.get_dialogue_state().get("action") == "search"):
        prior = memory.get_dialogue_state()
        _set_dialogue_state(memory, {**prior, "handover_years": {**(prior.get("handover_years") or {}), **bound},
                                     "exclude_names": [], "offset": 0, "last_result": None}, replace=True)
        return await asyncio.to_thread(
            _execute_search_from_state, question, memory, preserve_browse=True,
            constraint_note="I applied the handover filter to every project matching your search, not only the ones shown. "
                            "Projects without a recorded handover date are left out.",
        )
    if action == "page_next" and decision.get("task_relation") == "continue":
        prior = memory.get_dialogue_state()
        area_edit = decision.get("areas_add") or decision.get("areas_remove") or any(
            item["field"] == "area" and item["operation"] in {"add", "remove", "exclude"}
            for item in decision.get("constraints") or ()
        )
        if prior.get("action") == "search" and prior.get("catalog_areas") and area_edit:
            return await asyncio.to_thread(_edit_catalog_purchase_search, question, memory, decision, raw_request, prior)
    offplan_only, catalog_prefs = False, {}
    if action in {"search", "recommend"} or (action == "market_evidence" and decision.get("kind") == "community_shortlist"):
        from app.answers.intent_turns import catalog_preferences

        prior_search = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else None
        offplan_only, catalog_prefs = catalog_preferences(decision, prior_search)
        # A budgeted community shortlist needs catalogue examples, even when the
        # planner classifies its transport requirement as market evidence.
        if (action == "market_evidence" and catalog_prefs.get("metro") and decision.get("budget_aed")
                and decision.get("subject") == "area" and not decision.get("project")
                and not decision.get("actions") and not decision.get("secondary_actions")):
            action = "recommend"
            decision = {**decision, "requested_action": action, "route": "delegate", "information_source": "market"}
        if (decision.get("purpose") == "family_home" and decision.get("task_relation") == "new"
                and not decision.get("place") and not decision.get("project")
                and not any(e.get("role") == "exclude" for e in decision.get("entities") or ())):
            from app.answers.area_comparison import areas_in

            # The only area mentioned can be a workplace. Prefer nearby examples
            # without turning a destination into a mandatory purchase location.
            names = await asyncio.to_thread(areas_in, raw_request)
            if len(names) == 1:
                catalog_prefs["near_area"] = names[0]
    scoped_catalog = offplan_only or any(k in catalog_prefs for k in ("metro", "waterfront", "near_area"))
    if (action == "recommend" and not scoped_catalog and decision.get("kind") == "community_shortlist"
            and decision.get("subject") in {None, "area", "unspecified"}
            and str(decision.get("place") or "Dubai").casefold() == "dubai"
            and not any(decision.get(k) for k in ("developer", "project", "result_positions", "result_page", "months", "month", "year"))):
        from app.answers.buyer_context import property_type_value, purchase_context_values, residence_goal
        from app.answers.intent_turns import recommend_data_turn

        saved = purchase_context_values(getattr(memory, "buyer_context", None) or {})
        prior = (getattr(memory, "project_browse", None) or {}).get("scope") or {}
        edits = {e["field"]: e["operation"] for e in decision.get("constraints") or ()}
        try:
            scoped = normalize_scope_slots(decision, project_comparison=True)
        except ValueError as exc:
            turn = _fast_answer(question, str(exc))
            turn["action_status"] = "clarification"
            return turn
        goal = residence_goal(scoped.get("purpose") or scoped.get("goal")) or scoped.get("goal")
        home = property_type_value(scoped.get("home_type"))
        cap = scoped.get("budget_aed")
        strict = edits.get("budget_aed") == "lt" or has_exclusive_price_cap(raw_request)
        if edits.get("budget_aed") == "keep":
            state = memory.get_dialogue_state()
            current = state if state.get("action") in {"recommend", "search"} else prior
            basis = ((getattr(memory, "buyer_context", None) or {}).get("budget_basis") or {}).get("value")
            if saved.get("budget_aed") and re.search(r"all[- ]?in|including|inclusive", str(basis or ""), re.I):
                turn = _fast_answer(question, "Your budget includes fees. What purchase-price ceiling should I use for these communities?")
                turn["action_status"] = "clarification"
                return turn
            cap = saved.get("budget_aed") or current.get("budget_aed")
            strict = strict or (current.get("budget_aed") == cap and current.get("search_budget_operator") == "lt")
            if not cap:
                turn = _fast_answer(question, "What purchase budget should I use for the community shortlist?")
                turn["action_status"] = "clarification"
                return turn
        if not (
                set(edits) - {"area", "property_type", "purpose", "bedrooms", "budget_aed", "personal_budget_aed", "ready", "record_limit"}
                or any(op in {"remove", "exclude", "prefer", "gt", "gte"} for op in edits.values())
                or any(e.get("role") == "exclude" or (e.get("kind") in {"area", "project", "developer"}
                       and str(e.get("name")).casefold() != "dubai") for e in decision.get("entities") or ())
                or str(scoped.get("place") or "Dubai").casefold() != "dubai"
                or scoped.get("home_type") not in {None, "any"} and not home
                or scoped.get("purpose") == "rental_home" or scoped.get("buyer_context_hypothetical")
                or scoped.get("ready") is False and edits.get("ready") == "set"):
            route = {"intent": "recommend", "kind": "community_shortlist", "goal": goal, "purpose": scoped.get("purpose"),
                     "budget_aed": cap, "bedrooms": scoped.get("beds"), "ready_only": scoped.get("ready") is True,
                     "property_type": home,
                     "limit": scoped.get("record_limit"), "source_question": raw_request,
                     "search_budget_operator": "lt" if strict else "lte"}
            # Unconstrained family advice has its own evidence and formatter.
            # Keep the price-screened community executor for scoped requests.
            prior_family = memory.get_dialogue_state()
            continuing_family = (prior_family.get("kind") == "family_areas"
                                 and prior_family.get("action") == "recommend"
                                 and decision.get("task_relation") == "continue" and not goal)
            if ((goal == "family" or continuing_family) and not cap and not home and scoped.get("beds") is None
                    and scoped.get("ready") is None and (scoped.get("record_limit") or 5) <= 5
                    and not scoped.get("requested_metric") and not scoped.get("requested_metrics")
                    and not scoped.get("qualifiers") and not scoped.get("school")):
                route["kind"] = "family_areas"
                if prior_family.get("kind") == "family_areas" and (
                        continuing_family or decision.get("task_relation") == "continue"
                        or scoped.get("record_limit") and goal == "family"):
                    from app.answers.intent_route import family_area_focus

                    route["focus"] = family_area_focus(prior_family.get("source_question"))
            return await asyncio.to_thread(recommend_data_turn, raw_request, memory, route)
    if action == "search":
        multiple_areas = await asyncio.to_thread(_execute_multi_area_budget_search, question, memory, decision, raw_request)
        if multiple_areas is not None:
            return multiple_areas
    if action in {"recommend", "search"} and not selected_community:
        brief = await asyncio.to_thread(_recommend_from_buyer_requirements, raw_request, memory, decision)
        if brief is not None:
            return brief
    if action == "attribute" and decision.get("attribute") == "developer" and decision.get("subject") == "shown_projects" and not project_page_reference(raw_request):
        developers = await asyncio.to_thread(_developers_on_sales_page, raw_request, memory, decision)
        if developers is not None:
            return developers
    if action == "project_comparison" and decision.get("subject") == "shown_projects" and decision.get("requested_metric") == "median_sale_price_per_sqft":
        return await _displayed_space_value(raw_request, memory, decision)
    if action == "recommend" and decision.get("result_mode") == "advance":
        decision = {**decision, "requested_action": "page_next"}
        action = "page_next"
    # A lease comparison of the latest shortlist uses its project keys even if
    # the planner also repeats the parent community from the purchase scope.
    if _recommendation_rental_followup(memory, decision, raw_request):
        from app.retrieval.propai_catalog import RECOMMENDATION_RENT_MONTHS

        purchase_scope = memory.get_dialogue_state()
        saved_budget = purchase_scope.get("budget_aed")
        edits = []
        for edit in decision.get("constraints") or ():
            # The purchase cap determined the shortlist. It must never become
            # an annual lease cap or reset the exact projects being compared.
            if edit.get("field") == "budget_aed" and edit.get("operation") != "keep":
                if not saved_budget or str(saved_budget) != str(edit.get("value")):
                    return _fast_answer(question, "Would you like a new property shortlist at the revised purchase budget, or rental evidence for the existing projects?")
                continue
            if (edit.get("field") == "ready" and edit.get("operation") == "set"
                    and str(edit.get("value")).casefold() == str(purchase_scope.get("ready_only")).casefold()):
                continue  # An unchanged purchase requirement is not a lease filter.
            edits.append(edit)
        decision = {**decision, "subject": "shown_projects", "constraints": edits,
                    "evidence_sources": list(dict.fromkeys([*(decision.get("evidence_sources") or ()), "leases"]))}
        if decision.get("requested_metric") == "rental_evidence":
            decision["requested_metric"] = "rental_contract_count"
        if (not any(decision.get(key) is not None for key in ("month", "year", "months"))
                and not any(edit.get("field") in {"month", "year", "months", "from_date", "to_date"} for edit in edits)
                and any(row.get("median_rent_aed") for row in _active_projects(memory))):
            from app.answers.sales_window import asks_all_time, sales_window

            if not sales_window(raw_request, default_recent=False) and not asks_all_time(raw_request):
                decision["months"] = RECOMMENDATION_RENT_MONTHS
    one_latest_record = (action == "data_freshness" and (decision.get("project") or decision.get("place"))
                         and _LATEST_SALE_ASK.search(raw_request) and _SHOW_SALE_RECORD_ASK.search(raw_request)
                         and not re.search(r"\b(?:each|these|those|all|every|both)\b", raw_request, re.I))
    comparison = None if one_latest_record else await _scoped_project_market_comparison(raw_request, memory, decision)
    if comparison is not None:
        return comparison
    if action == "recommend" and (decision.get("subject") in {"shown_projects", "named_project"}
                                   or decision.get("result_positions") or decision.get("result_page")):
        from app.answers.buyer_context import bind_purchase_context, residence_goal

        projects = _referenced_project_rows(memory, decision, raw_request)
        if not projects:
            project = decision.get("project")
            # "Which project suits a family (in Arjan)?" with no cards to point at: search the project knowledge
            # store before asking the buyer to pick cards that were never shown.
            if not project and (knowledge := await _knowledge_turn(raw_request, memory, components)) is not None:
                return knowledge
            message = (f"I couldn’t match **{project}** to a verified option in this shortlist. Which project card should I evaluate?"
                       if project else "Which displayed projects should I evaluate? I couldn’t identify the requested selection.")
            turn = _fast_answer(question, message)
            turn["action_status"] = "clarification"
            return turn
        current = memory.get_dialogue_state()
        browse = getattr(memory, "project_browse", None) or {}
        prior = browse.get("scope", current) if decision.get("result_page") or current.get("action") not in {"search", "recommend"} else current
        bound = bind_purchase_context({**decision, "subject": "unspecified", "task_relation": "continue"}, memory, prior, raw_request)
        edits = {item["field"]: item for item in decision.get("constraints") or ()}
        scope = {**prior, "action": "recommend"}
        for field, slot, saved in (("bedrooms", "beds", "beds"), ("budget_aed", "budget_aed", "budget_aed"),
                                   ("property_type", "home_type", "search_property_type"), ("ready", "ready", "ready_only")):
            if edits.get(field, {}).get("operation") == "clear":
                scope.pop(saved, None)
            elif bound.get(slot) is not None:
                scope[saved] = bound[slot]
        if decision.get("budget_aed") is not None or edits.get("budget_aed", {}).get("operation") == "clear":
            scope["search_budget_operator"] = edits.get("budget_aed", {}).get("operation") or ("lt" if has_exclusive_price_cap(raw_request) else "lte")
        if any(decision.get(slot) is not None for slot in ("year", "month", "months")) or any(
                field in edits and edits[field].get("operation") != "keep" for field in ("from_date", "to_date")):
            return _fast_answer(question, "I can evaluate the displayed shortlist on its verified evidence. For the requested dates, I can check recorded sales or registered leases for those projects.")
        goal = residence_goal(decision.get("purpose")) or decision.get("goal") or bound.get("goal")
        if goal not in {"family", "invest", "budget", "afford", "ready", "compare", "open_buy"}:
            goal = residence_goal(goal) or prior.get("goal")
        return await asyncio.to_thread(_shortlist_recommend_turn, raw_request, memory, project_rows=projects,
                                       scope=scope, requested_goal=goal, record_limit=decision.get("record_limit"))
    if action == "recommend":
        from app.answers.buyer_context import residence_goal
        from app.answers.intent_turns import recommend_data_turn
        from app.answers.turn_resolve import contextual_market_resolution

        resolution = contextual_market_resolution(raw_request, memory, decision)
        if resolution:
            route = _route_from_turn_resolution(resolution, question=raw_request)
            if scoped_catalog:
                route.update(offplan_only=offplan_only, search_preferences=catalog_prefs, record_limit=decision.get("record_limit"),
                             community_examples=decision.get("subject") == "area" or decision.get("kind") == "community_shortlist")
            place = route.get("subject")
            citywide = not place or place.casefold() == "dubai"
            goal = residence_goal(decision.get("purpose")) or decision.get("goal")
            if scoped_catalog and decision.get("kind") not in {"split", "ready_offplan", "yield_areas", "afford"}:
                route["kind"] = "filtered"
            elif decision.get("kind") in {"family_areas", "open_best", "cheapest", "afford", "split", "ready_offplan", "yield_areas"}:
                route["kind"] = decision["kind"]
            elif citywide and goal == "family" and route.get("bedrooms") is None:
                route["kind"] = "family_areas"
            elif citywide and not any(route.get(key) is not None for key in (
                    "budget_aed", "bedrooms", "ready_only")) and route.get("property_type") in (None, "any"):
                route["kind"] = "open_best"
            reply = await asyncio.to_thread(recommend_data_turn, raw_request, memory, route)
            if reply is not None:
                return reply
    if action == "page_next":
        size = _explicit_page_size(raw_request) or _explicit_page_size(decision.get("canonical_question"))
        if size is not None:
            decision = {**decision, "record_limit": size}
    from app.answers.compound_inputs import supplied_scenario, covers_action

    browse = getattr(memory, "project_browse", None)
    if browse and action == "page_next" and hasattr(memory, "get_dialogue_state"):
        current = memory.get_dialogue_state()
        saved = browse["scope"]
        if current.get("action") == "search" and saved.get("catalog_areas") and (
            current.get("place"), current.get("catalog_areas")
        ) != (saved.get("place"), saved["catalog_areas"]):
            browse = None
    excluded_projects = [item.get("name") for item in decision.get("entities") or ()
                         if item.get("kind") == "project" and item.get("role") == "exclude" and item.get("name")]
    excluded_projects.extend(edit.get("value") or "" for edit in decision.get("constraints") or ()
                             if edit.get("field") == "project" and edit.get("operation") == "exclude")
    active_project_search = (action == "search" and decision.get("task_relation") == "continue"
                             and bool(excluded_projects))
    catalog_next = (action == "page_next" and decision.get("subject") != "named_project"
                    and (decision.get("subject") == "shown_projects" or
                         memory.get_dialogue_state().get("action") == "search"))
    if browse and (active_project_search or catalog_next):
        from app.answers.plan_scope import requested_scope_is_unchanged

        saved = browse["scope"]
        pages = browse["pages"][browse.get("cursor_start", 0):]
        already_shown = {row["name"].strip().casefold() for page in pages for row in page if row.get("name")}
        # The cursor already excludes these rows. Only consume exclusions
        # that are provably redundant within the current filter generation.
        if pages and all(name.strip().casefold() in already_shown for name in excluded_projects):
            paging = {**decision, "constraints": [
                edit for edit in decision.get("constraints") or ()
                if not (edit.get("field") == "project" and edit.get("operation") == "exclude")]}
        else:
            paging = None
        if paging and requested_scope_is_unchanged(paging, saved):
            size = decision.get("record_limit")
            # Reuse the query that produced the cards, including its exclusions.
            memory.set_dialogue_state(saved)
            return await asyncio.to_thread(_execute_search_from_state, question, memory, more=True,
                                           page_size=size if type(size) is int and 1 <= size <= 15 else None)

    if action == "repeat_answer":
        last = next(iter(reversed(getattr(memory, "turns", None) or [])), {})
        answer = last.get("answer")
        turn = _fast_answer(question, answer or "There is no earlier answer in this conversation to repeat.")
        turn.update(advice_kind="recall", repeat_answer=bool(answer),
                    action_status="verified" if answer else "clarification")
        return turn

    if action == "page_next":
        from app.answers.plan_scope import requested_scope_is_unchanged

        state = memory.get_dialogue_state()
        if not requested_scope_is_unchanged(decision, state):
            return _fast_answer(question, "Should I continue the current results or start a new list with the changed filters?")
        size = decision.get("record_limit")
        page_size = size if type(size) is int and 1 <= size <= 15 else None
        if state.get("action") in {"sales_list", "sales_count", "sales_stat"} and state.get("displayed_sales"):
            # An explicit latest-N request starts at the head of the same
            # ordered set. An explicit request for more retains the cursor.
            from app.answers.intent_route import wants_more_results
            newest = re.search(rf"\b({_PAGE_QUANTITY})\s+(?:latest|most recent|newest)\s+"
                               r"(?:registered\s+|recorded\s+)?(?:sales|transactions|deals)\b", raw_request, re.I)
            first_size = _parse_sale_limit(raw_request)
            if newest:
                token = newest[1].casefold()
                first_size = min(15, int(token) if token.isdecimal() else _SALE_QUANTITIES[token])
            if (first_size and state["action"] == "sales_list"
                    and state["displayed_sales"].get("order") in {None, "newest"}
                    and not re.search(r"\b(?:next|another|following|more|additional)\b", raw_request, re.I)
                    and not _explicit_page_size(raw_request) and not wants_more_results(raw_request)):
                turn = await asyncio.to_thread(_execute_sales_from_state, question, memory,
                                               strict_scope=True, page_size=first_size)
                turn["_resolved_sales_plan"] = dict(
                    decision, requested_action="sales_list", route="area_sales", result_mode="start",
                    record_limit=first_size, sale_order="newest", standalone_question=raw_request,
                    order_evidence=(newest or _LAST_N_SALES.search(raw_request))[0],
                )
                return turn
            cursor = state["displayed_sales"].get("next_offset", state.get("offset"))
            return await asyncio.to_thread(_execute_sales_from_state, question, memory, more=True,
                                           strict_scope=True, page_size=page_size, cursor=cursor)
        if (state.get("action") == "search" and state.get("exclude_names") and not excluded_projects
                and decision.get("subject") != "named_project" and "sales" not in (decision.get("evidence_sources") or ())):
            return await asyncio.to_thread(_execute_search_from_state, question, memory, more=True,
                                           page_size=page_size)
        if state.get("action") == "recommend" and state.get("exclude_names"):
            return await asyncio.to_thread(_execute_recommend_from_state, question, memory, more=True)
        return _fast_answer(question, "I don’t have a saved page to continue for this request. Which results should I show?")

    if decision.get("route") in {"brief_new", "brief_edit", "brief_check", "brief_read", "brief_draft"}:
        from app.answers.buyer_brief import apply_brief_resolution

        reply = await asyncio.to_thread(apply_brief_resolution, input_question or question, memory, decision)
        if reply is not None:
            turn = _fast_answer(question, reply)
            turn["advice_kind"] = "recall"
            return turn

    if (action in _ENGINE_ACTIONS and decision.get("subject") != "shown_projects" and not decision.get("result_positions")
            and os.getenv("ACOT_QUERY_ENGINE_FIRST", "1").strip().lower() not in {"0", "false", "no"}):
        engine_turn = await _query_engine_turn(question, memory, decision)
        if engine_turn is not None:
            return engine_turn

    # The planner decided this asks about the projects on screen: answer it from those cards, in any wording or
    # language, before any phrase-matching handler. Code checks every figure and name; if the cards cannot answer
    # it, the existing paths below still run.
    if (decision.get("subject") == "shown_projects" and action not in {"page_next", "search", "recommend", "project_detail"}
            and not decision.get("result_page")):
        from app.answers.shown_results import answer as answer_from_shown

        if (shown := await answer_from_shown(_llm_client_from(memory, components), input_question or question, memory)):
            turn = _fast_answer(question, shown)
            turn["advice_kind"] = "shown_results"
            turn["action_status"] = "verified"
            return turn

    # The planner already resolved what a follow-up points at ("the second one", "there"). A detail the saved
    # cards cannot answer goes to the normal answer path for that target instead of asking the user again.
    resolved_other_detail = (action == "attribute" and decision.get("attribute") not in _SHOWN_CARD_ATTRIBUTES
                             and bool(decision.get("entities") or decision.get("result_positions")))
    if (action in {"project_comparison", "attribute"} and decision.get("subject") == "shown_projects"
            and not resolved_other_detail):
        from app.answers.plan_scope import (CARD_SALES_METRICS, normalize_card_sales_metric, project_page_reference,
                                            requested_scope_is_unchanged, select_displayed_candidates, shown_comparison_keeps_scope)

        metrics = decision.get("requested_metrics") or ()
        metric = normalize_card_sales_metric(decision.get("requested_metric"), metrics)
        if action == "project_comparison" and metrics and metric not in CARD_SALES_METRICS:
            return _fast_answer(question, "The saved cards support comparison by recorded median price and sales count. I couldn’t verify the other requested measures for that group.")
        decision = {**decision, "requested_metric": metric}
        page = decision.get("result_page") or project_page_reference(raw_request)
        options = None
        if page is not None:
            pages = browse["pages"] if browse else []
            if type(page) is not int or not 1 <= page <= len(pages):
                return _fast_answer(question, f"I don’t have project list {page} in this conversation. Which displayed projects should I use?")
            options = pages[page - 1]
        options = _referenced_project_rows(memory, decision, raw_request, options=options)
        project_constraints = [item for item in decision.get("constraints") or ()
                               if item.get("field") == "project" and item.get("operation") != "keep"]
        if project_constraints:
            available = options
            verified = [item["value"] for item in project_constraints
                        if item.get("operation") in {"set", "add"} and item.get("value")]
            if len(verified) == len(project_constraints) and select_displayed_candidates(available, verified, []):
                decision = {**decision, "constraints": [item for item in decision["constraints"] if item.get("field") != "project"]}
        saved_scope = browse["scope"] if page is not None else memory.get_dialogue_state()
        if action == "attribute":
            attribute = decision.get("attribute")
            available = options
            if attribute not in _SHOWN_CARD_ATTRIBUTES or not available:
                return _fast_answer(question, "Which displayed projects and which project detail should I use?")
            if not requested_scope_is_unchanged(decision, saved_scope):
                return _fast_answer(question, "I couldn’t verify that project detail with the additional filters for the displayed results.")
            if attribute == "developer":
                available = [{**row, "developer_name": row.get("developer_name") or row.get("developer")} for row in available]
            return _shown_attribute_response(question, memory, {}, time.perf_counter(), None,
                                             project_rows=available, attribute=attribute)
        if shown_comparison_keeps_scope(decision, saved_scope):
            limit = decision.get("record_limit")
            compared = await asyncio.to_thread(
                _compare_shown_turn, question, memory, understood=True,
                record_limit=limit if type(limit) is int and 2 <= limit <= 20 else None,
                project_rows=options,
                selected_display=True,
                sales_metric=metric if metric in CARD_SALES_METRICS else None,
            )
            if compared is not None:
                return compared
            if len(options or ()) < 2 and saved_scope.get("action") in {"search", "recommend"} and saved_scope.get("place"):
                # "Which of these…?" after a project search that showed nothing (or one project): say so plainly.
                place = saved_scope.get("place") or ""
                kind = saved_scope.get("search_property_type") or saved_scope.get("home_type") or ""
                what = " ".join(bit for bit in (f"{kind}s" if kind and kind != "any" else "projects",
                                                 f"in {place}" if place else "") if bit)
                shown = ("found no matching projects" if not options else
                         f"showed only one project (**{options[0].get('name') or 'one project'}**)")
                turn = _fast_answer(question, f"Your last search for {what} {shown}, so there is nothing to compare or rank. "
                                              f"I can rank all projects{' in ' + place if place else ''} by recorded sales instead, "
                                              "or search again with a different home type or area.")
                turn["action_status"] = "clarification"
                return turn
            return _fast_answer(
                question,
                "Which projects should I compare? I need at least two project names for a side-by-side comparison.",
            )
        return _fast_answer(question, "I couldn’t verify the requested comparison with those additional criteria for the displayed projects.")

    # The full buyer message owns the operands; the action quote is a label.
    if action == "calculate" or (action in {"area_comparison", "project_comparison", "market_evidence", "attribute"}
                                 and decision.get("information_source") != "conversation"):
        scenario = supplied_scenario(input_question or question)
        if scenario and covers_action(scenario[0], question):
            if action == "calculate" or scenario[0] == "unit_area":
                turn = _fast_answer(question, scenario[1])
                turn.update(verified_calculation=True, action_status="verified", advice_kind="calc",
                            verified_scenario_family=scenario[0])
                return turn
    # Typed leaves use semantic operand roles rather than question templates.
    from app.answers.semantic_contract import calculation_clarification, typed_calculation

    typed = typed_calculation(decision.get("_verbatim_question") or input_question or question, decision)
    if typed and typed.answer:
        turn = _fast_answer(question, typed.answer)
        turn.update(verified_calculation=True, action_status="verified", advice_kind="calc",
                    execution_contract="typed_calculation")
        if decision.get("calculation") == "typed_noi" and re.search(r"Net yield on total acquisition cost of AED", typed.answer):
            turn["covered_total_cost_yield"] = True
        return turn

    contextual = await _contextual_analysis_turn(question, components, decision)
    if contextual is not None:
        return contextual
    if action == "project_comparison":
        compared = await _two_area_analysis_turn(question, memory, components, decision=decision)
        if compared is not None:
            return compared
        return await asyncio.to_thread(_named_project_comparison_from_plan, question, decision)
    # A validated specialist action owns its retrieval and rendering. Keep the
    # semantic planner for unfamiliar wording and independently requested actions.
    if not decision.get("secondary_actions") and not decision.get("actions"):
        metric = str(decision.get("requested_metric") or "").removeprefix("annual_")
        if action == "area_comparison" and metric in {
            "net_income", "net_rental_income", "net_operating_income", "net_yield",
        }:
            turn = await _two_area_analysis_turn(question, memory, components, decision=decision)
            if turn is not None:
                return turn
        if (action == "search" and decision.get("project")) or (
                action in {"project_detail", "attribute"} and decision.get("subject") == "named_project"):
            from app.retrieval.project_hyde import is_project_content_question

            project = decision.get("project")
            if (isinstance(project, str) and project.strip()
                    and (project.casefold() in question.casefold() or _focused_project_reference(memory, decision, raw_request))
                    and (action in {"project_detail", "search"} or is_project_content_question(question))):
                turn = await _named_project_turn(question, memory, components, decision=decision)
                if turn is not None:
                    return _keep_search_scope(turn, memory, project)
                if action == "project_detail":
                    from app.answers.project_facts import project_choice
                    from app.retrieval.propai_catalog import exact_project_candidates

                    candidates = await asyncio.to_thread(exact_project_candidates, project)
                    if not candidates:
                        catalog_turn = await asyncio.to_thread(_catalog_only_project_turn, question, project)
                        return catalog_turn or _fast_answer(question, f"I couldn’t verify a project record for **{project}**.")
                    chosen, clarification, _ = await asyncio.to_thread(project_choice, question, candidates)
                    if chosen:
                        return _keep_search_scope(
                            await asyncio.to_thread(_project_detail_turn, question, memory, chosen["name"], chosen.get("catalog_key")),
                            memory, chosen["name"])
                    return _fast_answer(question, clarification or f"Which community should I use to identify **{project}**?")
    if action == "calculate":
        from app.answers.finance_calc import (VerifiedCalculation, VerifiedYieldCheck, verified_finance_answer,
                                              verify_buyer_calculation, strategy_comparison, _SCENARIO_FIELDS)

        original = input_question or question
        scenario_update = {}
        if decision.get("calculation") == "rental_return_scenario":
            from app.answers.finance_calc import _aed, rental_return_scenario, unqualified_rental_amount

            answer = rental_return_scenario(decision.get("_verbatim_question") or original, decision,
                                            getattr(memory, "finance_scenario", None), update=scenario_update)
            if answer is None:
                if (decision.get("task_relation") == "new" and
                        (rent := unqualified_rental_amount(decision.get("_verbatim_question") or original)) is not None):
                    turn = _fast_answer(question, f"Is the {_aed(rent)} rent monthly or annual? "
                                        "That period determines the collected rent, NOI and yield.")
                    turn.update(action_status="clarification", advice_kind="calc",
                                execution_contract="rental_return_rent_period_required")
                    return turn
                turn = _fast_answer(question, "Please confirm the purchase price, rent and its period, "
                                    "annual operating costs, and vacancy duration. For an adjustment, include "
                                    "the amount and whether it increases or decreases the previous figure.")
                turn.update(action_status="clarification", advice_kind="calc",
                            execution_contract="rental_return_inputs_unverified")
                return turn
        elif decision.get("calculation") in _SCENARIO_FIELDS:
            answer = await asyncio.to_thread(strategy_comparison, decision.get("_verbatim_question") or original,
                                             decision, getattr(memory, "finance_scenario", None), update=scenario_update)
        elif decision.get("calculation"):
            answer = verify_buyer_calculation(original, decision)
            if not isinstance(answer, VerifiedCalculation):
                answer = verified_finance_answer(original, memory)
        else:
            answer = verified_finance_answer(original, memory)
        if isinstance(answer, VerifiedCalculation):
            turn = _fast_answer(question, answer)
            if scenario_update:
                turn["_strategy_update"] = scenario_update
            if decision.get("calculation") == "rental_return_scenario":
                # Vacancy is an annual income assumption for this calculation.
                # The generic availability note belongs to live-listing requests.
                turn["advice_kind"] = "calc"
                turn["execution_contract"] = "rental_return_scenario"
            turn["verified_calculation"] = True
            if isinstance(answer, VerifiedYieldCheck):
                turn["covered_evidence_family"] = "quoted_yield_check"
            turn["action_status"] = "verified"
            return turn
        if typed and typed.issue and decision.get("task_relation") == "new":
            details = calculation_clarification(typed.issue)
            turn = _fast_answer(question, details or "I couldn’t verify which figures to use in this calculation. "
                                "Please restate each figure with its role and unit.")
            turn.update(action_status="clarification", advice_kind="calc", execution_contract="typed_input_unverified",
                        execution_issue=typed.issue.partition(":")[0])
            return turn
    if action in {"calendar_date", "data_freshness"}:
        from app.answers.turn_resolve import contextual_freshness_decision, market_today

        decision = contextual_freshness_decision(decision, memory)
        original = input_question or question
        if (action == "data_freshness" and decision.get("requested_metric") in {None, "", "latest_sale_date"}
                and _LATEST_SALE_ASK.search(original)
                and (_SALE_RECORD_EVIDENCE_ASK.search(original) or _SHOW_SALE_RECORD_ASK.search(original))):
            decision = {**decision, "requested_metric": "latest_sale_record"}
        if action == "data_freshness" and decision.get("requested_metric") == "latest_sale_record":
            from app.answers.latest_sale_evidence import record_scope, render_record
            from app.retrieval.propai_catalog import exact_project_candidates, latest_sales

            place, project = decision.get("place"), decision.get("project")
            name = project or place
            if not name:
                return _fast_answer(question, "Which Dubai area or project should I check for the latest recorded sale?")
            today = market_today()
            completed_property = bool(re.search(r"\b(?:completed|ready|existing)[ -]+(?:properties|property|apartments?|homes?|villas?|buildings?)\b", original, re.I))
            if completed_property:
                decision = {**decision, "ready": True}
            try:
                filters = record_scope(decision, today)
            except ValueError as exc:
                return _fast_answer(question, str(exc))
            if project:
                candidates = await asyncio.to_thread(exact_project_candidates, project)
                if len(candidates) != 1 or not candidates[0].get("key"):
                    return _fast_answer(question, f"I couldn’t resolve one verified project for {project}.")
                filters["project_key"] = candidates[0]["key"]
            elif str(place).casefold() == "dubai":
                filters["place"] = "Dubai"
            else:
                area = await asyncio.to_thread(exact_catalog_area, place)
                if not area:
                    return _fast_answer(question, f"I couldn’t verify the requested area {place}.")
                filters.update(place=area[0], catalog_place_level=area[1])
            result = await asyncio.to_thread(latest_sales, limit=1, **filters)
            rows = result.get("sales") or []
            answer, evidence = render_record(name, rows[0] if rows else None, today, filters)
            if evidence and not filters["sales_scope"].get("status") and re.search(r"\bcompleted\s+(?:DLD\s+)?(?:sale|transaction)\b", original, re.I):
                answer += "\n\nI interpret completed sale here as a recorded transaction, not a filter for completed buildings. The record's development status is shown above; a completed-property-only search is a separate scope."
            turn = _fast_answer(question, answer)
            turn["action_status"] = "verified" if evidence else "unverified"
            if evidence:
                turn["structured_summary"]["data_freshness"] = evidence
                record_evidence("data_freshness", evidence)
            return turn
        if action == "data_freshness" and (decision.get("place") or decision.get("project")):
            from app.retrieval.propai_catalog import exact_project_candidates, latest_sales

            metric = decision.get("requested_metric") or ""
            place = decision.get("place")
            project = decision.get("project")
            filters = {}
            if "lease" not in metric and "rent" not in metric and "ingestion" not in metric and "refresh" not in metric:
                if project:
                    candidates = await asyncio.to_thread(exact_project_candidates, project)
                    if len(candidates) == 1 and candidates[0].get("key"):
                        filters["project_key"] = candidates[0]["key"]
                elif area := await asyncio.to_thread(exact_catalog_area, place):
                    filters.update(place=area[0], catalog_place_level=area[1])
            if str(place or "").casefold() == "dubai" and not project:
                return await asyncio.to_thread(_data_freshness_turn, question, True, metric=metric)
            name = project or place
            rows = (await asyncio.to_thread(latest_sales, limit=1, **filters)).get("sales") if filters else []
            sale_date = rows[0].get("date") if rows else None
            answer = (f"The latest recorded sale for **{name}** is dated **{sale_date}**." if sale_date else
                      f"I couldn’t verify the requested latest date for **{name}**.")
            if sale_date:
                from datetime import date

                try:
                    age = (market_today() - date.fromisoformat(str(sale_date)[:10])).days
                except (ValueError, TypeError):
                    age = None
                if age is not None and age >= 0:
                    answer += f" That is {age} calendar day{'s' if age != 1 else ''} before today's Dubai date."
                answer += " This is the recorded sale date, not the data ingestion date."
            turn = _fast_answer(question, answer)
            turn["action_status"] = "verified" if sale_date else "unverified"
            turn["structured_summary"]["data_freshness"] = {"latest_sale_date": sale_date, "place": name}
            record_evidence("data_freshness", turn["structured_summary"]["data_freshness"])
            return turn
        return await asyncio.to_thread(
            _data_freshness_turn, question, True, calendar_only=action == "calendar_date",
            metric=decision.get("requested_metric"),
        )
    if action == "chart":
        state = memory.get_dialogue_state()
        shown = state.get("displayed_sales") or {}
        constraints = {item["field"]: item.get("value") for item in decision.get("constraints") or ()
                       if item.get("operation") in {"set", "lt", "lte"}}
        checks = {
            "place": shown.get("place"), "beds": shown.get("bedrooms"), "year": shown.get("year"),
            "month": shown.get("month"), "months": (shown.get("window") or {}).get("months"),
            "budget_aed": shown.get("max_price"), "home_type": shown.get("property_type"),
        }
        explicit = {key: decision[key] if decision.get(key) is not None else
                    constraints.get({"place": "area", "beds": "bedrooms", "home_type": "property_type"}.get(key, key))
                    for key in checks}
        different = any(value is not None and str(value).casefold() != str(checks[key]).casefold()
                        for key, value in explicit.items())
        sale_prices = decision.get("requested_metric") in {"recorded_sale_price", "sale_price", "transaction_price"}
        if (different or not shown) and sale_prices:
            data = await _execute_plan_action(question, components, {**decision, "requested_action": "sales_list",
                                                                    "subject": "area"})
            if data is None or not (data.get("structured_summary") or {}).get("transactions"):
                turn = _fast_answer(question, "I couldn’t verify sale prices for the requested chart and filters.")
                turn["action_status"] = "unverified"
                return turn
        elif different and shown:
            turn = _fast_answer(question, "I couldn’t verify chart evidence within the requested scope.")
            turn["action_status"] = "unverified"
            return turn
        answer = await asyncio.to_thread(_chart_turn, question, memory, understood=True)
        if not (answer.get("structured_summary") or {}).get("chart"):
            answer["action_status"] = "clarification"
        return answer
    requested_metric = decision.get("requested_metric")
    if requested_metric == "market_activity" and action in {"area_market", "sales_list", "sales_count", "sales_stat"}:
        decision = {**decision, "requested_action": "sales_stat", "stat": "median"}
        action = "sales_stat"
    if action not in {"sales_count", "sales_list", "sales_stat", "search"}:
        return None
    statistic = {"average": "mean", "mean": "mean", "median": "median",
                 "cheapest": "cheapest", "highest": "highest"}.get(decision.get("stat"))
    if requested_metric in {"median_sale_price", "median_price", "typical_sale_price", "typical_selling_price"}:
        statistic = "median"
    elif requested_metric in {"mean_sale_price", "average_sale_price"} and not statistic:
        statistic = "mean"
    metrics = decision.get("requested_metrics") or ()
    extrema_record = statistic in {"cheapest", "highest"} and set(metrics) == {"recorded_sale_price"}
    if (action in {"sales_stat", "sales_count"} and metrics and not extrema_record
            and not set(metrics) <= (SALE_AGGREGATES.keys() | {"sale_count"})):
        return _fast_answer(question, "I couldn’t verify every requested measure from a single recorded-sales query. The measures may require separate scopes.")
    additional_stats = tuple(dict.fromkeys(SALE_AGGREGATES[metric] for metric in metrics
                                           if metric in SALE_AGGREGATES and SALE_AGGREGATES[metric] != statistic))
    if action == "sales_stat" and (
        not statistic or requested_metric not in {None, "recorded_sale_price", "sale_price", "median_sale_price", "average_sale_price", "median_price", "typical_sale_price", "typical_selling_price", "mean_sale_price", "market_activity"}
    ):
        return None
    if action in {"sales_list", "sales_count", "sales_stat"} and decision.get("subject") == "named_project":
        return await asyncio.to_thread(_planned_project_sales, raw_request, memory, decision,
                                       statistic=statistic, statistics=additional_stats)
    previous = memory.get_dialogue_state()
    resolved_sales_plan = None
    # A fresh plan can echo the last area's calendar scope as new "set"
    # edits. Check those copied values against the original turn before SQL.
    if (action in {"sales_count", "sales_list", "sales_stat"} and previous.get("place")
            and decision.get("scope") == "fresh" and decision.get("task_relation") in {"new", "switch"}
            and decision.get("subject") in {None, "area", "unspecified"}
            and not decision.get("project") and not decision.get("developer")
            and not any(e.get("kind") == "project" or e.get("role") == "exclude"
                        for e in decision.get("entities") or ())
            and all(c.get("operation") in {"set", "clear", "lt", "lte"} for c in decision.get("constraints") or ())
            and (decision.get("task_relation") == "new" or
                 (decision.get("result_mode") == "start" and decision.get("year") and previous.get("year")) or
                 any(c.get("operation") == "clear" for c in decision.get("constraints") or ()))):
        from app.answers.area_comparison import areas_in
        from app.answers.plan_scope import referenced_area
        from app.answers.query_rewrite import named_location
        from app.answers.sales_window import sales_window
        from app.answers.turn_resolve import market_today

        named = await asyncio.to_thread(areas_in, raw_request)
        independent = {**decision, "task_relation": "new"}
        if (not named and not named_location(raw_request)
                and not referenced_area(raw_request, independent, previous, named)
                and not _outside_dubai_market_reply(raw_request)
                and str(decision.get("place") or "").casefold() == previous["place"].casefold()
                and previous["place"].casefold() != "dubai"):
            decision = {**independent, "place": "Dubai", "subject": "area"}
            dropped = {"area"}
            if (previous.get("year") and decision.get("year")
                    and not sales_window(raw_request, default_recent=False, reference_date=market_today())):
                decision.update(month=None, year=None)
                dropped.update({"month", "year"})
            if previous.get("beds") == decision.get("beds") and not parse_bedrooms(raw_request):
                decision["beds"] = None
                dropped.add("bedrooms")
            if previous.get("sale_property_type") == decision.get("home_type") and not _property_type_from_text(raw_request):
                decision["home_type"] = None
                dropped.add("property_type")
            if previous.get("budget_aed") == decision.get("budget_aed") and not parse_budget_aed(raw_request):
                decision["budget_aed"] = None
                dropped.add("budget_aed")
            decision["entities"] = [e for e in decision.get("entities") or () if e.get("kind") not in dropped]
            decision["constraints"] = [c for c in decision.get("constraints") or () if c.get("field") not in dropped]
            resolved_sales_plan = dict(decision, standalone_question=raw_request)
    if (action in {"sales_count", "sales_list", "sales_stat"} and decision.get("task_relation") == "new"
            and previous.get("place") and not decision.get("place") and not decision.get("project")
            and decision.get("subject") in {None, "area", "unspecified"}
            and not any(e.get("kind") in {"area", "project"} for e in decision.get("entities") or ())
            and not any(c.get("field") == "area" for c in decision.get("constraints") or ())):
        from app.answers.area_comparison import areas_in
        from app.answers.clarify import _citywide_dubai_ask
        from app.answers.plan_scope import referenced_area
        from app.answers.query_rewrite import named_location

        outside = _outside_dubai_market_reply(raw_request)
        if outside:
            return _fast_answer(question, outside)
        named = await asyncio.to_thread(areas_in, raw_request)
        reference = referenced_area(raw_request, decision, previous, named)
        if reference:
            decision = {**decision, "place": reference, "subject": "area", "task_relation": "switch"}
        elif len(named) == 1:
            decision = {**decision, "place": named[0], "subject": "area"}
        elif not named and (_citywide_dubai_ask(raw_request) or
                            (decision.get("subject") == "unspecified" and not named_location(raw_request))):
            decision = {**decision, "place": "Dubai", "subject": "area"}
        else:
            turn = _fast_answer(question, "Which area should I check for sales, or should I use all of Dubai?")
            turn["action_status"] = "clarification"
            return turn
    scope = contextual_market_resolution(question, memory, decision)
    if (scope and action == "search" and scoped_catalog and not scope.get("place")
            and not decision.get("project") and not decision.get("areas_add")
            and not any(c.get("field") == "area" for c in decision.get("constraints") or ())):
        scope["place"] = "Dubai"
    if not scope or scope.get("subject") not in {"area", "unspecified"} or not scope.get("place"):
        return None
    carry = carry_task_scope(decision, previous)
    if action in {"sales_count", "sales_list", "sales_stat"} and previous.get("action") == "area_comparison" and decision.get("task_relation") == "continue":
        prior = previous.get("analysis_context") or {}
        if prior.get("scope") and scope.get("place"):
            carry = True
            for key in ("beds", "budget_aed", "month", "year", "sales_window"):
                if decision.get(key) is None and previous.get(key) is not None:
                    scope.setdefault(key, previous[key])
    if action == "search":
        is_reference, cap = referenced_purchase_cap(input_question or question, memory)
        if is_reference:
            if cap is None and carry and previous.get("search_budget_operator"):
                cap = previous.get("budget_aed")
            if cap is None:
                turn = _fast_answer(question, "Which earlier purchase price should I use as the maximum budget? I won’t search without your requested cap.")
                turn["action_status"] = "clarification"
                return turn
            scope["budget_aed"] = cap
            decision = {**decision, "constraints": [*(decision.get("constraints") or []),
                {"field":"budget_aed", "operation":"lt" if re.search(r"\b(?:below|under|less than)\b",question,re.I) else "lte", "value":str(cap)}]}
    requested_place = scope["place"]
    if scope.get("implicit_sales_place"):
        # An omitted semantic slot is not proof of no new location. Check the
        # original wording before using the previous verified area.
        outside = _outside_dubai_market_reply(input_question or question)
        if outside:
            return _fast_answer(question, outside)
        from app.answers.area_comparison import areas_in
        named = await asyncio.to_thread(areas_in, input_question or question)
        if not named and re.search(r"\b(?:across|throughout|all of|citywide in|entire)\s+(?:the city of\s+)?Dubai\b|\bDubai[- ]wide\b", input_question or question, re.I):
            named = ["Dubai"]
        if len(named) > 1 or (not named and len(previous.get("catalog_areas") or ()) > 1):
            return _fast_answer(question, "Which of these communities should I use for the sales figures, or should I compare them?")
        if named and named[0].casefold() != requested_place.casefold():
            requested_place = named[0]
            scope.pop("catalog_place_level", None)
            scope.pop("implicit_sales_place", None)
            # Do not carry a previous cohort into an independent named location.
            for key in ("beds", "budget_aed", "month", "year", "sales_window", "limit"):
                # The planner names these slots differently from dialogue state.
                field = {"limit": "record_limit", "sales_window": "months"}.get(key, key)
                if decision.get(field) is None:
                    scope.pop(key, None)
    if requested_place.casefold() == "dubai":
        area = ("Dubai", None)
    elif scope.get("catalog_place_level"):
        area = (requested_place, scope["catalog_place_level"])
    else:
        area = await asyncio.to_thread(exact_catalog_area if action == "search" else exact_sales_area, requested_place)
    if not area:
        return None
    constraints = {row["field"]: row for row in decision.get("constraints") or []}
    # Leave more specialized filters to their existing evidence handler.
    supported = {"area", "bedrooms", "budget_aed", "months", "month", "year", "from_date", "to_date", "ready", "property_type", "record_limit", "sale_segment"}
    if action == "search":
        supported.add("developer")
        if scoped_catalog:
            from app.answers.intent_turns import catalog_preferences

            # Consume only the edits that have corresponding catalogue evidence.
            constraints = {k: v for k, v in constraints.items()
                           if not (k in {"feature", "transport"} and catalog_preferences({"constraints": [v]})[1])
                           and not (k == "transport" and catalog_prefs.get("metro"))
                           and not (k == "purpose" and decision.get("purpose") == "family_home")}
    # An unchanged field is not an additional filter. Do not drop set/clear edits.
    if any(key not in supported and row.get("operation") != "keep" for key,row in constraints.items()) or any(row.get("operation") == "prefer" for row in constraints.values()):
        return None
    if any(row.get("operation") in {"exclude", "remove", "add"} for row in constraints.values()):
        return None
    property_type = scope.get("home_type") or decision.get("home_type")
    if not property_type and action in {"sales_count", "sales_list", "sales_stat"}:
        property_type = _property_type_from_text(question)
    if property_type in {"flat", "residential apartment"}:
        property_type = "apartment"
    if property_type == "studio":
        property_type = "apartment"
        scope["beds"] = 0
    if property_type and property_type not in {"apartment", "villa", "townhouse", "any"}:
        return None
    if action == "search" and (property_type == "townhouse" or property_type == "villa" and not scope.get("budget_aed")
                               or "recall" in (decision.get("secondary_actions") or [])):
        return None
    previous = memory.get_dialogue_state()
    scope["place"], scope["catalog_place_level"] = area
    updates = state_updates_from_resolution(scope)
    cap_op = constraints.get("budget_aed", {}).get("operation")
    if cap_op in {"increase", "decrease"} or (cap_op in {"gt", "gte"} and action != "search"):
        return None
    if cap_op in {"gt", "gte"} and updates.get("budget_aed") is None:
        try:
            updates["budget_aed"] = float(str(constraints["budget_aed"].get("value")).replace(",", ""))
        except (TypeError, ValueError):
            return None
    if scope.get("budget_aed") is not None:
        explicit_inclusive = _inclusive_cap_requested(raw_request)
        inferred_same_cap = (carry and scope["budget_aed"] == previous.get("budget_aed")
                             and parse_budget_aed(raw_request) is None and not explicit_inclusive
                             and not has_exclusive_price_cap(raw_request))
        if inferred_same_cap:
            updates["strict_budget"] = previous.get("strict_budget", False)
        elif cap_op in {"lt", "lte"}:
            updates["strict_budget"] = cap_op == "lt"
        else:
            updates["strict_budget"] = has_exclusive_price_cap(question)
    if cap_op == "clear":
        updates.update(budget_aed=None, strict_budget=False)
    if constraints.get("bedrooms", {}).get("operation") == "clear":
        updates["beds"] = None
    if action != "search":
        from app.answers.sales_window import sales_window
        from app.answers.turn_resolve import market_today

        carry_sales = (previous.get("action") in {"sales_count", "sales_list", "sales_stat", "area_comparison"}
                       and carry)
        if previous.get("action") == "search" and not parse_budget_aed(raw_request):
            updates.update(budget_aed=None, strict_budget=False)
        try:
            exact_dates = date_scope(question, decision, previous, carry=carry_sales)
        except (ValueError, TypeError, OverflowError) as exc:
            turn = _fast_answer(question, str(exc) or "Please confirm the exact start and end dates.")
            turn["action_status"] = "clarification"
            return turn

        window = sales_window(raw_request, default_recent=False, reference_date=market_today())
        if window.get("year"):
            updates.update(year=window["year"], month=window.get("month"))
        if not window.get("year") and type(scope.get("months")) is int and 1 <= scope["months"] <= 1200:
            window = {"months": scope["months"]}
        elif not window:
            if carry_sales:
                window = scope.get("sales_window") or {}
            if not window and not updates.get("year"):
                window = {"months": 3} if requested_metric == "market_activity" else sales_window(question)
        if window.get("months"):
            updates.update(year=None, month=None)
        updates["sales_window"] = window or None
        updates["sale_property_type"] = (property_type if property_type != "any" else None)
        if constraints.get("property_type", {}).get("operation") == "clear":
            updates["sale_property_type"] = None
        elif not property_type and carry_sales:
            updates["sale_property_type"] = previous.get("sale_property_type")
        sale_scope = {k: v for k, v in (previous.get("sales_scope") or {}).items()
                      if k in {"status", "repeat_sales"}} if carry_sales else {}
        if decision.get("ready") is True and (previous.get("action") != "search"
                or constraints.get("ready", {}).get("operation") == "set"):
            sale_scope["status"] = "Existing"
        from app.answers.latest_sale_evidence import apply_sale_segment
        segment = constraints.get("sale_segment") or {}
        if not apply_sale_segment(sale_scope, decision, constraints,
                                  f"{raw_request} {decision.get('canonical_question') or ''}"):
            turn = _fast_answer(question, "I can filter recorded sales by off-plan, ready or repeat sales, but not that "
                                          "transaction segment. Which of those should I use?")
            turn["action_status"] = "clarification"
            return turn
        if not segment and re.search(r"\b(?:resales?|secondary market)\b", decision.get("canonical_question") or input_question or question, re.I):
            # Defensive preservation of an explicit segment when the planner
            # omitted the typed filter. Do not infer negated or mixed segments.
            source_text = decision.get("canonical_question") or input_question or question
            if re.search(r"\b(?:not|exclude|excluding|without|except|primary|all sales|first sales?)\b", source_text, re.I):
                return _fast_answer(question, "Should I use recorded repeat sales only, or all recorded sales?")
            sale_scope["repeat_sales"] = True
        if exact_dates:
            sale_scope.update(exact_dates)
            updates.update(year=None, month=None, sales_window=None)
        if window.get("month") and not exact_dates:
            updates["sales_window"] = None
        updates["sales_scope"] = sale_scope or None
        if action == "sales_list" and decision.get("sale_order") in SALE_ORDERS:
            updates["sale_order"] = decision["sale_order"]
    if action == "search":
        from app.retrieval.propai_catalog import developers_in_question

        developer_edit = constraints.get("developer") or {}
        developer_op = developer_edit.get("operation")
        requested_developer = developer_edit.get("value") if developer_op == "set" else decision.get("developer")
        if carry and developer_op == "keep":
            updates["search_developers"] = previous.get("search_developers") or []
        elif requested_developer and developer_op != "clear":
            # Use the existing catalog resolver to verify the group in the buyer’s request.
            groups = await asyncio.to_thread(developers_in_question, decision.get("canonical_question") or raw_request)
            if not groups:
                return None
            updates["search_developers"] = groups
        elif carry and developer_op != "clear":
            updates["search_developers"] = previous.get("search_developers") or []
        updates["search_property_type"] = (None if constraints.get("property_type", {}).get("operation") == "clear" or property_type == "any"
            else property_type or (previous.get("search_property_type") if carry else None))
        updates["offplan_only"] = offplan_only
        updates["search_preferences"] = catalog_prefs
        # Keep exact cap semantics separately from the strict-budget boolean.
        operator = None
        if updates.get("budget_aed") is not None:
            prior_op = previous.get("search_budget_operator") if carry else None
            amount_changed = updates["budget_aed"] != previous.get("budget_aed")
            # A planner can encode an amount-only edit as either set or lte.
            # Never loosen a prior exclusive limit on a change of amount alone.
            if prior_op and (cap_op == "set" or (cap_op == "lte" and prior_op == "lt" and amount_changed)):
                if explicit_inclusive or re.search(
                    r"\b(?:no more than|maximum|or less|or lower|or equal to|includ(?:e|ing) (?:the )?"
                    r"(?:exact (?:price|amount)|limit|cap|boundary))\b|<=|≤", raw_request, re.I
                ):
                    operator = "lte"
                elif has_exclusive_price_cap(raw_request):
                    operator = "lt"
                else:
                    operator = prior_op
            elif property_type == "villa" and has_exclusive_price_cap(raw_request):
                operator = "lt"
            elif cap_op in {"lt", "lte"}:
                operator = cap_op
            elif has_exclusive_price_cap(question):
                operator = "lt"
            elif carry and cap_op in {None, "keep"}:
                operator = previous.get("search_budget_operator")
            if not operator and property_type == "villa":
                operator = "lte"
        if cap_op in {"gt", "gte"}:  # "above 10 million": a price floor, never a cap
            operator = cap_op
        updates["search_budget_operator"] = operator
        if operator in {"gt", "gte"}:
            updates["strict_budget"] = False
        elif updates["search_budget_operator"]:
            updates["strict_budget"] = True
        bound = _handover_bound(raw_request) or _handover_bound(decision.get("canonical_question") or "")
        if bound:
            updates["handover_years"] = bound
        elif carry:
            updates["handover_years"] = previous.get("handover_years")
    same_area = str(previous.get("place") or "").casefold() == area[0].casefold()
    if not same_area or action != previous.get("action"):
        # Recent transactions change the task, while the cards previously
        # shown for the same area remain available for a comparison.
        _reset_market_references(memory, area[0], preserve_cards=same_area and action in {
            "sales_list", "sales_count", "sales_stat",
        })
    displayed = previous.get("displayed_sales") or {}
    if action in {"sales_count", "sales_stat"} and carry and same_sale_page_scope(displayed, updates):
        updates["displayed_sales"] = displayed
        updates["limit"] = previous.get("limit")
    _set_dialogue_state(memory, updates, replace=True)
    if action == "search":
        if decision.get("search_ref") and carry:
            return await asyncio.to_thread(_execute_search_from_state, question, memory, preserve_browse=True)
        return await asyncio.to_thread(_execute_search_from_state, question, memory)
    if action == "sales_stat":
        size = decision.get("record_limit") if statistic in {"cheapest", "highest"} else None
        turn = await asyncio.to_thread(_execute_sales_from_state, question, memory, strict_scope=True, statistic=statistic,
                                      statistics=additional_stats, page_size=size if type(size) is int and 1 <= size <= 15 else None)
    else:
        turn = await asyncio.to_thread(_execute_sales_from_state, question, memory, strict_scope=True)
    if turn and resolved_sales_plan:
        turn["_resolved_sales_plan"] = resolved_sales_plan
    return turn


def _project_sales_clarification(memory, question, decision, statistic, statistics, *, matches=(), message=None):
    choices = list(matches) or [
        row for row in getattr(memory, "active_candidates", ())
        if row.get("entity_type") == "project" and row.get("name")
    ]
    if message is None:
        labels = list(dict.fromkeys(
            f"**{row['name']}**" + (f" in {place}" if (place := row.get("community") or row.get("master_project") or row.get("area")) else "")
            for row in choices
        ))
        message = "Which project’s recorded sales should I check?"
        if 1 < len(labels) <= 4:
            message += " " + " or ".join(labels) + "?"
    memory.pending_project_sales = {
        "question": question, "decision": decision, "statistic": statistic,
        "statistics": statistics, "matches": list(matches), "choices": choices,
    }
    turn = _fast_answer(question, message)
    turn["action_status"] = "clarification"
    return turn


def _project_sales_selection(reply, pending):
    from app.retrieval.place_lock import norm_place
    from app.retrieval.propai_catalog import catalog_only_project_candidates, exact_project_candidates

    name = " ".join(reply.strip(" .?!").split())
    if not name:
        return None
    # A community can disambiguate two registered projects with the same name.
    matches = pending["matches"]
    if matches:
        place = norm_place(name)
        selected = [
            row for row in matches
            if any(norm_place(row.get(field) or "") == place for field in ("master_project", "area", "community"))
        ]
        if len(selected) == 1:
            return selected
    shown = next((row["name"] for row in pending["choices"] if row["name"].casefold() == name.casefold()), None)
    if shown is None and not _BARE_AREA_NAME.fullmatch(name):
        return None
    name = shown or name
    return exact_project_candidates(name) + catalog_only_project_candidates(name) or None


def _planned_project_sales(question, memory, decision, *, statistic=None, statistics=(), selection=None,
                           shown_choices=()):
    """Ground a named sales reference before retrieving the matching project records."""
    from app.answers.plan_scope import date_scope, same_sale_page_scope
    from app.answers.project_facts import project_choice
    from app.answers.query_rewrite import has_exclusive_price_cap
    from app.answers.sales_window import sales_window
    from app.answers.turn_resolve import market_today
    from app.retrieval.propai_catalog import catalog_only_project_candidates, exact_project_candidates

    previous = memory.get_dialogue_state()
    comparison_scope = None
    from_display = selection is not None
    if selection is None and (focus := _focused_project_reference(memory, decision, question)):
        selection = [{"name": focus["name"], "key": focus["verified_sale_key"],
                      **({"building_name": focus["verified_building_name"]} if focus.get("verified_building_name") else {})}]
    entity = getattr(memory, "active_entities", {}).get("project") or (
        previous.get("place") if previous.get("sale_project_key") else None
    )
    names = [decision.get("project"), *(item.get("name") for item in decision.get("entities") or ()
                                        if item.get("kind") == "project" and item.get("role") in {"target", "reference"})]
    named = {name.strip() for name in names if isinstance(name, str) and name.strip().casefold() in question.casefold()}
    if not named and entity and decision.get("task_relation") in {"continue", "switch"}:
        references = {name.strip() for name in names if isinstance(name, str) and name.strip()}
        if not references or any(name.casefold() == entity.casefold() for name in references):
            named = {entity}
        elif len(references) == 1:
            matches = exact_project_candidates(next(iter(references)))
            if any(row["name"].casefold() == entity.casefold() for row in matches):
                named = {entity}
    if selection is None:
        if len(named) != 1:
            return _project_sales_clarification(memory, question, decision, statistic, statistics)
        project = named.pop()
        matches = exact_project_candidates(project) or catalog_only_project_candidates(project)
    else:
        project = selection[0]["name"]
        matches = selection
    chosen, clarification, _ = project_choice(question, matches) if matches else (None, None, [])
    if not chosen:
        return _project_sales_clarification(
            memory, question, decision, statistic, statistics, matches=matches,
            message=clarification or f"I couldn’t identify one recorded project for **{project}**. Which community or building should I use?",
        )
    key = chosen.get("key")
    if not key:
        name = chosen["name"]
        status = chosen.get("status_group") or chosen.get("development_status")
        answer = f"I couldn’t verify any recorded sales for **{name}**."
        if status:
            answer += f" Its registered status is **{status.capitalize()}**."
        alternatives = list(dict.fromkeys(row["name"] for row in shown_choices if row["name"].casefold() != name.casefold()))
        if len(alternatives) == 1:
            answer += f" If you meant **{alternatives[0]}**, say its full name and I’ll check the same sales request there."
            memory.pending_project_sales = {
                "question": question, "decision": decision, "statistic": statistic,
                "statistics": statistics, "matches": [], "choices": list(shown_choices),
            }
        turn = _fast_answer(question, answer)
        turn["action_status"] = "unverified"
        return turn
    constraints = {item["field"]: item for item in decision.get("constraints") or ()}
    supported = {"bedrooms", "budget_aed", "property_type", "record_limit", "months", "month", "year",
                 "from_date", "to_date", "ready", "sale_segment", "project"}
    if any((field not in supported and item.get("operation") != "keep")
           or item.get("operation") not in {"set", "keep", "lt", "lte", "clear"}
           for field, item in constraints.items()):
        return _fast_answer(question, f"I couldn’t verify the requested sales filters for **{project}**.")
    building_name = chosen.get("building_name")
    if not from_display and decision.get("task_relation") in {"continue", "switch", "review"}:
        turns = getattr(memory, "turns", None) or []
        last = turns[-1].get("project_market_comparison") if turns else None
        if last and any(row.get("verified_sale_key") == key and row.get("verified_building_name") == building_name
                        for row in last.get("projects") or ()):
            comparison_scope = last
    carry = (decision.get("task_relation") == "continue" and previous.get("sale_project_key") == key
             and (previous.get("sales_scope") or {}).get("building_name") == building_name)
    window = sales_window(question, default_recent=False, reference_date=market_today())
    if not window:
        if decision.get("year"):
            window = {"year": decision["year"], "month": decision.get("month")}
        elif decision.get("months"):
            window = {"months": decision["months"]}
        elif carry:
            window = previous.get("sales_window") or {key: previous[key] for key in ("year", "month") if previous.get(key)}
        else:
            window = sales_window(question)
    scope = {field: value for field, value in (previous.get("sales_scope") or {}).items()
             if carry and field in {"status", "repeat_sales"}}
    if comparison_scope and comparison_scope.get("sale_status"):
        scope["status"] = comparison_scope["sale_status"]
    if comparison_scope and not carry and not any(decision.get(k) for k in ("year", "month", "months")):
        dates = date_scope(question, decision, {"sales_scope": comparison_scope}, carry=True)
    else:
        dates = date_scope(question, decision, previous, carry=carry)
    if dates:
        scope.update(dates)
        window = {}
    if building_name:
        scope["building_name"] = building_name
    if decision.get("ready") is True:
        scope["status"] = "Existing"
    from app.answers.latest_sale_evidence import apply_sale_segment
    apply_sale_segment(scope, decision, constraints, f"{question} {decision.get('canonical_question') or ''}")
    project_name = chosen.get("name") or project
    cap = decision.get("budget_aed")
    cap_op = constraints.get("budget_aed", {}).get("operation")
    carried_cap = carry and (cap_op == "keep" or cap is None and cap_op != "clear")
    def inherited(slot, field, saved_field):
        operation = constraints.get(field, {}).get("operation")
        if operation == "clear":
            return None
        value = decision.get(slot)
        if comparison_scope and (operation == "keep" or value is None):
            return comparison_scope.get("home_type" if field == "property_type" else field, value)
        return previous.get(saved_field) if carry and (operation == "keep" or value is None) else value

    updates = {
        "action": decision["requested_action"], "source_question": question,
        "place": project_name, "sale_project_key": key,
        "beds": inherited("beds", "bedrooms", "beds"), "budget_aed": previous.get("budget_aed") if carried_cap else cap,
        "strict_budget": previous.get("strict_budget", False) if carried_cap else cap_op == "lt" or has_exclusive_price_cap(question),
        "sale_property_type": inherited("home_type", "property_type", "sale_property_type"), "limit": decision.get("record_limit"),
        "sale_order": decision.get("sale_order") if decision["requested_action"] == "sales_list" else None,
        "sales_scope": scope or None, "sales_window": window,
        "year": window.get("year"), "month": window.get("month"),
    }
    displayed = previous.get("displayed_sales")
    if carry and updates["action"] in {"sales_count", "sales_stat"} and same_sale_page_scope(displayed, updates):
        updates.update(displayed_sales=displayed, limit=previous.get("limit"))
    _set_dialogue_state(memory, updates, replace=True)
    return _execute_sales_from_state(question, memory, strict_scope=True, statistic=statistic, statistics=statistics)


def _named_project_comparison_from_plan(question, decision):
    """Resolve explicit plan entities before rendering the existing comparison table."""
    from app.retrieval.propai_catalog import agent_projects, exact_project_candidates

    source = question.casefold()
    names = list(dict.fromkeys(item["name"] for item in decision.get("entities") or ()
                               if item.get("kind") == "project" and item.get("role") in {"target", "reference"}
                               and item.get("name") and item["name"].casefold() in source))
    if len(names) < 2:
        return _fast_answer(question, "Which projects should I compare side by side?")
    if (decision.get("requested_metric") or decision.get("metric") or decision.get("qualifiers")
            or any(item.get("operation") != "keep" for item in decision.get("constraints") or ())):
        return _fast_answer(question, "I couldn’t verify comparable evidence for the requested criteria across those projects.")
    sides, projects, keys = [], [], set()
    for name in names:
        matches = exact_project_candidates(name)
        key = matches[0].get("catalog_key") if len(matches) == 1 else None
        if not key or key in keys:
            return _fast_answer(question, f"Please confirm the exact project for **{name}** so I can compare distinct properties.")
        rows, _total = agent_projects({"key": key}, limit=1)
        if not rows:
            return _fast_answer(question, f"I couldn’t verify comparison details for **{name}**.")
        keys.add(key)
        projects.extend(rows)
        sides.append({"entity_type": "project", "resolved_name": rows[0]["name"], "data": {"projects": rows}})
    comparison = _build_comparison({"comparison_entities": sides})
    if comparison is None:
        return _fast_answer(question, "I couldn’t verify comparable project details for those options.")
    turn = _fast_answer(question, comparison["answer"], projects=projects, question_type="comparison")
    turn["structured_summary"].update(comparison=True, comparison_view=comparison["sides"])
    return turn


async def _compare_linked_floor_area(question, projects, scope, *, value=False):
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS, exact_project_candidates, latest_sales

    beds = scope.get("beds")
    if beds is None:
        return _fast_answer(question, "Which bedroom count should I compare across the projects I found?")
    style = "median_price_per_sqft" if value else "median_floor_area"

    def measure(row):
        key = row.get("location_key") or row.get("verified_sale_key")
        if not key:
            matches = _records_for_displayed_project(row, exact_project_candidates(row["name"]))
            key = matches[0].get("key") if len(matches) == 1 else None
        if not key:
            return {}
        return latest_sales(project_key=key, bedrooms=beds, property_type=scope.get("search_property_type"),
                            max_price=scope.get("budget_aed"), exclusive_max_price=scope.get("search_budget_operator") == "lt",
                            months=RECENT_SALE_MONTHS, statistic=style,
                            sales_scope={"status": "Existing"} if scope.get("ready_only") else None)

    figures = await asyncio.gather(*(asyncio.to_thread(measure, row) for row in projects))
    comparable = [(row["name"], result["value"]) for row, result in zip(projects, figures) if result.get("value") is not None]
    def display(amount):
        return f"{_aed(amount)} per sq ft" if value else f"{amount:,.0f} sq ft"

    label = "lowest median recorded price per sq ft" if value else "largest median recorded floor area"
    if len(comparable) == len(projects):
        best = (min if value else max)(amount for _, amount in comparable)
        names = [name for name, amount in comparable if amount == best]
        lead = f"**{' and '.join(names)}** {'shared' if len(names) > 1 else 'had'} the {label} at **{display(best)}**."
    else:
        lead = f"I couldn’t verify the {label} across all the projects I found. Here’s the evidence available."
    details = []
    for row, result in zip(projects, figures):
        if result.get("value") is None:
            details.append(f"- **{row['name']}:** No comparable floor-area evidence verified.")
            continue
        count = result["count"]
        sales = "sale" if count == 1 else "sales"
        details.append(f"- **{row['name']}:** {display(result['value'])} from {count} matching {sales} with floor area.")
    budget_note = " within the search budget" if scope.get("budget_aed") else ""
    note = (f"I used recorded {_bed_label(beds)} sales from the last {RECENT_SALE_MONTHS} months{budget_note}. "
            "Check the floor plan for the exact unit you’re considering.")
    turn = _fast_answer(question, "\n\n".join((lead, "\n".join(details), note)))
    turn["action_status"] = "verified" if len(comparable) == len(projects) else "unverified"
    record_evidence("linked_project_floor_area", {"scope": scope, "statistic": style,
                     "projects": [{"name": row["name"], **result} for row, result in zip(projects, figures)]})
    return turn


async def _compare_search_results(question, decision, search_result):
    """Compare only verified rows produced by this turn's declared search."""
    from app.answers.plan_scope import (CARD_SALES_METRICS, normalize_card_sales_metric,
                                        requested_scope_is_unchanged, select_displayed_candidates)

    def limitation(message):
        turn = _fast_answer(question, message)
        turn["action_status"] = "unverified"
        return turn

    if search_result is None:
        return limitation("I couldn’t compare the projects because the linked search returned no verified matches.")
    projects, scope = search_result
    positions = decision.get("result_positions") or ()
    if positions:
        if any(type(position) is not int or not 1 <= position <= len(projects) for position in positions) or len(set(positions)) != len(positions):
            return limitation("The requested positions don’t identify projects on this search page.")
        projects = [projects[position - 1] for position in positions]
    names = [item["name"] for item in decision.get("entities") or ()
             if item.get("kind") == "project" and item.get("role") in {"target", "reference", "replace"} and item.get("name")]
    excluded = [item["name"] for item in decision.get("entities") or ()
                if item.get("kind") == "project" and item.get("role") == "exclude" and item.get("name")]
    if names or excluded:
        projects = select_displayed_candidates(projects, names, excluded)
    if not positions and type(decision.get("record_limit")) is int and decision["record_limit"] > 0:
        projects = projects[:decision["record_limit"]]
    from app.answers.semantic_contract import TurnContract

    contract = TurnContract.from_plan(decision)
    if not projects or len(projects) < 2 and not contract.needs_leases:
        return limitation("I couldn’t compare two verified project matches from the linked search with that selection.")
    if decision.get("result_page") not in (None, 1) or not requested_scope_is_unchanged(decision, scope):
        return limitation("The linked results don’t verify the comparison’s requested page or filters.")
    scope_fields = {"place": "place", "beds": "beds", "home_type": "search_property_type",
                    "budget_aed": "budget_aed", "ready": "ready_only"}
    if any(decision.get(field) not in (None, "any") and decision[field] != scope.get(saved_field)
           for field, saved_field in scope_fields.items()):
        return limitation("The linked results don’t verify the comparison’s requested property scope.")
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS

    if (any(decision.get(field) is not None for field in ("year", "month"))
            or decision.get("months") not in (None, RECENT_SALE_MONTHS)):
        return limitation("The linked search doesn’t include comparison evidence for the requested dates.")
    metric = normalize_card_sales_metric(decision.get("requested_metric"), decision.get("requested_metrics") or ())
    attribute = decision.get("attribute")
    size_metrics = {"space", "size", "floor_area", "median_size"}
    value_metric = "median_sale_price_per_sqft"
    requested_metrics = set(decision.get("requested_metrics") or ())
    if decision.get("requested_metric"):
        requested_metrics.add(decision["requested_metric"])
    from app.answers.analytical_context import RENT_COMPARISON_FIELDS
    from app.answers.plan_scope import explicit_date_range

    # The first section already shows the search's recorded sale medians.
    # Bind the other requested measure to this dependency's exact page, even
    # when the planner put *all* market metrics on the second action.
    # Collapse a redundant umbrella/concatenation only when the caller
    # also supplied independent typed sales and lease measures.
    scalar = decision.get("requested_metric")
    typed = set(decision.get("requested_metrics") or ())
    if (len(typed) > 1 and scalar and scalar not in typed and contract.needs_leases
            and (scalar == "investment_performance" or set(re.split(r"(?:_and_| and |,\s*)", scalar)) == typed)):
        requested_metrics = typed
    if (contract.needs_leases and scope.get("action") == "search"
            and contract.sources <= {"catalog", "sales", "leases"}
            and requested_metrics <= (RENT_COMPARISON_FIELDS - {"latest_lease_date"}) | {
                "recorded_sale_price", "median_sale_price", "median_price", "sale_price"}
            and attribute in (None, "price") and decision.get("stat") in (None, "median")
            and not any(decision.get(k) for k in ("qualifiers", "metric", "sale_order"))
            and not explicit_date_range(question)):
        turn = _fast_answer(question, "", projects=projects)
        await _attach_search_leases(question, decision, turn, None, linked_scope=scope)
        lease_rows = (turn.get("project_search_leases") or {}).get("rows") or []
        if lease_rows:
            complete = all(r["lease_status"] == "verified" for r in lease_rows)
            if len(projects) < 2:
                turn["fast_answer"] += "\n\nOnly one project matched, so a side-by-side comparison is unavailable."
                complete = False
            if "sales" in contract.sources or requested_metrics - RENT_COMPARISON_FIELDS:
                complete = complete and all(r["median_sale_12mo"] is not None for r in lease_rows)
            turn["action_status"] = "verified" if complete else "unverified"
            return turn
        return limitation("Please confirm the lease period for the selected projects.")
    if ({decision.get("requested_metric"), *(decision.get("requested_metrics") or ())}
            & (RENT_COMPARISON_FIELDS | {"gross_yield", "gross_rental_yield"})):
        # Rent and yield the page-exact lookup above can't serve (e.g. gross yield): the filters were checked
        # above, so only the projects carry over.
        turn = await _scoped_project_market_comparison(
            question, ConversationMemory(None),
            {**decision, "requested_action": "project_comparison", "subject": "shown_projects", "constraints": [],
             "entities": [], "result_positions": [], "result_page": None, "record_limit": len(projects),
             "beds": scope.get("beds"), "home_type": scope.get("search_property_type")},
            pending={"question": question, "options": projects, "missing": None},
        )
        return turn or limitation("The linked search doesn’t include comparable evidence for the requested measure.")
    if len(projects) < 2:
        return limitation("Only one project matched. A comparison needs another eligible project.")
    if ((attribute in size_metrics or requested_metrics & (size_metrics | {value_metric}))
            and set(decision.get("evidence_sources") or ()) <= {"catalog", "sales"}):
        if (requested_metrics - size_metrics - {value_metric}
                or (value_metric in requested_metrics and requested_metrics & size_metrics) or decision.get("qualifiers")
                or decision.get("stat") not in (None, "median") or decision.get("sale_order")):
            return limitation("The linked sales don’t verify all the measures or filters requested for this comparison.")
        return await _compare_linked_floor_area(question, projects, scope, value=value_metric in requested_metrics)
    if attribute == "price" and not metric:
        metric = "median_sale_price"
    if ((decision.get("requested_metrics") and metric is None) or (metric and metric not in CARD_SALES_METRICS)
            or attribute not in (None, "price") or decision.get("metric") or decision.get("qualifiers")
            or decision.get("stat") not in (None, "median") or decision.get("sale_order")
            or set(decision.get("evidence_sources") or ()) - {"catalog", "sales"}):
        return limitation("The linked search doesn’t include comparable evidence for the requested measure.")
    if metric is None and (decision.get("goal") or decision.get("purpose")):
        return limitation("The linked search doesn’t establish which option is best for the requested goal.")
    turn = _compare_shown_turn(question, None, understood=True, record_limit=len(projects),
                               project_rows=projects, sales_metric=metric, attach_sales=False)
    if turn is None:
        return limitation("I couldn’t verify enough evidence to compare the linked projects.")
    if metric:
        recommendation = turn["structured_summary"].get("recommendation")
        turn["action_status"] = "verified" if recommendation else "unverified"
    return turn


async def _recommend_linked_projects(question, decision, linked):
    """Evaluate the current turn's verified shortlist without opening a new search."""
    from app.answers.buyer_context import residence_goal
    from app.answers.plan_scope import requested_scope_is_unchanged

    if linked:
        projects, scope = linked
        fields = {"place": "place", "beds": "beds", "budget_aed": "budget_aed",
                  "home_type": "search_property_type", "ready": "ready_only"}
        compatible = requested_scope_is_unchanged(decision, scope) and all(
            decision.get(field) in (None, scope.get(saved)) for field, saved in fields.items()
        )
        if compatible and not any(decision.get(field) for field in (
                "requested_metric", "requested_metrics", "qualifiers", "month", "year", "result_page")):
            projects = _referenced_project_rows(None, decision, question, options=projects)
            if projects:
                return await asyncio.to_thread(
                    _shortlist_recommend_turn, question, None, project_rows=projects, scope=scope,
                    requested_goal=residence_goal(decision.get("purpose")) or decision.get("goal"),
                )
    turn = _fast_answer(question, "I couldn’t verify which of the linked options best meets the requested criteria.")
    turn["action_status"] = "unverified"
    return turn


_PROJECT_INFORMATION_LABELS = {
    "project_detail": "Project details", "sales_list": "Recorded sales", "registered_rents": "Registered rents",
}


def _pending_project_information(memory):
    pending = getattr(memory, "pending_project_information", None)
    if pending and pending["question"] == getattr(memory, "last_user_question", None):
        return pending
    return None


def _project_information_choices(question):
    """Decode short replies to the existing project-information clarification."""
    options = {
        "project_detail": r"(?:projects?(?: details?)?|details?|overview)",
        "sales_list": r"(?:(?:recent |recorded |registered )?(?:sales|sale transactions|transactions)(?: (?:information|info|data|details))?)",
        "registered_rents": r"(?:(?:recorded |registered |recent )?(?:rents?|rentals?|leases?)(?: (?:information|info|data|details))?)",
    }
    reply = re.sub(r"^(?:please\s+)?(?:(?:show|give)\s+me\s+|(?:also\s+)?(?:include|add)\s+)?(?:(?:the|just|only)\s+)*", "",
                   question.strip(" .?!").casefold())
    reply = re.sub(r"\s+(?:also|too|as well)$", "", reply)
    choices = []
    for part in re.split(r"\s+(?:and|plus|as well as)\s+|\s*[,;&+]\s*", reply):
        part = re.sub(r"^(?:just|only)\s+|\s+only$", "", part.strip())
        action = next((key for key, pattern in options.items() if re.fullmatch(pattern, part)), None)
        if action is None:
            return []
        choices.append(action)
    return list(dict.fromkeys(choices))


def _information_project_names(plan):
    names = [item["name"] for item in plan.get("entities") or () if item.get("kind") == "project"
             and item.get("role") in {"target", "reference", "replace"} and item.get("name")]
    return list(dict.fromkeys(names)) if names else ([plan["project"]] if plan.get("project") else [])


def _shared_project_information_scope(question, projects):
    """Identify a trailing project list shared by all preceding information clauses."""
    names = [row["name"].casefold() for row in projects]
    prefix, separator, suffix = question.casefold().strip(" .?!").rpartition(" for ")
    if not separator or any(name in prefix for name in names):
        return False
    targets = re.split(r"\s+and\s+|\s*,\s*", suffix)
    return set(targets) == set(names)


def _ground_project_information_actions(question, plan, issues):
    """Accept separately typed project targets on a shared, verbatim information request."""
    from app.answers.semantic_contract import plan_contract_issues
    from app.answers.turn_resolve import _CONTEXT_ROUTES, _SEMANTIC_ACTIONS

    actions = (plan or {}).get("actions") or []
    if (not issues or set(issues) - {"conflicting_duplicate_subactions", "ungrounded_subaction_quote"}
            or any(item.get("depends_on") is not None or item.get("requested_action") not in _PROJECT_INFORMATION_LABELS
                   for item in actions)):
        return []
    asked = " ".join(question.casefold().split())
    names = {name.casefold() for item in actions for name in _information_project_names(item)}
    if len(names) < 2 or any(name not in asked for name in names):
        return []
    grounded = []
    for item in actions:
        quote = " ".join((item.get("quote") or "").split())
        if quote.casefold() not in asked:
            for name in _information_project_names(item):
                suffix = f" for {name}"
                if quote.casefold().endswith(suffix.casefold()):
                    quote = quote[:-len(suffix)]
                    break
        if not quote or quote.casefold() not in asked:
            return []
        grounded.append({**item, "quote": quote})
    remaining = plan_contract_issues(question, {**plan, "actions": grounded}, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
    return grounded if not set(remaining) - {"conflicting_duplicate_subactions"} else []


async def _execute_verified_project_information(question, action, project):
    """Run each existing handler with just its own verified project and filters."""
    from app.answers.project_facts import verified_project_overview
    from app.memory.conversation_memory import ConversationMemory
    from app.retrieval.propai_catalog import project_fact_sheet

    kind = action["requested_action"]
    if kind == "project_detail":
        sheet = await asyncio.to_thread(project_fact_sheet, project["key"]) or {}
        sales = sheet.get("sales") or {}
        record_evidence("project_information_overview", {
            "catalog": {field: project.get(field) for field in
                        ("master_project", "area", "developer", "status_group", "offplan_status", "end_date")},
            "delivery_status": sheet.get("delivery_status"), "amenities": sheet.get("amenities"),
            "layout_bedrooms": [row.get("Number of Bedrooms") for row in sheet.get("layouts") or []],
            "recorded_sales_bedrooms_12m": [row.get("bedrooms") for row in sales.get("by_bedrooms_12m") or []],
            "median_recorded_sale_12m": sales.get("median_12m"), "latest_recorded_sale": sales.get("latest"),
        })
        answer = verified_project_overview(f"Tell me about {project['name']}", project, sheet)
        turn = _verified_project_reply(question, answer or "I couldn’t verify further project details.", project)
        turn["action_status"] = "verified" if answer else "unverified"
        return turn
    if kind == "sales_list":
        return await asyncio.to_thread(_planned_project_sales, question, ConversationMemory(None),
                                       action, selection=[project])
    return await _scoped_project_market_comparison(
        question, ConversationMemory(None), action,
        verified_project={**_verified_project_card(project), "verified_sale_key": project["key"]},
    )


async def _multi_project_information(question, components, plan, actions):
    """Scope a clarification or a compound request using the existing project catalog."""
    from app.answers.project_facts import project_choice
    from app.retrieval.propai_catalog import exact_project_candidates

    memory = components["conversation_memory"]
    pending = _pending_project_information(memory)
    if getattr(memory, "pending_project_information", None):
        memory.pending_project_information = None
    plan = plan or {}
    asked = question.casefold()
    plan_names = list(dict.fromkeys(name for item in [plan, *actions] for name in _information_project_names(item)))
    explicit = [name for name in plan_names if name.casefold() in asked]
    choices = _project_information_choices(question) if pending else []
    if not pending and len(explicit) < 2 and plan.get("task_relation") == "continue" and len(plan_names) >= 2:
        # "Project details and sales." right after those projects were named or shown: the names come from that turn.
        last = (getattr(memory, "turns", None) or [{}])[-1]
        prior = " ".join([str(last.get("user_question") or ""), str(last.get("answer") or ""),
                          *(str(item["name"]) for item in _active_projects(memory))]).casefold()
        reply = _project_information_choices(question)
        if reply and all(name.casefold() in prior for name in plan_names):
            explicit, actions = plan_names, [{"requested_action": action} for action in reply]
            actions += actions[:1] * (len(actions) == 1)  # one requested type is enough here; deduplicated below
    proposed = actions or [plan]
    supported = bool(proposed) and all(item.get("requested_action") in _PROJECT_INFORMATION_LABELS for item in proposed)
    resume = pending and not explicit and (choices or (supported and plan_names and plan.get("subject") != "area"
                         and not _explicit_project_community(plan, question) and plan.get("task_relation") in {"continue", "switch"}
                         and {n.casefold() for n in plan_names} <= {row["name"].casefold() for row in pending["projects"]}))
    if resume:
        projects = pending["projects"]
        if choices:
            proposed = [{"requested_action": action} for action in choices]
    else:
        clarifying = plan.get("requested_action") == "clarify" and not actions
        if len(explicit) < 2 or (not clarifying and (not supported or len(actions) < 2)):
            return None
        projects = []
        for name, rows in zip(explicit, await asyncio.gather(*(asyncio.to_thread(exact_project_candidates, name) for name in explicit))):
            if not rows:
                return None
            chosen, clarification, _ = await asyncio.to_thread(project_choice, question, rows)
            if not chosen:
                turn = _fast_answer(question, clarification)
                turn.update(advice_kind="project_information_clarification", action_status="clarification")
                return turn, plan
            projects.append(chosen)
        if clarifying:
            memory.pending_project_information = {"question": question, "projects": projects}
            record_evidence("pending_project_information", {"projects": [
                {"name": row["name"], "key": row["key"]} for row in projects
            ], "missing": "requested project information"})
            names = " and ".join(f"**{row['name']}**" for row in projects)
            turn = _fast_answer(question, f"What would you like for {names}: project details, recorded sales, registered rents, or a combination?")
            turn.update(advice_kind="project_information_clarification", action_status="clarification")
            return turn, plan

    shared = _shared_project_information_scope(question, projects)
    expanded = []
    scopes = {}
    for item in proposed:
        kind = item["requested_action"]
        names = set() if shared else {name.casefold() for name in _information_project_names(item)}
        scope = {field: item.get(field) for field in ("beds", "home_type", "ready", "budget_aed", "record_limit",
                 "months", "month", "year", "sale_order", "stat", "requested_metric", "constraints", "qualifiers")}
        for project in projects:
            if names and project["name"].casefold() not in names:
                continue
            key = (kind, project["key"])
            if key in scopes:
                if scopes[key] != scope:
                    return None
                continue
            scopes[key] = scope
            expanded.append({**item, "route": item.get("route") or "delegate", "subject": "named_project",
                             "project": project["name"], "task_relation": "new", "quote": _PROJECT_INFORMATION_LABELS[kind],
                             "record_limit": item.get("record_limit") or (3 if kind == "sales_list" else None),
                             "_verified_project": project})
    if not expanded:
        return None
    turn = await _execute_compound_plan(question, components, expanded, original_question=question)
    cards = [_verified_project_card(row) for row in projects]
    if turn["structured_summary"]["projects"]:
        turn["structured_summary"]["projects"] = cards
    turn["retrieval_result"]["structured_data"]["projects"] = cards
    if len(projects) > 1:
        turn["retrieval_result"]["_verified_project_group"] = [
            {**card, "verified_sale_key": project["key"]}
            for card, project in zip(cards, projects)
        ]
    resolved = {**plan, "requested_action": proposed[0]["requested_action"], "information_source": "market",
                "entities": [{"kind": "project", "name": row["name"], "role": "target"} for row in projects],
                "actions": [{"requested_action": item["requested_action"], "project": item["project"]} for item in expanded]}
    return turn, resolved


def _ground_purchase_actions(question, plan):
    """Recover separated home and cap spans only when each can be bound uniquely."""
    from app.answers.intent_route import _BUDGET, _property_type_from_text, parse_bedrooms, parse_budget_aed
    from app.answers.plan_scope import normalize_scope_slots
    from app.answers.query_rewrite import has_exclusive_price_cap

    actions = (plan or {}).get("actions") or []
    if not isinstance(actions, list) or not plan or plan.get("requested_action") != "search":
        return None
    # Some plans group several complete filter sets under one search. Split
    # only complete groups and still prove every cap from its original clause.
    if len(actions) <= 1:
        template = actions[0] if actions else plan
        if not isinstance(template, dict) or template.get("requested_action") != "search":
            return None
        groups = []
        for edit in template.get("constraints") or ():
            if not isinstance(edit, dict):
                return None
            if edit.get("field") == "property_type":
                groups.append([])
            if not groups or edit.get("field") not in {"property_type", "bedrooms", "budget_aed", "purpose"}:
                return None
            groups[-1].append(edit)
        if len(groups) < 2 or any(
                sorted(c["field"] for c in group if c["field"] != "purpose") != ["bedrooms", "budget_aed", "property_type"]
                for group in groups):
            return None
        actions = [{**template, "actions": [], "constraints": group, "budget_aed": None,
                    "entities": [e for e in template.get("entities") or () if e.get("kind") != "property_type"]}
                   for group in groups]
    if (len(actions) < 2 or plan.get("requested_action") != "search"
            or plan.get("task_relation") != "new"
            or any(not isinstance(a, dict) or a.get("requested_action") != "search"
                   or a.get("depends_on") is not None or a.get("project") or a.get("developer")
                   or a.get("result_positions") or a.get("task_relation") not in {None, "new"}
                   for a in actions)):
        return None
    spans = []
    for part in re.split(r"[,.;!?](?!\d)|\b(?:and|while|but|और)\b", question, flags=re.I):
        text = part.strip()
        beds = parse_bedrooms(text)
        home = _property_type_from_text(text) or ("apartment" if beds == [0] else None)
        amounts = list(_BUDGET.finditer(text))
        if len(amounts) > 1 or len(beds) > 1:
            return None
        spans.append((text, home, beds[0] if beds else None, parse_budget_aed(text)))
    if sum(cap is not None for _, _, _, cap in spans) != len(actions):
        return None
    used, grounded = set(), []
    for action in actions:
        try:
            item = normalize_scope_slots(action)
        except ValueError:
            return None
        home, beds, cap = item.get("home_type"), item.get("beds"), item.get("budget_aed")
        if home == "studio":
            home, beds = "apartment", 0
        if not home or beds is None or not cap or action.get("budget_aed") not in (None, cap):
            return None
        # A price in a later clause must name the corresponding home type or
        # bedroom category. Position alone cannot assign two different caps.
        descriptions = [s for s, kind, count, _ in spans if kind == home and count == beds]
        prices = [s for s, kind, count, amount in spans if amount == cap
                  and kind in (None, home) and count in (None, beds)
                  and (kind is not None or count is not None)]
        if not descriptions or len(prices) != 1 or prices[0] in used:
            return None
        price = prices[0]
        if not parse_bedrooms(price) and len({n for _, k, n, _ in spans if k == home and n is not None}) != 1:
            return None
        used.add(price)
        quote = descriptions[0]
        caps = [c for c in item.get("constraints") or () if c.get("field") == "budget_aed"]
        if any(c.get("operation") not in {"lt", "lte", "set"} for c in caps):
            return None
        operator = "lt" if has_exclusive_price_cap(price) or any(c["operation"] == "lt" for c in caps) else "lte"
        edits = [c for c in item.get("constraints") or () if c.get("field") != "budget_aed"]
        for edit in edits:
            if edit.get("field") == "purpose" and edit.get("operation") == "set" and not item.get("purpose"):
                item["purpose"] = edit.get("value")
        edits.append({"field": "budget_aed", "operation": operator, "value": str(cap)})
        from app.answers.semantic_contract import buyer_search_scope

        grounded.append(buyer_search_scope(quote, {
            **item, "quote": quote, "home_type": home, "beds": beds, "constraints": edits,
            "task_relation": "new", "scope": "fresh", "_budget_span": price,
            "subject": "area", "place": item.get("place") or "Dubai"}))
    if len({a["quote"] for a in grounded}) != len(grounded):
        return None
    return {**plan, "actions": grounded}


async def _execute_compound_plan(question, components, actions, *, original_question):
    """Compose actions using verified results from declared same-turn dependencies."""
    from app.answers.chat_language import uses_hindi, validated_english_question
    from app.answers.turn_resolve import _ACTION_ROUTES
    from app.answers.compound_inputs import supplied_scenario, covers_action, reuse_record_gap, record_gap_clause

    result = _fast_answer(original_question, "")
    scenario = supplied_scenario(original_question)
    # Only coalesce when every planned action is satisfied by this scenario.
    if (scenario and actions and all(covers_action(scenario[0], item.get("quote") or "")
                                     and item.get("information_source") != "conversation" for item in actions)):
        outcomes = [{"action": item["requested_action"], "request": item["quote"], "status": "verified"}
                    for item in actions]
        result.update(fast_answer=scenario[1], verified_calculation=True, advice_kind="compound_request",
                      requested_action_coverage=outcomes, verified_scenario_family=scenario[0],
                      conversation_memory=components["conversation_memory"])
        record_evidence("requested_action_coverage", outcomes)
        return result
    sections = []
    outcomes = []
    execution_failures = []
    # For a record+age-only request, establish the receipt first even if the
    # planner returned the gap before the record. Never reorder unrelated tasks.
    record_actions = [item for item in actions if item.get("requested_action") == "data_freshness"
                      and item.get("requested_metric") == "latest_sale_record"]
    if len(record_actions) == 1 and all(item is record_actions[0] or record_gap_clause(item.get("quote")) for item in actions):
        actions = record_actions + [item for item in actions if item is not record_actions[0]]
    prior_record = None
    rendered_gaps = set()
    search_outputs = {}
    independent = []
    dependency_sources = {item["depends_on"] for item in actions if item.get("depends_on") is not None}
    # Use the same session so a later action can refer to the scope just established.
    for index, action in enumerate(actions, 1):
        item = dict(action)
        project = item.pop("_verified_project", None)
        action_index = item.pop("_action_index", index)
        dependency = item.pop("depends_on", None)
        label = item.pop("quote")
        price_span = item.pop("_budget_span", None)
        if price_span and price_span != label:
            label = f"{label} — {price_span}"
        action_question = label
        if uses_hindi(label):
            action_question = validated_english_question(label, item.get("canonical_question")) or label
        item["route"] = _ACTION_ROUTES.get(item["requested_action"], item["route"])
        reused = None
        try:
            reused = reuse_record_gap(item, label, prior_record)
            if project:
                from app.retrieval.evidence_capture import capture_evidence

                with capture_evidence() as receipts:
                    prepared = await _execute_verified_project_information(action_question, item, project)
                sources = {
                    "project_detail": {"project_information_overview"},
                    "sales_list": {"propai_sales", "recorded_sales_page_scope"},
                    "registered_rents": {"scoped_project_market_comparison", "propai_rents"},
                }[item["requested_action"]]
                for receipt in receipts:
                    if receipt["source"] in sources or receipt["source"] == "property_lookup_error":
                        record_evidence(receipt["source"], {"project": project["name"], "project_key": project["key"],
                                                           **receipt["data"]})
            elif reused:
                prepared = _fast_answer(action_question, reused)
                prepared["structured_summary"]["data_freshness"] = dict(prior_record)
                prepared["action_status"] = "verified"
            elif dependency is not None:
                linked = search_outputs.get(dependency)
                if item["requested_action"] == "recommend":
                    prepared = await _recommend_linked_projects(action_question, item, linked)
                else:
                    prepared = await _compare_search_results(action_question, item, linked)
            elif action_index in dependency_sources:
                from app.answers.area_comparison import areas_in
                from app.answers.plan_scope import explicit_date_range
                from app.answers.semantic_contract import buyer_search_scope
                from app.answers.sales_window import sales_window
                from app.retrieval.propai_catalog import RECENT_SALE_MONTHS

                if item["requested_action"] == "search":
                    item = buyer_search_scope(original_question, item)
                date_edits = [edit for edit in item.get("constraints") or () if edit.get("operation") != "keep"
                              and edit["field"] in {"year", "month", "months", "from_date", "to_date"}]
                asked_window = sales_window(label, default_recent=False)
                if (any(item.get(field) is not None for field in ("year", "month"))
                        or item.get("months") not in (None, RECENT_SALE_MONTHS)
                        or explicit_date_range(label) or (asked_window and asked_window != {"months": RECENT_SALE_MONTHS})
                        or any(edit["field"] != "months" or edit.get("operation") != "set"
                               or str(edit.get("value")) != str(RECENT_SALE_MONTHS) for edit in date_edits)):
                    prepared = _fast_answer(action_question, "I couldn’t verify project matches for the requested search dates.")
                    prepared["action_status"] = "unverified"
                else:
                    if (item["requested_action"] == "search" and item.get("task_relation") == "new" and not item.get("place")
                            and not any(e.get("kind") in {"area", "project"} for e in item.get("entities") or ())
                            and not await asyncio.to_thread(areas_in, original_question)):
                        item["place"] = "Dubai"  # no area named anywhere: search the whole city
                    prepared = await _execute_plan_action(action_question, components, item, input_question=label)
                    if prepared is None:
                        prepared = _fast_answer(action_question, "I couldn’t verify project matches with all the requested search filters.")
                        prepared["action_status"] = "unverified"
                    summary = prepared.get("structured_summary") or {}
                    matches = summary.get("projects") or []
                    if matches:
                        result["question_type"] = prepared["question_type"]
                        result["retrieval_result"] = dict(prepared["retrieval_result"])
                    if matches and not summary.get("budget_miss"):
                        identities = [row.get("key") or row.get("id") or row.get("location_key") for row in matches]
                        if all(identities) and len(set(identities)) == len(matches):
                            saved = {**components["conversation_memory"].get_dialogue_state(),
                                     "sales_window": {"months": RECENT_SALE_MONTHS}}
                            search_outputs[action_index] = ([dict(row) for row in matches], saved)
            else:
                # Market executors also extract filters from input_question. Give each
                # one only its own clause so a second bedroom/date/area does not leak in.
                full_inputs = item["requested_action"] == "calculate"
                prepared = await _execute_plan_action(action_question, components, item,
                                                      input_question=original_question if full_inputs else label)
            if prepared is None:
                # The legacy calculation/advice fallback needs the original operands too.
                # Keep market subrequests scoped to their own label; broadening them
                # would accidentally combine unrelated market queries.
                fallback_question = original_question if item["requested_action"] == "calculate" else action_question
                prepared = await _prepare_acot_turn(fallback_question, components, semantic_decision=item,
                                                   input_question=original_question if item["requested_action"] == "calculate" else label)
            elif item["requested_action"] == "search" and prepared.get("use_fast"):
                await _attach_search_leases(label, item, prepared, components.get("conversation_memory"))
            if action_index in search_outputs and prepared.get("project_search_leases"):
                search_outputs[action_index][1]["_rendered_leases"] = prepared["project_search_leases"]
            answer = await _render_chat_answer(prepared)
            if prepared.get("companion_suffix"):
                answer += f"\n\n{prepared['companion_suffix']}"
        except Exception:
            logging.getLogger("acot.chat").exception("Requested action failed: %s", item["requested_action"])
            prepared, answer = {}, ""
            execution_failures.append({"action": item["requested_action"], "kind": "execution_error"})
        if (prepared.get("timing_ms") or {}).get("evidence_lookup_error"):
            execution_failures.append({"action": item["requested_action"], "kind": "lookup_failed"})
        if prepared.get("recommendation_evidence"):
            result["recommendation_evidence"] = True
        if prepared.get("comparison_has_internal_evidence"):
            result["comparison_has_internal_evidence"] = True
        if prepared.get("project_search_leases"):
            # Preserve a single page's lease receipt for recall. An independent
            # second search must not overwrite another page's identities.
            page = result["structured_summary"].get("projects") or prepared["structured_summary"]["projects"]
            if [p.get("key") for p in page] == [r["key"] for r in prepared["project_search_leases"]["rows"]]:
                result["project_search_leases"] = prepared["project_search_leases"]
        if prepared.get("_already_rendered"):
            outcomes.append({"action": item["requested_action"], "request": label,
                             "status": prepared["action_status"]})
            continue
        if not answer or answer == _NO_ANSWER:
            answer = "I couldn’t verify the evidence needed for this part of the request."
            status = "unverified"
        else:
            status = prepared.get("action_status", "rendered")
            if item["requested_action"] == "calculate" and prepared.get("verified_calculation"):
                status = "verified"
            freshness = (prepared.get("structured_summary") or {}).get("data_freshness") or {}
            if item["requested_action"] == "data_freshness":
                metric = item.get("requested_metric")
                field = ("last_data_refresh" if metric in {"ingestion_date", "data_ingestion_date", "last_data_refresh"}
                         else "latest_lease_date" if metric in {"latest_lease_date", "lease_date", "latest_rent_date"}
                         else "latest_sale_date")
                status = "verified" if freshness.get(field) else "unverified"
        if reused and status == "verified":
            # The first receipt already includes the age. Render at most one
            # additional gap explanation for this receipt, even if two planner
            # action types quote the same age question.
            receipt_key = (prior_record["sale"]["transaction_id"], prior_record["latest_sale_date"])
            if receipt_key not in rendered_gaps:
                sections.append(f"**{label.rstrip(' .?!')}**\n\n{answer}")
                rendered_gaps.add(receipt_key)
        else:
            heading = f"{project['name']} · {label}" if project else label.rstrip(" .?!")
            sections.append(f"**{heading}**\n\n{answer}")
            # Do not combine partial freshness fields from different actions.
            # A subsequent age request may reuse only a complete verified receipt.
            candidate = (prepared.get("structured_summary") or {}).get("data_freshness")
            prior_record = candidate if status == "verified" and item.get("requested_metric") == "latest_sale_record" else None
        outcomes.append({"action": item["requested_action"], "request": label, "status": status})
        if (item["requested_action"] == "search" and dependency is None
                and status in {"verified", "rendered"}):
            browse = getattr(components["conversation_memory"], "project_browse", None) or {}
            page = prepared.get("structured_summary") or {}
            rows = page.get("projects")
            if rows and page.get("search_page") and not page.get("budget_miss") and browse.get("pages"):
                # Rendering normalizes dates and prices. Bind by the ordered
                # canonical keys and remember the actual displayed values.
                keys = [p.get("key") or p.get("id") for p in rows]
                if (all(keys) and len(set(keys)) == len(keys) and all(p.get("name") for p in rows)
                        and keys == [p.get("key") or p.get("id") for p in browse["pages"][-1]]):
                    entry = {k: browse[k] for k in ("scope", "cursor_start", "lease_period") if k in browse}
                    entry["pages"] = [*browse["pages"][:-1], [dict(p) for p in rows]]
                    independent.append(entry)
        for key, value in (prepared.get("structured_summary") or {}).items():
            if value and not result["structured_summary"].get(key):
                result["structured_summary"][key] = value
            elif key == "data_freshness" and value:
                result["structured_summary"][key].update({field: item for field, item in value.items() if item is not None})
            elif key in {"transactions", "projects", "listings", "community", "brokers"} and isinstance(value, list):
                for row in value:
                    if row not in result["structured_summary"][key]:
                        result["structured_summary"][key].append(row)
        result["retrieval_result"]["_analytical_result"] = bool(
            (prepared.get("retrieval_result") or {}).get("_analytical_result")
        )
        for document in prepared.get("documents") or []:
            if document not in result["documents"]:
                result["documents"].append(document)
    record_evidence("requested_action_coverage", outcomes)
    if (leases := result.get("project_search_leases")) and (
            [r["key"] for r in leases["rows"]] !=
            [p.get("key") for p in result["structured_summary"].get("projects") or ()]):
        # Multiple independent pages have separate receipts, not one shortlist.
        result.pop("project_search_leases")
    result["fast_answer"] = "\n\n".join(sections)
    result["advice_kind"] = "compound_request"
    result["requested_action_coverage"] = outcomes
    result["compound_execution_failures"] = execution_failures
    result["conversation_memory"] = components["conversation_memory"]
    if len(independent) == len(actions) > 1 and not execution_failures:
        result["conversation_memory"].project_browse = {**independent[-1], "searches": independent}
        result["independent_searches"] = [
            {"budget_aed": entry["scope"].get("budget_aed"), "area": entry["scope"].get("place"),
             "beds": entry["scope"].get("beds"), "home_type": entry["scope"].get("search_property_type"),
             "ready": entry["scope"].get("ready_only"),
             "projects": [{"name": p["name"], "key": p.get("key") or p.get("id")} for p in entry["pages"][-1]]}
            for entry in independent
        ]
    if any(item.get("_verified_project") for item in actions):
        result["retrieval_result"]["structured_data"] = dict(result["structured_summary"])
    return result


async def _whole_request_turn(question, memory):
    from app.answers.advice_turn import live_vacancy_answer
    from app.answers.finance_calc import visa_cash_check
    from app.answers import whole_request as whole
    from app.answers.turn_resolve import market_today

    family = None
    text = None
    evidence = None
    try:
        if re.search(r"\bask only (?:for |me )?what(?:['’]s| is) missing\b", question, re.I):
            if availability := live_vacancy_answer(question, memory):
                turn = _fast_answer(question, availability)
                turn["advice_kind"] = "availability"
                return turn
        if subjects := whole.registration_subjects(question):
            from app.retrieval.propai_catalog import exact_project_candidates
            candidates = await asyncio.to_thread(exact_project_candidates, subjects[0])
            text = whole.registration_answer(subjects, candidates)
            family = "registration_check"
            evidence = {"project": subjects[0], "developer": subjects[1], "catalog_matches": len(candidates), "official_registration_verified": False}
        elif text := whole.fee_premise(question):
            family = "fee_premise"
            evidence = {"basis": "existing ACOT DLD sale-registration fee reference", "current_schedule_independently_verified": False}
        elif costs := whole.buying_costs(question):
            from app.answers.regulations import record_facts

            family = "buying_costs"
            text, evidence = costs
            record_facts("dld fee and broker commission")
        elif (shown := whole.pulse_request(question)) is not None:
            from app.answers.area_comparison import areas_in
            from app.retrieval.propai_catalog import exact_catalog_area, latest_sales
            names = await asyncio.to_thread(areas_in, question)
            area = await asyncio.to_thread(exact_catalog_area, names[0]) if len(names) == 1 else None
            family = "pulse_reconciliation"
            if not area:
                text = "Please identify the exact Market Pulse area. I cannot reconcile a card without the area identity, filters and snapshot date."
            else:
                text, evidence = await asyncio.to_thread(whole.pulse_answer, area, shown, market_today(), latest_sales)
        elif scope := whole.family_scenario(question):
            from app.retrieval.propai_catalog import exact_catalog_area, browse_projects_near_budget
            family = "family_search_comparison"
            text = await asyncio.to_thread(whole.family_answer, scope, market_today(), exact_catalog_area, browse_projects_near_budget)
            evidence = {"buyer_scope": scope, "live_availability_verified": False, "commute_verified": False}
        elif whole.rental_comparison(question):
            turn = await asyncio.to_thread(_cohort_turn, question, memory)
            if turn is not None:
                return turn
        elif _SUPPLY_ASK.search(question) and _PLANNED_ASK.search(question):
            return await asyncio.to_thread(_supply_turn, question)
        elif text := visa_cash_check(question, full_request=True):
            family = "cash_reserve_eligibility"
    except Exception:
        logging.getLogger("acot.chat").exception("Whole-request evidence lookup unavailable")
        turn = _fast_answer(question, "I couldn’t complete the requested evidence lookup. I won’t substitute an unrelated search or make up a result.")
        turn["timing_ms"] = {"evidence_lookup_error": True}
        return turn
    if text is None:
        return None
    turn = _fast_answer(question, text)
    turn["advice_kind"] = family
    if evidence is not None:
        record_evidence(family, evidence)
    return turn


async def _buyer_context_turn(question, memory, plan):
    """Use source-grounded personal requirements rather than reinterpret the task."""
    from app.answers.buyer_context import context_action, render_context, guidance
    if not plan or plan.get("secondary_actions") or plan.get("actions"):
        return None
    get_state = getattr(memory, "get_dialogue_state", lambda: {})
    prior = get_state()
    if (prior.get("catalog_areas") and plan.get("task_relation") == "continue"
            and plan.get("requested_action") == "brief_update" and plan.get("buyer_context_action") == "update"
            and plan.get("buyer_updates") and {item["field"] for item in plan["buyer_updates"]} == {"budget_aed"}
            and not getattr(memory, "buyer_brief", None)):
        plan = {**plan, "route": "buyer_statement", "requested_action": "acknowledge"}
    state, mode, error = context_action(memory, question, plan)
    if mode is None:
        return None
    if plan.get("requested_action") == "recommend" and not (mode == "screen" and plan.get("buyer_candidates")):
        return None  # Keep verified profile updates, then execute the recommendation.
    if error:
        from app.answers.advice_turn import live_vacancy_answer

        if plan.get("requested_action") == "acknowledge" and (availability := live_vacancy_answer(question, memory)):
            return _fast_answer(question, availability)
        if plan.get("requested_action") in {"guidance", "feasibility", "recommend", "area_comparison"}:
            # A proposed profile update can fail validation without blocking the current question.
            return None
        turn = _fast_answer(question, f"{error}\n\n{render_context(state)}" if state else error)
        turn.update(action_status="clarification", advice_kind="buyer_context")
        return turn
    current = get_state()
    if (mode == "update" and plan.get("task_relation") == "continue" and prior.get("catalog_areas")
            and current.get("catalog_areas") == prior["catalog_areas"]
            and current.get("budget_aed") is not None and prior.get("budget_aed") != current["budget_aed"]):
        search = await asyncio.to_thread(_execute_search_from_state, question, memory, preserve_browse=True)
        if search is not None:
            return search
    if mode in {"update", "recall"}:
        text = render_context(state, budget_only=bool(plan.get("budget_only") or set(plan.get("recall_fields") or []) == {"budget"}))
    else:
        from app.retrieval.propai_catalog import exact_catalog_area, browse_projects_near_budget
        text = await asyncio.to_thread(guidance, state, candidates=plan.get("buyer_candidates") or [],
                                       resolve=exact_catalog_area, browse=browse_projects_near_budget, candidate_requested=mode == "screen")
    if plan.get("buyer_context_hypothetical"):
        text = "**Hypothetical scenario — your confirmed requirements are unchanged.**\n\n" + text
    turn = _fast_answer(question, text)
    turn.update(advice_kind="buyer_context", action_status="verified" if mode in {"update", "recall"} else "unverified",
                execution_contract="source_grounded_buyer_context")
    # Verified quotes are facts the buyer supplied, not a claim that a property matches them.
    turn["requested_action_coverage"] = [{"request": item["quote"], "status": "verified"}
                                         for item in plan.get("buyer_updates") or []]
    return turn


_UNDERSTANDING_LOG = logging.getLogger("acot.understanding")


def _understanding_v2() -> bool:
    return os.getenv("ACOT_UNDERSTANDING_V2", "0").lower() in {"1", "true", "yes"}


def _record_understanding(question, plan, memory):
    from app.core.progress import report

    report("understanding", f"Understood: {(plan or {}).get('standalone_question') or question}")
    """Stage 1 (Understand): keep the planner's reading of this turn where later stages can use it, and trace it."""
    plan = plan or {}
    understanding = {
        "standalone_question": (plan.get("standalone_question") or "").strip() or question,
        "task_relation": plan.get("task_relation"),
        "requested_action": plan.get("requested_action"),
        "information_source": plan.get("information_source"),
        "subject": plan.get("subject"),
        "result_positions": list(plan.get("result_positions") or ()),
    }
    if memory is not None:
        memory.last_understanding = understanding
    _UNDERSTANDING_LOG.info("understanding %s", json.dumps({"question": question[:200], **understanding}, ensure_ascii=False))
    return understanding


def _saved_card_fields(plan, page):
    """Canonicalize planner field labels only. Names already accompany every card field."""
    from app.answers.plan_scope import normalize_card_sales_metric

    action = plan.get("requested_action")
    if action not in {"attribute", "project_detail", "project_comparison"}:
        return plan
    fields = [plan.get("attribute"), plan.get("requested_metric"), *(plan.get("requested_metrics") or ())]
    metrics = {normalize_card_sales_metric("_".join(label.split()))
               for field in fields if field
               for label in re.split(r"\band\b|[,+&]", field.casefold().replace("_", " "))
               if label.strip()} - {"name", "project_name"}
    if (not metrics or metrics - {"price", "recorded_sale_price", "median_sale_price"}
            or set(plan.get("evidence_sources") or ()) - {"catalog", "sales", "conversation"}
            or plan.get("stat") not in {None, "median"}
            or any(plan.get(k) for k in ("qualifiers", "deliverables", "secondary_actions",
                                         "months", "month", "year", "metric"))
            or not all(p.get("price_kind") == "recent_sale" and p.get("price") for p in page)):
        return plan
    metric = "median_sale_price" if "median_sale_price" in metrics else "recorded_sale_price"
    if action == "project_comparison":
        return {**plan, "attribute": None, "requested_metric": metric}
    if plan.get("result_positions") and (action == "attribute" or plan.get("attribute")):
        return {**plan, "requested_action": "attribute", "attribute": "price", "requested_metric": metric}
    return plan


def _resume_catalog_search(memory, plan, question=""):
    """Bind a follow-up to one displayed search before resolving edits or positions."""
    browse = getattr(memory, "project_browse", None) or {}
    searches = browse.get("searches")
    if not browse or not plan:
        return plan
    action = plan.get("requested_action")
    reference = plan.get("search_ref")
    related = plan.get("task_relation") in {"continue", "switch", "review"}
    paging = action == "page_next" and plan.get("subject") in {"shown_projects", "area", "unspecified", None}
    if paging and plan.get("subject") != "shown_projects" and memory.get_dialogue_state().get("action") != "search":
        paging = False
    if paging and plan.get("task_relation") == "continue" and not plan.get("project"):
        from app.answers.buyer_context import contains_span
        from app.answers.plan_scope import requested_scope_is_unchanged

        selected = (searches[reference - 1] if searches and type(reference) is int
                    and 1 <= reference <= len(searches) else None)
        saved = (selected or browse).get("scope") or {}
        edits = [c for c in plan.get("constraints") or () if c.get("operation") != "keep"
                 and c.get("field") in {"budget_aed", "bedrooms", "property_type", "area", "ready"}]
        # A grounded replacement changes the query even if result_mode also
        # says "advance". Do not turn a transaction cursor into a purchase.
        replace_place = (plan.get("replace_areas") and plan.get("place")
                         and contains_span(question, plan["place"])
                         and any(c.get("field") == "area" and c.get("operation") == "set"
                                 and c.get("value") == plan["place"] for c in edits))
        if (edits and (selected or not searches) and saved.get("action") == "search"
                and memory.get_dialogue_state().get("action") == "search"
                and (replace_place or plan.get("result_mode") == "start")
                and not requested_scope_is_unchanged(plan, saved)):
            action, paging = "search", False
            plan = {**plan, "requested_action": action, "route": "project_browse",
                    "result_mode": "start", "subject": "area"}
    if not searches:
        return plan
    editing = action == "search" and plan.get("task_relation") == "continue"
    shown = (plan.get("subject") == "shown_projects" and plan.get("result_mode") == "reuse"
             and (plan.get("information_source") != "conversation" or action == "attribute"))
    if not related or not (editing or paging or shown):
        return {k: v for k, v in plan.items() if k != "search_ref"}
    if reference is None and not (paging or editing):
        return plan
    if paging or (editing and reference is None):
        from app.answers.plan_scope import normalize_scope_slots

        try:
            typed = normalize_scope_slots(plan, project_comparison=True)
        except ValueError:
            return None
        # A cursor can only be advanced with its original filters.
        fields = {"home_type": "search_property_type", "beds": "beds", "budget_aed": "budget_aed"}
        if editing:
            for edit in plan.get("constraints") or ():
                if edit.get("operation") != "keep":
                    fields.pop({"property_type": "home_type", "bedrooms": "beds"}.get(
                        edit.get("field"), edit.get("field")), None)
        supplied = {key: typed[key] for key in fields if typed.get(key) not in (None, "any")}
        matches = [i for i, entry in enumerate(searches, 1)
                   if all(entry["scope"].get(fields[k]) == v for k, v in supplied.items())]
        if len(matches) == 1 and (reference is None or (type(reference) is int and reference == 0 and supplied)):
            reference = matches[0]
        elif reference is None and browse.get("search_ref") in matches:
            reference = browse["search_ref"]
        if reference not in matches:
            return None
    if type(reference) is not int or not 1 <= reference <= len(searches):
        return None
    chosen = searches[reference - 1]
    result = {**plan, "search_ref": reference}
    if paging and result.get("record_limit") is None:
        result["record_limit"] = _explicit_page_size(question, catalog=True)
    if shown:
        page = result.get("result_page")
        if page is None:
            page = len(chosen["pages"])
        if type(page) is not int or not 1 <= page <= len(chosen["pages"]):
            return None
        result["result_page"] = page
        result = _saved_card_fields(result, chosen["pages"][page - 1])
    if editing or paging or (shown and memory.get_dialogue_state().get("action") == "search"):
        memory.set_dialogue_state(chosen["scope"])
        selected = chosen["pages"][result["result_page"] - 1] if shown else chosen["pages"][-1]
        memory.active_candidates = [dict(row) for row in selected]
        if editing and result.get("subject") == "shown_projects" and result.get("result_mode") == "start":
            result["subject"] = "area"
    memory.project_browse = {**chosen, "search_ref": reference, "searches": searches}
    return result


def _forget_previous_task(memory):
    """A new, self-contained question must not inherit the last search, list or follow-up slots.
    The buyer's saved brief is separate and stays."""
    if memory is None or not hasattr(memory, "set_dialogue_state"):
        return
    memory.set_dialogue_state({"action": "general"})
    memory.active_candidates = []
    memory.project_browse = None


_OWN_LEADS = re.compile(r"\b(?:leads?|buyers?|clients?|customers?|investors?|pipeline|crm|introductions?|intros?|claims?|claimed)\b", re.I)


async def _broker_companion_turn(question, components, coverage_context, timing_ms, ask_started):
    """Answer from the CRM data Nest sent in profile.companion (this question only). None means the market answers;
    a mixed question's broker part waits in coverage_context for _prepare_acot_turn to add."""
    profile = components.get("profile") or {}
    companion = profile.get("companion") if isinstance(profile, dict) else None
    if ((components.get("audience") or "buyer") != "broker" or not isinstance(companion, dict)
            or not companion.get("kind")):
        return None
    from app.answers.broker_companion import prepare_companion_turn

    try:
        prepared = await prepare_companion_turn(question, components, companion)
    except Exception:  # a market question must still get its answer
        logging.getLogger("acot.chat").exception("Broker companion step failed")
        return None
    prepared["timing_ms"] = timing_ms
    prepared["ask_started"] = ask_started
    broker_part = prepared.get("broker_companion") or {}
    if not broker_part.get("market") and not broker_part.get("alsoMarket"):
        return prepared
    profile.pop("companion", None)
    if not broker_part.get("market"):
        coverage_context["carry_companion"] = broker_part
    return None


async def _prepare_acot_turn_inner(
    question,
    components,
    *,
    original_question=None,
    coverage_context,
):
    """Retrieve evidence and choose the fast or model answer path.

    Conversation memory is not updated here. The caller updates it only
    after the full answer exists.
    """
    if components.get("conversation_memory") is not None:
        components["conversation_memory"].last_understanding = None
    from app.answers.regulations import record_facts

    record_facts(original_question or question)  # fee, law and visa facts, as evidence for whichever handler answers

    hybrid_retriever = components["hybrid_retriever"]
    context_builder = components["context_builder"]
    investment_analyzer = components["investment_analyzer"]
    rag_chain = components["rag_chain"]
    conversation_memory = components["conversation_memory"]
    if getattr(conversation_memory, "pending_project_choice", None):
        question = await asyncio.to_thread(_apply_pending_project_choice, question, conversation_memory)
    question = _apply_pending_place_choice(question, conversation_memory)

    timing_ms = {}
    ask_started = time.perf_counter()

    # Greetings first — never answer "hi" with a sticky claim/CRM companion payload.
    small_talk = _classify_small_talk(question)
    pending_project_sales = getattr(conversation_memory, "pending_project_sales", None)
    conversation_memory.pending_project_sales = None
    if small_talk:
        conversation_memory.pending_project_comparison = None
        timing_ms["rewrite"] = 0
        return {
            "question": question,
            "standalone_question": question,
            "question_type": "general",
            "structured_summary": _empty_structured_summary(),
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "general",
                "structured_data": {
                    "community": [],
                    "projects": [],
                    "sub_communities": [],
                },
                "documents": [],
            },
            "rag_chain": rag_chain,
            "conversation_memory": conversation_memory,
            "use_fast": True,
            "fast_answer": _small_talk_answer(
                small_talk,
                components.get("user_name"),
                components.get("audience") or "buyer",
            ),
            "context": None,
            "timing_ms": timing_ms,
            "ask_started": ask_started,
            "small_talk": small_talk,
            "audience": components.get("audience") or "buyer",
        }

    if pending_project_sales and not coverage_context.get("decision"):
        sales = None
        decision = pending_project_sales["decision"]
        try:
            selection = await asyncio.to_thread(_project_sales_selection, question, pending_project_sales)
            if selection:
                sales = await asyncio.to_thread(
                    _planned_project_sales, pending_project_sales["question"], conversation_memory, decision,
                    statistic=pending_project_sales["statistic"], statistics=pending_project_sales["statistics"],
                    selection=selection, shown_choices=pending_project_sales["choices"],
                )
        except Exception:
            logging.getLogger("acot.chat").exception("Could not resume the pending project sales request")
            conversation_memory.pending_project_sales = pending_project_sales
            sales = _fast_answer(question, "I couldn’t check the recorded sales right now. Your sales request is still open.")
            timing_ms["evidence_lookup_error"] = True
        if sales is not None:
            coverage_context.update(decision=decision, execution_path="project_sales_clarification")
            sales.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                         conversation_memory=conversation_memory)
            return sales
        conversation_memory.pending_project_sales = pending_project_sales

    # A request for recent sales in the active area and a place supplied in
    # response to a pending sales question already have an executable intent.
    # Resolve these before an independent routing decision can start a browse.
    state = conversation_memory.get_dialogue_state() if hasattr(conversation_memory, "get_dialogue_state") else {}
    text = question.strip(" .?!")
    pending_sale_place = (state.get("action") == "clarify" and state.get("pending_action") == "sales_list"
                          and _BARE_AREA_NAME.fullmatch(text))
    active_area_sales = (_UNSCOPED_RECENT_SALES.fullmatch(text) and state.get("catalog_place_level")
                         and state.get("action") in {"search", "sales_list", "sales_count"})
    if not coverage_context.get("decision") and (pending_sale_place or active_area_sales):
        try:
            sales = await asyncio.to_thread(_catalog_area_turn, question, conversation_memory)
        except Exception:
            logging.getLogger("acot.chat").exception("Could not load the active sales request")
            sales = _fast_answer(question, "I couldn’t load the recorded sales for this request right now.")
            timing_ms["evidence_lookup_error"] = True
        if sales is not None:
            sales.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                         conversation_memory=conversation_memory)
            return sales

    # The broker's own leads come first: the market planner below can't see them, so it asks which part of a question
    # like "which leads can I contact, with what budget?" to answer. Without a word about leads, a reply to a pending
    # market question and a repair whose first answer was rejected go to the market first.
    market_first = (pending_project_sales or getattr(conversation_memory, "pending_project_comparison", None)
                    or state.get("pending_action") or components.get("_reviewed_route"))
    if _OWN_LEADS.search(question) or not market_first:
        broker_turn = await _broker_companion_turn(question, components, coverage_context, timing_ms, ask_started)
        if broker_turn is not None:
            return broker_turn
        if market_part := (coverage_context.get("carry_companion") or {}).get("marketQuestion"):
            # Plan only the market half: the planner rejects a question whose other half is about leads it can't see.
            question = original_question = market_part
            coverage_context.update(decision=None, input_question=market_part)

    from app.answers.turn_resolve import coalesce_shown_comparison, requested_actions, resolve_contextual_turn, single_action_decision

    routing_question = original_question or question
    # These bounded whole-message tasks share facts across their clauses. Run
    # before action splitting; don't absorb independent broker or repaired actions.
    profile_for_guard = components.get("profile")
    if not coverage_context.get("decision") and not (isinstance(profile_for_guard, dict) and profile_for_guard.get("companion")):
        from app.answers.buyer_context import confirmed_preference_update, remember_stated_purchase_brief, render_context

        remember_stated_purchase_brief(conversation_memory, routing_question)
        confirmed = confirmed_preference_update(conversation_memory, routing_question)
        if confirmed is not None:
            turn = _fast_answer(question, render_context(confirmed))
            coverage_context["execution_path"] = "buyer_context"
            turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                        conversation_memory=conversation_memory, advice_kind="buyer_context")
            return turn
        guarded = await _whole_request_turn(routing_question, conversation_memory)
        if guarded is not None:
            coverage_context["execution_path"] = "whole_request_guard"
            timing_ms.update(guarded.get("timing_ms") or {})
            guarded.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                           conversation_memory=conversation_memory)
            return guarded
    generate = _llm_generate_from(conversation_memory, components)
    if not coverage_context.get("decision") and generate:
        started = time.perf_counter()
        coverage_context["decision"] = await resolve_contextual_turn(routing_question, conversation_memory, generate)
        coverage_context["resolved"] = True
        timing_ms["context_resolve"] = _elapsed_ms(started)
    plan = coverage_context.get("decision")
    pending_sales = getattr(conversation_memory, "pending_project_sales", None) or pending_project_sales
    if pending_sales and plan:
        original = pending_sales["decision"]
        resuming = (plan.get("task_relation") == "continue" and plan.get("result_mode") == "reuse"
                    and plan.get("requested_action") in {original.get("requested_action"), "clarify"})
        if resuming:
            picked = _referenced_project_rows(conversation_memory, plan, routing_question, options=pending_sales["choices"])
            if len(picked) == 1 and (plan.get("result_positions") or plan.get("project") or plan.get("entities")):
                matches = await asyncio.to_thread(_project_sales_selection, picked[0]["name"], pending_sales)
                if matches:
                    exact = _records_for_displayed_project(picked[0], matches)
                    if exact:
                        conversation_memory.pending_project_sales = None
                        turn = await asyncio.to_thread(_planned_project_sales, pending_sales["question"], conversation_memory, original,
                            statistic=pending_sales["statistic"], statistics=pending_sales["statistics"],
                            selection=exact, shown_choices=pending_sales["choices"])
                        coverage_context.update(decision=original, execution_path="project_sales_clarification")
                        turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain, conversation_memory=conversation_memory)
                        return turn
            conversation_memory.pending_project_sales = pending_sales
        elif plan.get("requested_action") != "clarify":
            conversation_memory.pending_project_sales = None
    pending_comparison = getattr(conversation_memory, "pending_project_comparison", None)
    if pending_comparison and plan:
        original = pending_comparison["decision"]
        resuming = (plan.get("task_relation") == "continue" and plan.get("result_mode") == "reuse"
                    and plan.get("requested_action") in {original.get("requested_action"), "clarify"})
        if resuming:
            if pending_comparison["missing"] == "bedrooms":
                supplied = parse_bedrooms(routing_question)
                if not supplied and type(plan.get("beds")) is int:
                    supplied = [plan["beds"]]
                if len(supplied) == 1:
                    edits = [item for item in original.get("constraints") or () if item.get("field") != "bedrooms"]
                    resumed = {**original, "beds": supplied[0], "constraints": edits, "result_positions": [],
                               "result_page": None, "entities": [], "record_limit": None}
                    conversation_memory.pending_project_comparison = None
                    turn = await _scoped_project_market_comparison(routing_question, conversation_memory, resumed,
                                                                  pending=pending_comparison)
                else:
                    turn = _fast_answer(routing_question, "Please give one bedroom count for the selected projects.")
                    turn["action_status"] = "clarification"
            else:
                resumed = {**original, "result_page": None, "result_positions": plan.get("result_positions") or [],
                           "entities": plan.get("entities") or [], "record_limit": plan.get("record_limit")}
                conversation_memory.pending_project_comparison = None
                turn = await _scoped_project_market_comparison(routing_question, conversation_memory, resumed,
                                                              pending=pending_comparison)
            if turn is not None:
                coverage_context.update(decision=original, execution_path="project_comparison_clarification")
                turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                            conversation_memory=conversation_memory)
                return turn
        elif plan.get("requested_action") != "clarify":
            conversation_memory.pending_project_comparison = None
    from app.answers.semantic_contract import plan_contract_issues
    from app.answers.turn_resolve import _SEMANTIC_ACTIONS, _CONTEXT_ROUTES, coalesce_linked_recommendation

    source_question = coverage_context.get("input_question") or routing_question
    if plan and not plan.get("actions") and not plan.get("secondary_actions"):
        from app.answers.finance_calc import rental_return_scope

        plan = rental_return_scope(plan, getattr(conversation_memory, "finance_scenario", None))
        coverage_context["decision"] = plan
    issues = plan_contract_issues(source_question, plan, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
    if issues in ((), ("ungrounded_subaction_quote",)) and (grounded := _ground_purchase_actions(source_question, plan)):
        # Resolve each location against the same pre-turn state before either
        # search can replace it. This also applies to a judge-proposed retry.
        previous = conversation_memory.get_dialogue_state()
        if previous.get("place"):
            grounded = await asyncio.to_thread(_fresh_purchase_location, grounded, previous, source_question)
            grounded["actions"] = [
                await asyncio.to_thread(_fresh_purchase_location, item, previous, source_question)
                for item in grounded["actions"]]
        places = {item["place"] for item in grounded["actions"]}
        if len(places) == 1:
            grounded["place"] = places.pop()
        if not plan_contract_issues(source_question, grounded, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES):
            plan, issues = grounded, ()
            coverage_context["decision"] = plan
    if issues == ("incompatible_action_dependency",) and (combined := _coalesce_yield_explanation(plan)):
        # Both original quotes were validated. Recheck the standalone operation before execution.
        if not plan_contract_issues(source_question, combined, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES):
            plan, issues = combined, ()
            coverage_context["decision"] = plan
    if not issues and plan:
        latest = getattr(conversation_memory, "turns", None) or ()
        ranked_area = latest[-1].get("dld_ranked_area") if latest else None
        browse = _ranked_area_browse_decision(plan, ranked_area, source_question)
        if browse is not plan and _uses_ranked_area_for_project_browse(browse, ranked_area, source_question):
            plan = browse
            coverage_context["decision"] = plan
        if merged := coalesce_linked_recommendation(plan, requested_actions(source_question, plan)):
            plan = merged
            coverage_context["decision"] = plan
    from app.answers.semantic_contract import typed_calculation
    def _needs_operand_repair(candidate):
        if not candidate or candidate.get("task_relation") != "new" or not candidate.get("operands"):
            return False
        checked = typed_calculation(source_question, candidate)
        return bool(checked and checked.issue == "unverified_or_conflicting_operand")

    operand_repair = not issues and _needs_operand_repair(plan)
    dependency_plan = isinstance((plan or {}).get("actions"), list) and any(
        isinstance(item, dict) and item.get("depends_on") is not None for item in plan["actions"]
    )
    if scoped_actions := _ground_project_information_actions(source_question, plan, issues):
        if information := await _multi_project_information(source_question, components, plan, scoped_actions):
            turn, resolved = information
            coverage_context.update(decision=resolved, execution_path="multi_project_information")
            turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                        conversation_memory=conversation_memory)
            return turn
    if (issues or operand_repair) and not dependency_plan and generate and coverage_context.get("resolved") and not components.get("_judge_staged"):
        # One bounded structural repair with the same configured planner. No new
        # judge, no second execution and no memory mutation before validation.
        repair_started = time.perf_counter()
        original_action_count = len(plan.get("actions")) if isinstance(plan.get("actions"), list) else 0
        original_plan = plan
        repair_reason = ", ".join(issues) if issues else "unverified_or_conflicting_operand"
        plan = await resolve_contextual_turn(routing_question, conversation_memory, generate,
            review="Invalid execution plan: " + repair_reason + ". Preserve ALL requested actions, exact operands and scopes. For typed_metric_mismatch, choose the correct calculation family and its canonical requested_metric. For unverified_or_conflicting_operand, use a distinct verbatim source span containing the role, amount and units for each operand. Do not invent or ask for stated inputs. For missing_independent_actions, create a grounded action for each independent request. A developer attribute for displayed projects requires the saved result page. Only rank developers when a ranking metric is requested.")
        if operand_repair:
            # A retry may not replace a supported calculation with an unrelated
            # action or ungrounded value. Preserve the initial plan if no better
            # source-verified calculation is established.
            repaired = typed_calculation(source_question, plan or {})
            if not (repaired and repaired.answer and plan.get("calculation") == original_plan.get("calculation")):
                plan = original_plan
        coverage_context["decision"] = plan
        timing_ms["plan_contract_repair"] = _elapsed_ms(repair_started)
        issues = (plan_contract_issues(source_question, plan, _SEMANTIC_ACTIONS, _CONTEXT_ROUTES)
                  if plan else ("repair_unavailable",))
        if original_action_count > 1 and plan and len(plan.get("actions") or ()) < 2:
            issues = (*issues, "repair_reduced_compound")
        if "missing_declared_actions" in repair_reason and plan:
            original_actions = {original_plan.get("requested_action"), *(original_plan.get("secondary_actions") or [])} - {None}
            repaired_actions = {plan.get("requested_action"), *(item.get("requested_action") for item in requested_actions(source_question, plan))}
            if not original_actions <= repaired_actions:
                issues = (*issues, "repair_dropped_declared_action")
    if issues:
        logging.getLogger("acot.chat").warning("Semantic action contract rejected: %s", ", ".join(issues))
        message = ("I couldn’t reliably resolve which calculation matches your request. "
                   "I won't substitute an unrelated calculation or claim that your supplied figures are missing."
                   if "typed_metric_mismatch" in issues else
                   "I couldn’t reliably separate all parts of your request. "
                   "Please clarify which result you want first, so I don’t silently omit a requirement or use the wrong scope.")
        turn = _fast_answer(question, message)
        coverage_context["execution_path"] = "contract_rejection"
        turn.update(action_status="clarification", advice_kind="semantic_clarification", execution_contract="invalid_plan",
                    timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain, conversation_memory=conversation_memory)
        return turn
    if plan:
        _record_understanding(source_question, plan, conversation_memory)
    actions = requested_actions(source_question, plan)
    from app.answers.analytical_context import coalesce_market_comparison

    if not dependency_plan and (shared_comparison := coalesce_market_comparison(plan, actions)):
        plan, actions = shared_comparison, []
        coverage_context["decision"] = plan
    if not dependency_plan and (information := await _multi_project_information(
            source_question, components, plan, actions)):
        turn, resolved = information
        coverage_context.update(decision=resolved, execution_path="multi_project_information")
        turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                    conversation_memory=conversation_memory)
        return turn
    if dependency_plan:
        if len(actions) < 2:
            turn = _fast_answer(question, "I couldn’t verify both parts of the linked request. Please restate the search and what you want to compare.")
            turn["action_status"] = "clarification"
        else:
            turn = await _execute_compound_plan(question, components, actions, original_question=routing_question)
        coverage_context["execution_path"] = "compound"
        turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                    conversation_memory=conversation_memory)
        return turn
    from app.answers.turn_resolve import coalesce_sales_count_and_statistic

    if combined := coalesce_sales_count_and_statistic(plan, actions):
        plan = combined
        coverage_context["decision"] = plan
        actions = []
    if len(actions) > 1 and (comparison := coalesce_shown_comparison(plan, actions)):
        plan = comparison
        coverage_context["decision"] = plan
        actions = []
    if len(actions) > 1:
        from app.answers.compound_inputs import record_gap_clause

        records = [item for item in actions if item.get("requested_action") == "data_freshness"
                   and _LATEST_SALE_ASK.search(item["quote"])]
        if (len(records) == 1 and all(item is records[0] or record_gap_clause(item["quote"]) for item in actions)
                and (records[0].get("requested_metric") == "latest_sale_record"
                     or _SALE_RECORD_EVIDENCE_ASK.search(records[0]["quote"]))):
            record_action = {k: v for k, v in records[0].items() if k != "quote"}
            plan = {**plan, **record_action, "requested_metric": "latest_sale_record", "actions": [], "secondary_actions": []}
            coverage_context["decision"] = plan
            actions = []
    if len(actions) > 1:
        coverage_context["execution_path"] = "compound"
        turn = await _execute_compound_plan(question, components, actions, original_question=routing_question)
        turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain)
        return turn
    if len(actions) == 1:
        plan = single_action_decision(plan, actions, question=source_question)
        coverage_context["decision"] = plan
    plan = _bind_ranked_areas(plan, conversation_memory, source_question)
    if plan and getattr(conversation_memory, "project_browse", None):
        bound = _resume_catalog_search(conversation_memory, plan, routing_question)
        if bound is None:
            turn = _fast_answer(question, "Which search should I use? Please specify the property type or budget.")
            turn.update(action_status="clarification", timing_ms=timing_ms, ask_started=ask_started,
                        rag_chain=rag_chain, conversation_memory=conversation_memory)
            coverage_context["execution_path"] = "search_reference_clarification"
            return turn
        plan = bound
    if plan and plan.get("requested_action") in {"search", "page_next"}:
        from app.answers.plan_scope import resume_search_measures

        history = getattr(conversation_memory, "turns", None) or ()
        pending = ((history[-1].get("intent_attempt") or {}).get("pending_purchase") if history else None)
        if pending:
            plan = _resume_purchase_area_edit(plan, pending)
        plan = resume_search_measures(plan, conversation_memory, source_question)
    coverage_context["decision"] = plan
    if plan and plan.get("requested_action") == "area_rank":
        plan = _keep_yield_cap(plan, conversation_memory, source_question)
        coverage_context["decision"] = plan
    if plan and plan.get("calculation") == "portfolio_split":
        from app.answers.finance_calc import portfolio_scope

        plan = portfolio_scope(source_question, plan, getattr(conversation_memory, "finance_scenario", None))
        coverage_context["decision"] = plan
    elif plan and plan.get("requested_action") == "calculate":
        from app.answers.finance_calc import handover_scope, rental_return_scope

        previous_scenario = getattr(conversation_memory, "finance_scenario", None)
        plan = rental_return_scope(plan, previous_scenario)
        plan = handover_scope(source_question, plan, previous_scenario)
        coverage_context["decision"] = plan
    from app.answers.buyer_context import references_buyer_requirements

    brief_search = (plan and plan.get("requested_action") in {"recommend", "search"}
                    and getattr(conversation_memory, "buyer_context", None) and references_buyer_requirements(source_question))
    if plan and not brief_search and not (plan.get("requested_action") == "recommend"
                     and (plan.get("subject") in {"shown_projects", "named_project"} or plan.get("kind") == "shortlist")):
        personal = await _buyer_context_turn(source_question, conversation_memory, plan)
        if personal is not None:
            coverage_context["execution_path"] = "buyer_context"
            personal.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                            conversation_memory=conversation_memory)
            return personal
    if not plan:
        contextual = await _contextual_analysis_turn(question, components, {})
        if contextual is not None:
            timing_ms.update(contextual.get("timing_ms") or {})
            contextual.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                              conversation_memory=conversation_memory)
            return contextual
    if plan:
        execution_started = time.perf_counter()
        try:
            execution_plan = ({**plan, "_verbatim_question": source_question}
                              if source_question != routing_question and plan.get("requested_action") == "calculate" else plan)
            planned = await _execute_plan_action(question, components, execution_plan, input_question=routing_question)
        except Exception:
            logging.getLogger("acot.chat").exception("Could not execute %s", plan.get("requested_action"))
            planned = _fast_answer(question, "I couldn’t load the evidence for the requested calculation or records.")
            timing_ms["evidence_lookup_error"] = True
        if planned is not None:
            if resolved := planned.pop("_resolved_sales_plan", None):
                # Review and recovery must see the scope that produced the
                # records, including an explicitly restarted result set.
                coverage_context["decision"] = resolved
                if getattr(conversation_memory, "last_understanding", None):
                    conversation_memory.last_understanding.update(
                        {k: resolved[k] for k in ("requested_action", "task_relation", "standalone_question") if k in resolved})
            coverage_context["execution_path"] = "direct_plan"
            timing_ms.update(planned.get("timing_ms") or {})
            timing_ms["plan_execution"] = _elapsed_ms(execution_started)
            planned.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                           conversation_memory=conversation_memory)
            return planned

    coverage_context["execution_path"] = "legacy_fallback"
    if (_understanding_v2() and plan and plan.get("task_relation") == "new"
            and plan.get("information_source") in {"market", "none", None}):
        # The regex follow-up handlers below re-run the last search for anything that looks like a follow-up;
        # the planner has read the whole conversation and says this one is new.
        _forget_previous_task(conversation_memory)
    community_developer = _community_developer_turn(question)
    if community_developer is not None:
        community_developer.update(
            timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
            conversation_memory=conversation_memory,
        )
        return community_developer

    # Another city / emirate is out of coverage: say so, never map it onto Dubai data.
    outside_reply = _outside_dubai_market_reply(question)
    if outside_reply:
        timing_ms["rewrite"] = 0
        return {
            "question": question,
            "standalone_question": question,
            "question_type": "general",
            "structured_summary": _empty_structured_summary(),
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "general",
                "structured_data": {
                    "community": [],
                    "projects": [],
                    "sub_communities": [],
                },
                "documents": [],
            },
            "rag_chain": rag_chain,
            "conversation_memory": conversation_memory,
            "use_fast": True,
            "fast_answer": outside_reply,
            "context": None,
            "timing_ms": timing_ms,
            "ask_started": ask_started,
            "audience": components.get("audience") or "buyer",
        }

    # A reply to a pending market question skipped the broker step above; it still gets it when no plan answered.
    broker_turn = await _broker_companion_turn(question, components, coverage_context, timing_ms, ask_started)
    if broker_turn is not None:
        return broker_turn

    # Calculations on the buyer's own numbers, laws, privacy/trust worries, "check your math" and "what have I
    # told you" are questions to answer, not searches: before every search path (ACOT QA R03/R04/R08-R10/R25).
    from app.answers.advice_turn import advice_answer, advice_kind, document_cards, document_note, documents_block, documents_missing, live_vacancy_answer, verified_guidance
    from app.answers.buyer_brief import answer_buyer_brief, apply_brief_resolution, is_brief_area_edit
    from app.answers.finance_calc import VerifiedCalculation, verified_finance_answer, verify_buyer_calculation
    from app.answers.net_income_comparison import answer_net_income_comparison
    from app.answers.project_facts import document_subject, reconcile_project_card, registration_subject, unverified_price_reference
    from app.answers.turn_resolve import resolve_contextual_turn
    from app.retrieval.project_hyde import is_project_content_question

    answer_text = None
    kind = None
    if name := registration_subject(question):
        answer_text = (
            f"I don’t have verified registration evidence for **{name}**. "
            "Check the exact project and developer in DLD Project Status or Dubai REST. Ask for the official project "
            "number and confirm it matches the name and developer before relying on the offer."
        )
        kind = "project_registration"
    elif name := unverified_price_reference(question, getattr(conversation_memory, "last_user_question", None)):
        answer_text = (
            f"I still can’t confirm a registered project named **{name}**. "
            "Without verified project and unit details, I can’t give a grounded price for it."
        )
        kind = "project_registration"
    requested_document = document_note(question, None)
    doc_cards = []
    if not answer_text and requested_document and not re.search(r"\b(?:transactions?|recent sales|under AED|compare|recommend)\b", question, re.I):
        from app.retrieval.propai_catalog import project_documents_for_question

        try:
            subject = document_subject(question)
            if subject:
                evidence = await asyncio.to_thread(project_documents_for_question, question, exact_name=subject)
                record_evidence("project_documents", _documents_evidence(evidence))
                answer_text = documents_block(evidence, question) or documents_missing(evidence)
                doc_cards = document_cards(evidence)
                if not answer_text:
                    status = "a matching project and official document" if not evidence else "an official document"
                    answer_text = (
                        f"I couldn’t verify {status} for **{subject}**. "
                        "I can’t confirm a page, dimensions, developer or building phase without matching evidence. "
                        "Please share the exact building or an official file."
                    )
            else:
                evidence = await asyncio.to_thread(project_documents_for_question, question)
                record_evidence("project_documents", _documents_evidence(evidence))
                answer_text = documents_block(evidence, question) or documents_missing(evidence)
                doc_cards = document_cards(evidence)
        except Exception as exc:
            print(f"project documents unavailable: {type(exc).__name__}")
            timing_ms["evidence_lookup_error"] = True
            answer_text = "I couldn’t check the requested project documents right now. Please try again."
        if answer_text:
            kind = "project_documents"
    if not answer_text:
        answer_text = verified_finance_answer(question, conversation_memory)
        if answer_text:
            coverage_context["verified_calculation"] = isinstance(answer_text, VerifiedCalculation)
        kind = "calc" if answer_text else advice_kind(question, getattr(conversation_memory, "last_user_question", None))
    if not answer_text:
        answer_text = await asyncio.to_thread(answer_net_income_comparison, question, conversation_memory)
        if answer_text:
            kind = "net_income_comparison"
    if not answer_text and kind not in {"calc", "recall", "challenge"} and not getattr(conversation_memory, "turns", None):
        answer_text = verified_guidance(question)
        if answer_text:
            kind = "guidance"
    if not answer_text:
        llm_generate = _llm_generate_from(conversation_memory, components)
        if coverage_context.get("decision") or (not coverage_context.get("resolved") and llm_generate and (
                getattr(conversation_memory, "turns", None) or not is_project_content_question(question)
                or is_brief_area_edit(question, conversation_memory))):
            resolve_started = time.perf_counter()
            # Keep commands such as stopping a task visible to the semantic resolver.
            routing_question = original_question or question
            decision = coverage_context.get("decision")
            if decision is None:
                decision = await resolve_contextual_turn(routing_question, conversation_memory, llm_generate)
            coverage_context["decision"] = decision
            timing_ms["context_resolve"] = _elapsed_ms(resolve_started)
            route = (decision or {}).get("route")
            if ((decision or {}).get("metric") == "unit_availability"
                    or (decision or {}).get("requested_metric") == "unit_availability") and route == "all_in_search":
                decision = {**decision, "route": "market_evidence", "metric": "unit_availability",
                            "requested_action": "market_evidence"}
                coverage_context["decision"] = decision
                route = "market_evidence"
            if ((decision or {}).get("requested_action") in {"area_comparison", "project_comparison"}
                    or (decision or {}).get("metric") == "unit_comparison"
                    or (decision or {}).get("requested_metric") == "unit_comparison"):
                compared = await _two_area_analysis_turn(routing_question, conversation_memory, components, decision=decision)
                if compared is not None:
                    timing_ms.update(compared.get("timing_ms") or {})
                    compared.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                                    conversation_memory=conversation_memory)
                    return compared
            if (route in {"delegate", "all_in_search"} and decision.get("requested_action") in {
                "search", "project_browse", "all_in_search",
            } and decision.get("task_relation") in {"continue", "switch"}
                    and ("recall" in (decision.get("secondary_actions") or []) or _CONSTRAINT_ASK.search(routing_question))
                    and not any(item.get("field") == "all_in" for item in decision.get("constraints") or [])):
                route = "project_browse"
            if components.get("_judge_staged") and (decision or {}).get("requested_action") == "sales_list":
                reviewed = await asyncio.to_thread(_execute_reviewed_sales, question, conversation_memory, decision)
                if reviewed:
                    reviewed.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                                    conversation_memory=conversation_memory)
                    return reviewed
            if (decision or {}).get("requested_action") == "calculate" and decision.get("information_source") == "none":
                kind = "calc"
                if route == "buyer_calculation":
                    answer_text = verify_buyer_calculation(routing_question, decision)
                    coverage_context["verified_calculation"] = isinstance(answer_text, VerifiedCalculation)
                if not answer_text:
                    answer_text = await advice_answer(routing_question, conversation_memory, llm_generate, calculation=True)
                if not answer_text:
                    answer_text = "I couldn’t verify the calculation using the assumptions you provided."
            elif route == "conversation_recall":
                from app.answers.conversation_recall import render_recall

                answer_text = render_recall(conversation_memory, decision)
                kind = "recall"
            elif route == "buyer_statement" and decision.get("requested_action") in {None, "acknowledge"}:
                from app.answers.conversation_recall import acknowledge_statement, statement_evidence

                statements = statement_evidence(coverage_context.get("input_question") or routing_question, decision)
                coverage_context["buyer_statements"] = statements
                answer_text = acknowledge_statement(statements)
                kind = "recall"
            elif route and route.startswith("brief_"):
                answer_text = await asyncio.to_thread(apply_brief_resolution, routing_question, conversation_memory, decision)
                if not answer_text and decision.get("information_source") == "conversation":
                    from app.answers.conversation_recall import render_recall

                    answer_text = render_recall(conversation_memory, decision)
                if answer_text:
                    kind = "recall"
            elif route == "clarify" and decision.get("clarify_ask"):
                answer_text = decision["clarify_ask"]
                kind = "clarify"
            elif route == "buyer_calculation":
                answer_text = verify_buyer_calculation(routing_question, decision)
                if answer_text:
                    coverage_context["verified_calculation"] = isinstance(answer_text, VerifiedCalculation)
                    kind = "calc"
            elif route == "registered_rents" and hasattr(conversation_memory, "get_dialogue_state"):
                from app.answers.plan_scope import registered_rent_scope
                from app.answers.rental_evidence import rental_evidence_answer

                try:
                    selection = await asyncio.to_thread(
                        registered_rent_scope, routing_question, decision, conversation_memory.get_dialogue_state())
                except ValueError as exc:
                    answer_text = str(exc)
                else:
                    if selection.get("period_from_state"):
                        decision = dict(decision, year=None, month=None, months=None, constraints=[
                            c for c in decision.get("constraints") or ()
                            if c.get("field") not in {"year", "month", "months", "from_date", "to_date"}])
                    coverage_context["decision"] = {**decision, **{k: selection[k] for k in
                        ("place", "beds", "year", "month") if selection.get(k) is not None}}
                    answer_text = await asyncio.to_thread(
                        rental_evidence_answer, routing_question, conversation_memory, registered_rents=True,
                        include_typical=decision.get("include_typical") is True, selection=selection,
                    )
                if answer_text:
                    if _dialogue_action(conversation_memory) == "rental_evidence":
                        _reset_market_references(conversation_memory, conversation_memory.get_dialogue_state()["place"])
                    kind = "rental_evidence"
            elif (decision or {}).get("requested_metric") == "pre_handover_rental_income" and decision.get(
                "information_source"
            ) == "none":
                from app.answers.advice_turn import rental_before_handover

                year = decision.get("year")
                if type(year) is not int or not re.search(rf"\b{year}\b", routing_question):
                    year = None
                answer_text = rental_before_handover(year)
                record_evidence("pre_handover_rental_income", {
                    "basis": "ordinary tenant rent requires a leasable home", "handover_year_supplied_by_buyer": year,
                })
                kind = "pre_handover_rental_income"
            elif route == "guidance":
                from app.answers.advice_turn import school_access_note

                if decision.get("requested_metric") == "vacant_possession":
                    from app.answers.advice_turn import possession_verification

                    timing = decision.get("timing")
                    answer_text = possession_verification(
                        timing if timing and timing.casefold() in routing_question.casefold() else None
                    )
                elif (decision.get("school") == "walk" and decision.get("information_source") == "none") or school_access_note(routing_question):
                    answer_text = school_access_note(routing_question, admission_check=True)
                elif decision.get("requested_metric") == "commute_time":
                    from app.answers.advice_turn import commute_verification

                    understood = getattr(conversation_memory, "last_understanding", None) or {}
                    answer_text = commute_verification(
                        f"{routing_question} {understood.get('standalone_question') or ''}", decision.get("timing"))
                    record_evidence("commute_verification", {"live_route_verified": False, "method": "peak-hour route overlap"})
                    kind = "commute_verification"
                if kind != "commute_verification":
                    kind = "guidance"
            elif route in {"area_sales", "project_browse", "all_in_search", "market_evidence"} and hasattr(conversation_memory, "get_dialogue_state"):
                handler = {
                    "all_in_search": _all_in_budget_turn,
                    "market_evidence": _evidence_metric_turn,
                }.get(route, _execute_contextual_market)
                if route == "market_evidence":
                    timing_ms["requested_metric"] = decision.get("metric")
                try:
                    turn = await asyncio.to_thread(handler, routing_question, conversation_memory, {**decision, "route": route})
                    if turn and turn.get("resolved_market_area"):
                        coverage_context["decision"] = {**decision, "place": turn["resolved_market_area"]}
                except Exception as exc:
                    print(f"contextual market lookup unavailable: {type(exc).__name__}")
                    timing_ms["evidence_lookup_error"] = True
                    turn = _fast_answer(question, "I couldn't retrieve the requested records right now. Please try again.")
                if turn is not None:
                    timing_ms.update(turn.get("timing_ms") or {})
                    turn.update(timing_ms=timing_ms, ask_started=ask_started, rag_chain=rag_chain,
                                conversation_memory=conversation_memory)
                    return turn
        elif not llm_generate:
            answer_text = await asyncio.to_thread(answer_buyer_brief, question, conversation_memory)
            if answer_text:
                kind = "recall"
    if not answer_text:
        try:
            answer_text = await asyncio.to_thread(reconcile_project_card, question, conversation_memory)
        except Exception as exc:
            print(f"project sale correction unavailable: {exc}")
        if answer_text:
            kind = "challenge"
    if not answer_text:
        answer_text = verified_guidance(question)
        if answer_text:
            kind = "guidance"
    if not answer_text and (coverage_context.get("decision") or {}).get("route") != "guidance":
        answer_text = live_vacancy_answer(question, conversation_memory)
        if answer_text:
            kind = "availability"
            if _dialogue_action(conversation_memory) == "availability":
                _reset_market_references(conversation_memory, conversation_memory.get_dialogue_state()["place"])
    if not answer_text and kind:
        answer_text = await advice_answer(question, conversation_memory, _llm_generate_from(conversation_memory, components))
    if not answer_text and kind == "calc":
        answer_text = "I couldn't complete the calculation for this scenario. Please try again."
    if answer_text:
        timing_ms["rewrite"] = 0
        advice = _fast_answer(question, answer_text)
        advice.update({
            "timing_ms": timing_ms, "ask_started": ask_started, "rag_chain": rag_chain,
            "conversation_memory": conversation_memory, "advice_kind": kind,
        })
        if doc_cards:
            advice["documents"] = doc_cards  # shown as download cards; the signed links stay out of the text
        return advice

    from app.answers.query_rewrite import rewrite_market_scope, validate_rewrite

    question = validate_rewrite(question, rewrite_market_scope(question, conversation_memory))
    decision = coverage_context.get("decision") or {}
    routed = (await _route_market_turn(question, components, timing_ms, ask_started, decision=decision)
              if decision.get("requested_action") or decision.get("route") == "guidance"
              else await _route_market_turn(question, components, timing_ms, ask_started))
    if routed is not None:
        return routed

    # A general explanation already assigned to the writer must not be
    # turned into a sales statistic by typo repair or either offline retry.
    explanation = _writer_owns_explanation(components, decision)
    if not explanation:
        question = repair_typed_question(question)
    # After clarify: rewrite to a clean browse so SQL can answer (low tokens).
    prior = prior_anchor_question(conversation_memory, question)
    if not prior:
        prior = getattr(conversation_memory, "last_user_question", None)
    if prior and is_incomplete_home_browse(prior):
        beds = parse_bedrooms(prior)
        bed_label = f"{beds[0]} bedroom " if beds else ""
        home = "apartments" if re.search(
            r"\b(?:apartments?|flats?)\b", prior, re.I
        ) else "projects"
        if is_no_preference_reply(question):
            question = f"Show me {bed_label}{home}"
        else:
            place = extract_place(question)
            short = len((question or "").split()) <= 6
            if (
                place
                and place.lower() != "dubai"
                and short
                and not is_incomplete_home_browse(question)
            ):
                question = f"Show me {bed_label}{home} in {place}"

    # "show me two-bedroom apartments" after a JVC browse → keep that place on SQL.
    question = _inherit_place_for_home_browse(question, conversation_memory, prior)

    # --- Offline / regex safety net only (LLM did not handle this turn) ---
    project_count = await asyncio.to_thread(
        _project_count_turn, question, conversation_memory
    )
    if project_count is not None:
        project_count["timing_ms"] = timing_ms
        project_count["ask_started"] = ask_started
        project_count["rag_chain"] = rag_chain
        project_count["conversation_memory"] = conversation_memory
        return project_count

    developer_rank = await asyncio.to_thread(_developer_rank_turn, question)
    if developer_rank is not None:
        developer_rank["timing_ms"] = timing_ms
        developer_rank["ask_started"] = ask_started
        developer_rank["rag_chain"] = rag_chain
        developer_rank["conversation_memory"] = conversation_memory
        return developer_rank

    if is_group_attribute_question(question):
        shown_attr = _shown_attribute_response(
            question, conversation_memory, timing_ms, ask_started, rag_chain
        )
        if shown_attr is not None:
            return shown_attr

    transaction_first = None if explanation else await asyncio.to_thread(
        _transaction_turn, question, conversation_memory
    )
    if transaction_first is not None:
        transaction_first["timing_ms"] = timing_ms
        transaction_first["ask_started"] = ask_started
        transaction_first["rag_chain"] = rag_chain
        transaction_first["conversation_memory"] = conversation_memory
        return transaction_first

    # Agents for on-screen projects must beat agent-first (which often ignores cards).
    broker_first = await asyncio.to_thread(
        _broker_turn, question, conversation_memory
    )
    if broker_first is not None:
        broker_first["timing_ms"] = timing_ms
        broker_first["ask_started"] = ask_started
        broker_first["rag_chain"] = rag_chain
        broker_first["conversation_memory"] = conversation_memory
        return broker_first

    # Clear Prop-AI place browses: SQL + template only (skip rewrite/plan/RAG).
    # Run before agent-first so min-price / ready filters stay on SQL.
    if not _agent_owns_turn(components) and _propai_sql_browse(question, conversation_memory):
        sql_browse = await asyncio.to_thread(
            _sql_project_browse_turn, question, conversation_memory
        )
        if sql_browse is not None:
            sql_browse["timing_ms"] = timing_ms
            sql_browse["ask_started"] = ask_started
            sql_browse["rag_chain"] = rag_chain
            sql_browse["conversation_memory"] = conversation_memory
            return sql_browse

    # Agent-first only when SQL browse should not handle this turn.
    if _agent_enabled(components) and (
        _agent_owns_turn(components) or not _propai_sql_browse(question, conversation_memory)
    ):
        agent_first = await _try_agent_turn(
            question, components, timing_ms, ask_started
        )
        if agent_first is not None:
            return agent_first

    # "Compare Dubai Marina and Business Bay": a table built from the database, no model call.
    areas = None
    try:
        areas = await asyncio.to_thread(parse_area_comparison, question)
        compared = await asyncio.to_thread(build_area_comparison, *areas) if areas else None
    except Exception as exc:
        print(f"Area comparison unavailable, using the normal path: {exc}")
        compared = None
    if compared:
        timing_ms["rewrite"] = 0
        history = components.setdefault("agent_history", [])
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": compared})
        del history[:-12]
        # Build comparison_entities from area facts so the frontend renders cards.
        from app.answers.area_comparison import _beds_text, _facts as _area_facts
        _area_comparison_entities = []
        if areas:
            for _area_name in areas:
                try:
                    _f = _area_facts(_area_name)
                    # Build a minimal project-like record so _build_comparison can score it.
                    _rec = {
                        "name": _area_name,
                        "community": _area_name,
                        "price": _f.get("min_price"),
                        "bedroom_min": None,
                        "bedroom_max": None,
                        "size_min": None,
                        "size_max": None,
                        "rent_median": _f.get("rent_median"),
                        "projects_count": _f.get("projects"),
                        "listings_count": _f.get("listings"),
                        # Shown as extra rows in the app's comparison table.
                        "area_facts": {
                            "projects": _f.get("projects"),
                            "median_price": _f.get("median_price"),
                            "handover_year": (_f.get("top_year") or {}).get("year"),
                            "bedrooms": _beds_text(_f["beds"]) if _f.get("beds") else None,
                            "rentals": _f.get("listings"),
                            "rent_median": _f.get("rent_median"),
                        },
                    }
                    _area_comparison_entities.append({
                        "entity_type": "community",
                        "requested_name": _area_name,
                        "resolved_name": _area_name,
                        "data": {"projects": [_rec], "listings": []},
                    })
                except Exception:
                    pass
        _area_summary = _empty_structured_summary()
        _area_summary["comparison"] = len(_area_comparison_entities) >= 2
        _area_summary["comparison_entities"] = _area_comparison_entities
        return {
            "question": question,
            "standalone_question": question,
            "question_type": "general",
            "structured_summary": _area_summary,
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "general",
                "structured_data": {"community": [], "projects": [], "sub_communities": []},
                "documents": [],
            },
            "rag_chain": rag_chain,
            "conversation_memory": conversation_memory,
            "use_fast": True,
            "fast_answer": compared,
            "context": None,
            "timing_ms": timing_ms,
            "ask_started": ask_started,
            "small_talk": None,
        }

    transaction_turn = None if explanation else await asyncio.to_thread(
        _transaction_turn, question, conversation_memory
    )
    if transaction_turn is not None:
        transaction_turn["timing_ms"] = timing_ms
        transaction_turn["ask_started"] = ask_started
        transaction_turn["rag_chain"] = rag_chain
        transaction_turn["conversation_memory"] = conversation_memory
        return transaction_turn

    community_list = await asyncio.to_thread(_community_list_turn, question)
    if community_list is not None:
        community_list["timing_ms"] = timing_ms
        community_list["ask_started"] = ask_started
        community_list["rag_chain"] = rag_chain
        community_list["conversation_memory"] = conversation_memory
        return community_list

    broker_turn = await asyncio.to_thread(
        _broker_turn, question, conversation_memory
    )
    if broker_turn is not None:
        broker_turn["timing_ms"] = timing_ms
        broker_turn["ask_started"] = ask_started
        broker_turn["rag_chain"] = rag_chain
        broker_turn["conversation_memory"] = conversation_memory
        return broker_turn

    wanted_place = await asyncio.to_thread(
        _ambiguous_place_question, question, conversation_memory
    )
    if wanted_place is False:
        coverage = _empty_structured_summary()
        return {
            "question": question,
            "standalone_question": question,
            "question_type": "general",
            "structured_summary": coverage,
            "documents": [],
            "investment_analysis": None,
            "retrieval_result": {
                "question_type": "general",
                "structured_data": {"community": [], "projects": [], "sub_communities": []},
                "documents": [],
            },
            "rag_chain": rag_chain,
            "conversation_memory": conversation_memory,
            "use_fast": True,
            "fast_answer": (
                "I only cover Dubai real estate. "
                "Ask about an area such as Dubai Marina, Business Bay, or Palm Jumeirah."
            ),
            "context": None,
            "timing_ms": timing_ms,
            "ask_started": ask_started,
            "small_talk": None,
        }
    if wanted_place:
        choice = _place_choice_turn(question, wanted_place, conversation_memory)
        choice["timing_ms"] = timing_ms
        choice["ask_started"] = ask_started
        choice["rag_chain"] = rag_chain
        choice["conversation_memory"] = conversation_memory
        return choice

    from app.answers.intent_route import classify_intent
    from app.answers.intent_turns import predict_turn, recommend_data_turn

    route = classify_intent(question, conversation_memory)
    if route.get("intent") == "predict":
        predicted = await asyncio.to_thread(
            predict_turn, question, conversation_memory, route
        )
        if predicted is not None:
            predicted["timing_ms"] = timing_ms
            predicted["ask_started"] = ask_started
            predicted["rag_chain"] = rag_chain
            predicted["conversation_memory"] = conversation_memory
            return predicted

    compare_shown = await asyncio.to_thread(
        _compare_shown_turn, question, conversation_memory
    )
    if compare_shown is not None:
        compare_shown["timing_ms"] = timing_ms
        compare_shown["ask_started"] = ask_started
        compare_shown["rag_chain"] = rag_chain
        compare_shown["conversation_memory"] = conversation_memory
        return compare_shown

    shortlist_turn = await asyncio.to_thread(
        _shortlist_recommend_turn, question, conversation_memory
    )
    if shortlist_turn is not None:
        shortlist_turn["timing_ms"] = timing_ms
        shortlist_turn["ask_started"] = ask_started
        shortlist_turn["rag_chain"] = rag_chain
        shortlist_turn["conversation_memory"] = conversation_memory
        return shortlist_turn

    if route.get("intent") == "recommend":
        rec_turn = await asyncio.to_thread(
            recommend_data_turn, question, conversation_memory, route
        )
        if rec_turn is not None:
            rec_turn["timing_ms"] = timing_ms
            rec_turn["ask_started"] = ask_started
            rec_turn["rag_chain"] = rag_chain
            rec_turn["conversation_memory"] = conversation_memory
            return rec_turn

    # With the agent on, on-screen attribute follow-ups ("budget for each")
    # go through the agent so intent is understood from conversation context.
    prefer_agent_followup = (
        _agent_enabled(components)
        and bool(getattr(conversation_memory, "active_candidates", None) or [])
        and is_group_attribute_question(question)
    )
    if not prefer_agent_followup:
        shown_attr = _shown_attribute_response(
            question, conversation_memory, timing_ms, ask_started, rag_chain
        )
        if shown_attr is not None:
            return shown_attr

    agent_question = question
    # Sales paging is handled by dialogue_state + _transaction_turn. Do not
    # rewrite "show me more" into a fake project-name search string.
    if (
        route.get("kind") == "show_more"
        and _dialogue_action(conversation_memory) not in {"sales_count", "sales_list"}
    ):
        prior = prior_anchor_question(conversation_memory, question)
        if prior:
            agent_question = (
                f"{prior.rstrip('.?!')}. "
                "Show additional options for the same request, not the same list again."
            )
    if not prefer_agent_followup:
        project_detail = await asyncio.to_thread(
            _project_detail_turn, question, conversation_memory
        )
        if project_detail is not None:
            project_detail["timing_ms"] = timing_ms
            project_detail["ask_started"] = ask_started
            project_detail["rag_chain"] = rag_chain
            project_detail["conversation_memory"] = conversation_memory
            return project_detail
        place_detail = await asyncio.to_thread(
            _place_detail_turn, question, conversation_memory
        )
        if place_detail is not None:
            place_detail["timing_ms"] = timing_ms
            place_detail["ask_started"] = ask_started
            place_detail["rag_chain"] = rag_chain
            place_detail["conversation_memory"] = conversation_memory
            return place_detail

    # Already tried agent-first above when enabled; do not burn a second pass.
    if not _agent_enabled(components):
        agent_turn = await _try_agent_turn(
            question, components, timing_ms, ask_started
        )
        if agent_turn is not None:
            return agent_turn

    # Agent unavailable: fall back to structured on-screen attribute answers.
    if prefer_agent_followup:
        shown_attr = _shown_attribute_response(
            question, conversation_memory, timing_ms, ask_started, rag_chain
        )
        if shown_attr is not None:
            return shown_attr
        project_detail = await asyncio.to_thread(
            _project_detail_turn, question, conversation_memory
        )
        if project_detail is not None:
            project_detail["timing_ms"] = timing_ms
            project_detail["ask_started"] = ask_started
            project_detail["rag_chain"] = rag_chain
            project_detail["conversation_memory"] = conversation_memory
            return project_detail

    rewrite_started = time.perf_counter()
    question_for_search = prepare_user_question(agent_question) or agent_question
    if route.get("kind") == "show_more" and agent_question != question:
        standalone_question = agent_question
        timing_ms["rewrite"] = 0
    else:
        standalone_question = validate_rewrite(
            question_for_search, await conversation_memory.rewrite_question(question_for_search)
        )
        timing_ms["rewrite"] = _elapsed_ms(rewrite_started)

    context = conversation_memory.context()
    context["current_user_question"] = question_for_search
    result = await hybrid_retriever.retrieve(
        question=standalone_question,
        conversation_context=context,
    )
    timing_ms.update(result.get("timing_ms") or {})

    question_type = result.get(
        "question_type",
        "general"
    )

    structured_data = result.get(
        "structured_data",
        {}
    )

    documents = result.get(
        "documents",
        []
    )

    structured_summary = {
        "community": structured_data.get(
            "community",
            []
        ),
        "projects": structured_data.get(
            "projects",
            []
        ),
        "sub_communities": structured_data.get(
            "sub_communities",
            []
        ),
        "listings": structured_data.get(
            "listings",
            []
        ) or result.get("listings", []),
        "listing_total": structured_data.get("listing_total"),
        "catalog": structured_data.get("catalog", False),
        "catalog_place": structured_data.get("catalog_place"),
        "project_total": structured_data.get("project_total"),
        "community_total": structured_data.get("community_total"),
        "budget_miss": bool(
            result.get("budget_miss", structured_data.get("budget_miss", False))
        ),
        "asked_max_price": result.get(
            "asked_max_price", structured_data.get("asked_max_price")
        ),
        "lowest_price": result.get(
            "lowest_price", structured_data.get("lowest_price")
        ),
        "comparison": structured_data.get("comparison", False),
        "comparison_entities": structured_data.get("comparison_entities") or [],
        "filter_no_match": result.get(
            "filter_no_match",
            structured_data.get(
                "filter_no_match",
                False
            )
        ),
        "filter_evidence_projects": result.get(
            "filter_evidence_projects",
            structured_data.get(
                "filter_evidence_projects",
                []
            )
        ) or [],
        "filter_evidence_listings": result.get(
            "filter_evidence_listings",
            structured_data.get(
                "filter_evidence_listings",
                []
            )
        ) or [],
        "understood_subject": structured_data.get("understood_subject"),
        "understood_kind": structured_data.get("understood_kind"),
        "closest_match": structured_data.get("closest_match"),
        "ambiguous_label": structured_data.get("ambiguous_label"),
    }

    investment_analysis = None
    investment_started = time.perf_counter()

    if question_type == "investment":
        try:
            investment_analysis = (
                investment_analyzer.analyze(
                    structured_summary
                )
            )
        except Exception:
            investment_analysis = None

    timing_ms["investment"] = _elapsed_ms(investment_started)

    comparison_built = _build_comparison(structured_summary)
    if comparison_built:
        structured_summary["comparison_view"] = comparison_built["sides"]

    open_recommend = None
    projects_for_rank = [
        project for project in (structured_summary.get("projects") or [])
        if isinstance(project, dict) and project.get("name")
    ]
    if question_type == "investment" and len(projects_for_rank) >= 2:
        from app.answers.recommend import format_shortlist, rank_projects, wanted_bedrooms
        open_recommend = rank_projects(
            projects_for_rank,
            wanted_beds=wanted_bedrooms(standalone_question),
            goal="invest",
        )
        structured_summary["recommendation"] = open_recommend.get("recommendation")
        if investment_analysis is not None:
            investment_analysis = dict(investment_analysis)
            investment_analysis["project_recommendation"] = open_recommend.get("recommendation")
            investment_analysis["recommendation_text"] = format_shortlist(
                open_recommend,
                question=standalone_question,
                assumptions=(
                    "Ranked on price, size, sales/transactions and rental activity."
                ),
            )

    use_fast = _is_fast_structured_question(
        question=standalone_question,
        question_type=question_type,
        structured_summary=structured_summary,
        documents=documents,
    )
    if comparison_built:
        use_fast = True
    elif open_recommend is not None:
        use_fast = True
    elif re.search(
        r"\b(?:which of these|which ones|which of those|which of the)\b",
        f"{question} {standalone_question}",
        flags=re.IGNORECASE,
    ) and (
        structured_summary.get("listings")
        or structured_summary.get("filter_evidence_listings")
        or structured_summary.get("projects")
        or structured_summary.get("filter_evidence_projects")
    ):
        use_fast = True
    if (
        not documents
        and not structured_summary.get("projects")
        and structured_summary.get("understood_subject")
        and not structured_summary.get("filter_no_match")
    ):
        use_fast = True

    if comparison_built:
        fast_answer = comparison_built["answer"]
        context = None
    elif open_recommend is not None:
        from app.answers.recommend import format_shortlist
        fast_answer = format_shortlist(
            open_recommend,
            question=standalone_question,
            assumptions=(
                "Ranked on price, size, sales/transactions and rental activity."
            ),
        )
        context = None
    elif use_fast:
        fast_answer = _build_fast_structured_answer(
            question=standalone_question,
            structured_summary=structured_summary,
        )
        context = None
    else:
        fast_answer = None
        context = context_builder.build_context(
            structured_summary=structured_summary,
            investment_analysis=investment_analysis,
            document_results=documents,
            community_results=structured_data.get(
                "community",
                []
            )
        )

    return {
        "question": question,
        "standalone_question": standalone_question,
        "question_type": question_type,
        "structured_summary": structured_summary,
        "documents": documents,
        "investment_analysis": investment_analysis,
        "retrieval_result": result,
        "rag_chain": rag_chain,
        "conversation_memory": conversation_memory,
        "use_fast": use_fast,
        "fast_answer": fast_answer,
        "context": context,
        "timing_ms": timing_ms,
        "ask_started": ask_started,
    }


def _ensure_prepared_turn(prepared):
    """Fill required finalize keys so a partial fast-turn never KeyErrors."""
    if not isinstance(prepared, dict):
        return prepared
    prepared.setdefault("documents", [])
    prepared.setdefault("investment_analysis", None)
    prepared.setdefault("structured_summary", _empty_structured_summary())
    prepared.setdefault(
        "retrieval_result",
        {
            "question_type": prepared.get("question_type") or "general",
            "structured_data": {
                "community": [],
                "projects": [],
                "sub_communities": [],
            },
            "documents": [],
        },
    )
    prepared.setdefault("timing_ms", {})
    prepared.setdefault("question", "")
    prepared.setdefault("standalone_question", prepared.get("question") or "")
    prepared.setdefault("question_type", "general")
    return prepared


_NO_ANSWER = ("The AI service is busy right now. "
              "Please try again in a moment.")


def _continues_financial_context(decision, scenario):
    """Retain a checked scenario across related turns without applying it to a new task."""
    if not (scenario or {}).get("strategy_inputs") or decision.get("task_relation") not in {"continue", "review"}:
        return False
    if any(decision.get(k) for k in ("project", "place", "developer", "actions", "secondary_actions")):
        return False
    action = decision.get("requested_action")
    if action in {"recall", "repeat_answer"}:
        return True
    if decision.get("route") in {"guidance", "clarify"}:
        return decision.get("information_source") in {"conversation", "user_inputs"} and not decision.get("operands")
    if action == "calculate" and decision.get("route") == "buyer_calculation":
        from app.answers.finance_calc import _SCENARIO_FIELDS
        kind = decision.get("calculation")
        return kind == scenario.get("kind") or (
            kind not in _SCENARIO_FIELDS and decision.get("information_source") in {"conversation", "user_inputs"})
    return False


def _finalize_acot_turn(prepared, answer, answer_started, *, defer_freshness=False):
    prepared = _ensure_prepared_turn(prepared)
    answer = public_answer_text(answer)
    timing_ms = dict(prepared.get("timing_ms") or {})
    timing_ms["answer"] = _elapsed_ms(answer_started)
    if prepared.get("ask_started") is not None:
        timing_ms["ask"] = _elapsed_ms(prepared["ask_started"])

    memory = prepared.get("conversation_memory")
    if memory is not None and hasattr(memory, "update"):
        result = prepared["retrieval_result"]
        state = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
        structured = prepared["structured_summary"] or {}
        if prepared.get("shown_comparison") and structured.get("projects"):
            result = {**result, "_compared_projects": structured["projects"]}
        if structured.get("brokers") and not result.get("_displayed_agents"):
            # The agent cards the buyer saw, so "their BRN" / "the second agent" resolve next turn.
            result = {**result, "_displayed_agents": [
                {key: row.get(key) for key in ("name", "brn", "card_rank", "card_expiry_date")
                 if row.get(key) not in (None, "")}
                for row in structured["brokers"] if isinstance(row, dict) and (row.get("name") or row.get("brn"))]}
        if state.get("action") in {"sales_list", "sales_count", "sales_stat"} and (
                structured.get("transactions") or prepared.get("action_status") == "verified"
                and (prepared.get("semantic_execution") or {}).get("action") in {"sales_list", "sales_count", "sales_stat"}):
            result = {**result, "_sales_search_scope": {key: state[key] for key in (
                "place", "sale_project_key", "beds", "budget_aed", "strict_budget", "sale_property_type", "sales_window", "sales_scope", "year", "month"
            ) if state.get(key) is not None}}
        if prepared.get("memory_information_source") or prepared.get("buyer_statements") or prepared.get("intent_attempt"):
            result = {**result, "_information_source": prepared.get("memory_information_source"),
                      "_buyer_statements": prepared.get("buyer_statements"), "_intent_attempt": prepared.get("intent_attempt")}
        memory.update(
            user_question=prepared["question"],
            standalone_question=prepared["standalone_question"],
            answer=answer,
            retrieval_result=result,
        )
        # Only an accepted, finalized calculation can become the next turn's basis.
        if prepared.get("_strategy_update"):
            memory.finance_scenario = prepared["_strategy_update"]
        elif not prepared.get("_keep_strategy") and (getattr(memory, "finance_scenario", None) or {}).get("strategy_inputs"):
            memory.finance_scenario = None

    response = build_frontend_response(
        question=prepared["question"],
        standalone_question=prepared["standalone_question"],
        answer=answer,
        question_type=prepared["question_type"],
        structured_summary=prepared["structured_summary"],
        documents=prepared.get("documents") or [],
        investment_analysis=prepared.get("investment_analysis"),
    )
    response.setdefault("meta", {})["timing_ms"] = timing_ms
    if prepared.get("semantic_execution") is not None:
        response["meta"]["semantic_execution"] = prepared["semantic_execution"]
    if defer_freshness or prepared.get("advice_kind") in {"recall", "validation_limitation"}:
        response["meta"]["data_through"] = None
    else:
        try:
            from app.listings.tools import latest_sale_date
            response["meta"]["data_through"] = latest_sale_date()
        except Exception:
            pass
    if prepared.get("agent"):
        response["meta"]["agent"] = prepared["agent"]
    # Suggested next questions — same chips stream clients get via `followups`.
    followups = [] if prepared.get("advice_kind") == "validation_limitation" else _followup_questions(prepared)
    if followups:
        response["followups"] = [public_answer_text(text) for text in followups]
    companion = prepared.get("broker_companion")
    if isinstance(companion, dict):
        response["companion"] = {
            "source": companion.get("source"),
            "leads": companion.get("leads") or [],
            "draft": public_summary_text(companion.get("draft")),
            "suggestions": [public_answer_text(text) for text in (companion.get("suggestions") or followups or [])],
            "claimCandidates": companion.get("claimCandidates") or [],
        }
    return response


_ASKS_FOR_REPEAT = re.compile(r"\b(?:repeat|again|same (?:answer|thing|list|one)|say (?:that|it) again|restate)\b", re.I)


def _repeats_previous_answer(question, prepared, memory) -> bool:
    """True when a database answer copies the last reply although the user asked something new."""
    from difflib import SequenceMatcher

    turns = getattr(memory, "turns", None) or []
    if not turns or not prepared.get("use_fast") or prepared.get("repeat_answer"):
        return False
    previous = turns[-1]
    asked = " ".join((question or "").casefold().split())
    if asked == " ".join((previous.get("user_question") or "").casefold().split()) or _ASKS_FOR_REPEAT.search(asked):
        return False
    if len(asked.split()) <= 3:  # "jvc", "yes", "1 bedroom": a reply confirming scope may rightly give the same answer
        return False
    before, now = (previous.get("answer") or "")[:1500], (prepared.get("fast_answer") or "")[:1500]
    update = prepared.get("_strategy_update") or {}
    if prepared.get("verified_calculation") and update.get("strategy_inputs"):
        prior = getattr(memory, "finance_scenario", None) or {}
        # Recalculation can change just a few amounts in otherwise identical prose.
        if (prior.get("kind") == update.get("kind") and prior.get("strategy_inputs")
                and prior["strategy_inputs"] != update["strategy_inputs"]
                and re.findall(r"\d+", before) != re.findall(r"\d+", now)):
            return False
    # ponytail: 0.85 text similarity; staging chats show real repeats at 0.99-1.0.
    return bool(before and now) and SequenceMatcher(None, before, now).ratio() > 0.85


async def _prepare_chat_turn(question, components, language, *, repair_decision=None):
    """Prepare a turn; if it only repeats the last reply to a new question, retry once without stale follow-up state."""
    from copy import deepcopy

    memory = components.get("conversation_memory")
    snapshot = None
    if memory is not None and getattr(memory, "turns", None):
        snapshot = deepcopy({key: value for key, value in vars(memory).items() if key != "llm_client"})
    prepared = await _prepare_chat_turn_once(question, components, language, repair_decision=repair_decision)
    if snapshot is None or not _repeats_previous_answer(question, prepared, memory):
        return prepared
    previous = snapshot.get("dialogue_state") or {}
    current = memory.get_dialogue_state() if hasattr(memory, "get_dialogue_state") else {}
    if (prepared.get("_ranked_areas") and current.get("action") == previous.get("action") == "area_rank"
            and [r["place"] for r in prepared["_ranked_areas"]] == (current.get("last_result") or {}).get("communities")
            and (any(current.get(k) != previous.get(k) for k in ("beds", "budget_aed", "ready_only", "limit"))
                 or (current.get("last_result") or {}).get("operator") != (previous.get("last_result") or {}).get("operator"))):
        # A re-run for a changed cohort can share the same prose and even the same winners.
        return prepared
    # Matching text is expected when the same query still has the same latest
    # records. Require a new lookup, identical scope and matching delivered rows.
    page = current.get("displayed_sales") or {}
    old_page = previous.get("displayed_sales") or {}
    if (prepared.get("sale_selection") and current.get("action") == previous.get("action") == "sales_list"
            and page.get("observed_at") and page["observed_at"] != old_page.get("observed_at")
            and page.get("records") and page["records"] == old_page.get("records")
            and page["records"] == (prepared.get("structured_summary") or {}).get("transactions")
            and page.get("order") == old_page.get("order") and page.get("next_offset") == old_page.get("next_offset")):
        from app.answers.plan_scope import same_sale_page_scope
        if same_sale_page_scope(page, current) and same_sale_page_scope(page, previous):
            return prepared
    comparison = current.get("analysis_context") or {}
    earlier = previous.get("analysis_context") or {}
    if (prepared.get("comparison_has_internal_evidence") and comparison and earlier
            and any(comparison.get(field) != earlier.get(field)
                    for field in ("areas", "scope", "market_measures", "date_from", "date_to"))):
        # A new period or filter can change a few cells in an otherwise identical table.
        # Keep the verified comparison instead of clearing the context it was scoped to.
        return prepared
    project_comparison = (prepared.get("retrieval_result") or {}).get("_project_market_comparison") or {}
    earlier_projects = (snapshot["turns"][-1].get("project_market_comparison") or {}) if snapshot.get("turns") else {}
    if (prepared.get("comparison_has_internal_evidence") and project_comparison and earlier_projects
            and any(project_comparison.get(field) != earlier_projects.get(field)
                    for field in ("projects", "date_from", "date_to", "bedrooms", "bedroom_groups", "home_type", "metrics"))):
        return prepared
    filters = ("catalog_areas", "budget_aed", "search_budget_operator", "beds", "ready_only",
               "search_property_type", "search_developers")
    summary = prepared.get("structured_summary") or {}
    # Two different caps can both return zero. A fresh empty lookup has no
    # project page, so compare its actual boundary with the applied state.
    empty_lookup = prepared.get("_empty_budget_lookup")
    if (empty_lookup and previous.get("action") == current.get("action") == "search"
            and previous.get("place") == current.get("place") and current.get("place")
            and empty_lookup == (current["place"], current.get("budget_aed"), current.get("search_budget_operator"))
            and any(previous.get(k) != current.get(k) for k in ("budget_aed", "search_budget_operator"))
            and not summary.get("projects")):
        return prepared
    # Single-community pages store their verified place separately from catalog_areas.
    # Require a freshly scoped catalog page before accepting similar-looking results.
    browse = getattr(memory, "project_browse", None) or {}
    saved = browse.get("scope") or {}
    single_area_edit = (
        previous.get("action") == current.get("action") == "search"
        and current.get("place") and previous.get("place") == current["place"] == summary.get("catalog_place")
        and not previous.get("catalog_areas") and not current.get("catalog_areas")
        and (prepared.get("retrieval_result") or {}).get("_catalog_page")
        and summary.get("projects") and not summary.get("budget_miss")
        and all(saved.get(key) == current.get(key) for key in ("place", *filters))
    )
    if ((previous.get("catalog_areas") and current.get("catalog_areas") or single_area_edit)
            and summary.get("search_page")
            and any(current.get(field) != previous.get(field) for field in filters)):
        # A verified filter change may leave the same projects eligible.
        # Retrying without the purchase scope would discard the requested edit.
        return prepared
    logging.getLogger("acot.repeat").warning("Repeated answer to a new question; retrying without follow-up state")
    vars(memory).update(snapshot)
    memory.set_dialogue_state({"action": "general"})
    memory.active_candidates = []
    memory.project_browse = None
    return await _prepare_chat_turn_once(question, components, language, repair_decision=repair_decision)


def _agent_answers(components) -> bool:
    """The reasoning agent answers this turn (a broker CRM turn goes to the CRM companion first)."""
    from app.agent import loop as agent

    profile = components.get("profile") or {}
    crm = ((components.get("audience") or "buyer") == "broker" and isinstance(profile, dict)
           and isinstance(profile.get("companion"), dict) and profile["companion"].get("kind"))
    return agent.enabled() and not crm


async def _prepare_chat_turn_once(question, components, language, *, repair_decision=None):
    from app.answers.chat_language import simple_search_question, uses_hindi, validated_english_question
    from app.answers.response_validation import writer_market_evidence
    from app.answers.turn_resolve import resolve_contextual_turn
    from app.retrieval.evidence_capture import capture_evidence

    memory = components.get("conversation_memory")
    generate = _llm_generate_from(memory, components)
    decision = repair_decision
    canonical = None
    if _agent_answers(components):
        canonical = question  # the agent reads the user's own words: no planner or translation call first
    elif uses_hindi(question) and generate and simple_search_question(question) is None:
        if decision is None:
            decision = await resolve_contextual_turn(question, memory, generate)
        canonical = validated_english_question(question, (decision or {}).get("canonical_question"))
    if canonical is None:
        canonical = await english_search_question(question, generate)
    # Each attempt owns its receipts. A discarded repeat/retry cannot feed the
    # writer or the judge with data from an earlier execution scope.
    with capture_evidence() as receipts:
        if canonical is None:
            prepared = _fast_answer(question, HINDI_CLARIFY if language == "hi" else
                                    "Which area or project would you like to know about, and what should I check?")
            prepared["conversation_memory"] = memory
        elif decision:
            if repair_decision is not None:
                components["_reviewed_route"] = True
            try:
                prepared = await _prepare_acot_turn(canonical, components, semantic_decision=decision, input_question=question)
            finally:
                components.pop("_reviewed_route", None)
        else:
            prepared = await _prepare_acot_turn(canonical, components, input_question=question)
    evidence = list(reversed(receipts))
    if components.get("_judge_staged"):
        prepared.setdefault("response_judge_evidence", {})["retrieval_receipts"] = evidence
    if not prepared.get("use_fast") and (market_evidence := writer_market_evidence(evidence)):
        prepared["writer_market_evidence"] = market_evidence
    prepared["question"] = question
    if language == "hi" and not prepared.get("repeat_answer"):
        answer = await _render_chat_answer(prepared)
        companion_suffix = prepared.pop("companion_suffix", None)
        if companion_suffix:
            answer += f"\n\n{companion_suffix}"
        if not components.get("_judge_staged"):
            answer = _with_requirement_coverage(prepared, answer)
        prepared.pop("requirements", None)
        if components.get("_judge_staged"):
            prepared["response_judge_original_language_answer"] = review_text(answer)
        prepared["fast_answer"] = await hindi_answer(
            public_answer_text(answer), prepared, _llm_generate_from(memory, components)
        )
        prepared["use_fast"] = True
        prepared["reply_language"] = "hi"
    return prepared



def _answer_writer_inputs(prepared):
    inputs = {"question": prepared["standalone_question"], "context": prepared["context"],
              "question_type": prepared["question_type"]}
    if market_evidence := prepared.get("writer_market_evidence"):
        inputs["market_evidence"] = market_evidence
    return inputs


async def _render_chat_answer(prepared):

    # Temporary response debugging
    print("\n========== RESPONSE DEBUG ==========")
    print("Question Type:", prepared.get("question_type"))
    print("Use Fast:", prepared.get("use_fast"))
    print("Context Length:", len(prepared.get("context") or ""))

    if prepared["use_fast"]:
        print("Response Mode: PYTHON FORMATTER")
        answer = prepared["fast_answer"]
    else:
        print("Response Mode: LLM GENERATION")

        answer = await prepared["rag_chain"].generate_answer(**_answer_writer_inputs(prepared))

    print("====================================\n")

    return answer if (answer or "").strip() else _NO_ANSWER



def _with_requirement_coverage(prepared, answer):
    from app.answers.requirement_coverage import coverage_note

    if answer == _NO_ANSWER:
        return answer
    from app.answers.plan_scope import covered_by_verified_quote
    verified = [item["request"] for item in prepared.get("requested_action_coverage") or () if item["status"] == "verified" and not item.get("exact_quote_only")]
    exact_verified = {" ".join(item["request"].casefold().split()).strip(" .!?;:।") for item in prepared.get("requested_action_coverage") or () if item["status"] == "verified" and item.get("exact_quote_only")}
    from app.answers.compound_inputs import covers_action

    from app.answers.whole_request import covered_requirement

    scenario_family = prepared.get("verified_scenario_family")
    evidence_family = prepared.get("covered_evidence_family")
    requirements = [(kind, quote) for kind, quote in prepared.get("requirements") or ()
                    if not any(covered_by_verified_quote(quote, request) for request in verified)
                    and not (kind == "comparison" and " ".join(quote.casefold().split()).strip(" .!?;:।") in exact_verified)
                    and not (prepared.get("covered_total_cost_yield") and kind == "comparison"
                             and re.fullmatch(r"(?:and\s+)?(?:how\s+does\s+(?:that|it|this)\s+compare\s+to|(?:compare|relative)\s+to|(?:what|how much)\s+.*?\bon)\s+(?:the\s+)?(?:whole outlay|total (?:acquisition )?cost|total investment|all[- ]in cost)[?.! ]*", quote, re.I))
                    and not (scenario_family and covers_action(scenario_family, quote))
                    and not (evidence_family and covered_requirement(evidence_family, quote))]
    note = coverage_note(requirements, answer, prepared)
    return f"{answer}{public_answer_text(note)}" if note else answer


async def ask_acot(question, components, language=None):
    from app.answers.response_validation import enabled

    if enabled():
        _, response = await _validated_chat_turn(question, components, reply_language(question, language))
        return response
    prepared = await _prepare_chat_turn(question, components, reply_language(question, language))
    answer_started = time.perf_counter()
    answer = await _render_chat_answer(prepared)
    if prepared.get("companion_suffix"):
        answer = f"{answer}\n\n{prepared['companion_suffix']}"
    answer = _with_requirement_coverage(prepared, answer)

    return _finalize_acot_turn(
        prepared,
        answer,
        answer_started,
    )


def _stage_judged_turn(components, memory):
    from copy import copy, deepcopy

    working = dict(components, _judge_staged=True)
    for key in ("agent_history", "profile"):
        if key in working:
            working[key] = deepcopy(working[key])
    if memory is not None:
        trial = copy(memory)
        trial.__dict__.update(deepcopy({key: value for key, value in vars(memory).items() if key != "llm_client"}))
        working["conversation_memory"] = trial
    return working


async def _judged_candidate(question, working, language, *, streaming=False, repair_plan=None):
    from app.answers.grounding import ground_project_rows
    from app.retrieval.evidence_capture import capture_evidence

    with capture_evidence() as receipts:
        prepared = (await _prepare_chat_turn(question, working, language, repair_decision=repair_plan)
                    if repair_plan is not None else await _prepare_chat_turn(question, working, language))
        prepared = _ensure_prepared_turn(prepared)
        logging.getLogger("acot.validation").info(
            "RESPONSE_DEBUG type=%s kind=%s mode=%s context_chars=%s",
            prepared.get("question_type"),
            prepared.get("advice_kind"),
            "FAST_PREPARED_ANSWER" if prepared.get("use_fast") else "LLM_GENERATION",
            len(prepared.get("context") or ""),
        )
        if streaming and not prepared["use_fast"]:
            parts = [part async for part in prepared["rag_chain"].stream_answer(**_answer_writer_inputs(prepared)) if part]
            answer = "".join(parts).strip() or _NO_ANSWER
        else:
            answer = await _render_chat_answer(prepared)
    if prepared.get("companion_suffix"):
        answer += f"\n\n{prepared['companion_suffix']}"
    summary = prepared["structured_summary"]
    summary["projects"] = ground_project_rows(summary.get("projects"))
    evidence = prepared.setdefault("response_judge_evidence", {})
    evidence.setdefault("retrieval_receipts", list(reversed(receipts)))
    scenario = prepared.get("_strategy_update")
    if prepared.get("verified_calculation") and scenario and (
            scenario.get("kind") == "portfolio_split"
            or _input_only_calculation(prepared.get("response_judge_router") or {})):
        evidence["financial_scenario"] = scenario
    brief = getattr(working.get("conversation_memory"), "buyer_brief", None)
    if brief and (prepared.get("response_judge_router") or {}).get("information_source") in {"conversation", "both"}:
        evidence["current_session_brief"] = brief
    # The judge receives the requirement statuses separately. Lexical diagnostic
    # notes are not part of the candidate and must not contradict verified facts.
    return prepared, review_text(answer)


async def _review_and_repair(question, components, memory, language, *, streaming=False):
    from app.answers import response_validation as validation

    original_context = validation.conversation_context(memory)
    working = _stage_judged_turn(components, memory)
    prepared, answer = await _judged_candidate(question, working, language, streaming=streaming)
    if answer == _NO_ANSWER:
        return prepared, None, working, {"verdict": "UNAVAILABLE"}
    if (prepared.get("small_talk") == "greeting" and _classify_small_talk(question) == "greeting"
            and prepared.get("use_fast") and answer and answer == review_text(prepared["fast_answer"])
            and not any(getattr(memory, field, None) for field in (
                "pending_place_choice", "pending_project_choice", "pending_project_sales", "pending_project_comparison",
            )) and not getattr(memory, "get_dialogue_state", lambda: {})().get("pending_action")):
        return prepared, answer, working, {"verdict": "PASS", "resolution": "deterministic_greeting"}
    if len(answer) > validation.MAX_CANDIDATE:
        return prepared, None, working, {"verdict": "UNAVAILABLE", "reason": "candidate_limit"}
    try:
        async with asyncio.timeout(validation.timeout_seconds()) as budget:
            candidate, reviewed_answer, staged, status = await _grade_and_correct(
                question, components, original_context, prepared, answer, working, language, streaming=streaming,
            )
        # Carry the absolute deadline across a possible replacement of the staged turn.
        return candidate, reviewed_answer, staged, {**status, "_review_deadline": budget.when()}
    except TimeoutError:
        payload = validation.evaluation_payload(question, original_context, prepared, answer, language)
        if verified := validation.verified_template_verdict(prepared, answer, payload, None):
            return prepared, answer, working, {
                "verdict": verified, "initial": "UNAVAILABLE", "reason": "review_timeout",
                "resolution": "verified_evidence",
            }
        return prepared, None, working, {"verdict": "UNAVAILABLE", "reason": "review_timeout"}


_DEAD_END = re.compile(r"\s*(?:I (?:couldn|could not|can(?:no|['’])t)\b|I can [^.]{0,80}\bbut not\b|Which (?:exact )?(?:property|project)\b)", re.I)


# An accepted answer that found nothing or declined: the old filters may simply not express the request
# (DLD records townhouses as Villa), so the general query gets a chance; it replaces it only with a PASS.
_NO_RECORDS = re.compile(r"\bno (?:recorded|matching|registered) (?:sales|records|transactions|rents?|contracts)\b"
                         r"|\breturned no (?:matching )?(?:records|sales)\b", re.I)


_REPORT_ASK = re.compile(
    r"(?=.*\b(?:report|breakdowns?|break\s*down|overview|summary|data|statistics|stats|analysis)\b)"
    r"(?=.*\b(?:sales?|sold|transactions?|rents?|rental|leases?|dld|ejari|market)\b)", re.I | re.S)


def _is_recommendation_plan(plan):
    return plan.get("requested_action") == "recommend" or any(
        isinstance(action, dict) and action.get("requested_action") == "recommend"
        for action in plan.get("actions") or ()
    )


def _ranked_area_browse_decision(decision, ranked_area, question):
    """An explicit project limit belongs to developments in a ranked-area follow-up."""
    if (ranked_area and decision.get("requested_action") == "sales_list"
            and decision.get("requested_metric") in (None, "recorded_sale_price")
            and not _REQUESTED_SALE_ROWS.search(question) and not _parse_sale_limit(question)
            and not re.search(r"\b(?:individual|recent|latest)\s+(?:sales|transactions|records)\b|\bprices?\b", question, re.I)
            and (limit := _REQUESTED_PROJECT_ROWS.search(question))):
        count = limit[1].casefold()
        return {**decision, "requested_action": "search", "requested_metric": None,
                "record_limit": max(1, min(int(count) if count.isdecimal() else _SALE_QUANTITIES[count], 15))}
    return decision


def _uses_ranked_area_for_project_browse(decision, ranked_area, question):
    """Reuse the ranked area only for a project browse with no scope changes."""
    from calendar import monthrange
    from datetime import date, timedelta
    from app.answers.buyer_context import property_type_value
    from app.retrieval.propai_catalog import canonical_area_name

    if (not ranked_area or decision.get("requested_action") != "search"
            or decision.get("task_relation") not in {"continue", "switch", "review"}
            or decision.get("subject") not in {None, "unspecified", "area", "shown_projects"}
            or decision.get("result_mode") == "advance"
            or any(decision.get(key) is not None for key in (
                "project", "developer", "budget_aed", "ready", "months",
                "requested_metric", "stat", "attribute", "sale_order",
            ))
            or any(decision.get(key) for key in (
                "actions", "secondary_actions", "qualifiers", "requested_metrics", "result_positions", "result_page",
                "areas_add", "areas_remove",
            ))):
        return False
    spec = ranked_area.get("spec") or {}
    prior = {item["field"]: str(item["value"]) for item in spec.get("filters") or () if item.get("op") == "eq"}
    saved_type = property_type_value(prior.get("property_type"))
    home = decision.get("home_type")
    if home not in (None, "any") and (not saved_type or property_type_value(home) != saved_type):
        return False
    if decision.get("beds") is not None and str(decision["beds"]) != prior.get("bedrooms"):
        return False
    start, end = spec.get("date_from"), spec.get("date_to")
    if start and end:
        first, last = date.fromisoformat(start), date.fromisoformat(end) - timedelta(days=1)
        prior["from_date"], prior["to_date"] = start, last.isoformat()
        complete_month = (first.year == last.year and first.month == last.month
                          and first.day == 1 and last.day == monthrange(last.year, last.month)[1])
        complete_year = first.year == last.year and (first.month, first.day, last.month, last.day) == (1, 1, 12, 31)
        copied_month = decision.get("month") or any(
            edit.get("field") == "month" and edit.get("operation") == "set" for edit in decision.get("constraints") or ()
        )
        if complete_year or complete_month and copied_month:
            prior["year"] = str(first.year)
        if complete_month:
            prior["month"] = str(first.month)
    if any(decision.get(key) is not None and str(decision[key]) != prior.get(key) for key in ("month", "year")):
        return False
    area_targets = [decision.get("place")]
    for entity in decision.get("entities") or ():
        if entity.get("kind") in {"project", "developer"}:
            return False
        if entity.get("kind") == "property_type" and (
                entity.get("role") == "exclude" or not saved_type or property_type_value(entity.get("name")) != saved_type):
            return False
        if entity.get("kind") == "area":
            if entity.get("role") == "exclude":
                return False
            name = entity.get("name")
            # A reference to the earlier result can be a description rather than
            # a place name. Only an explicit reference can change its area.
            if name and (entity.get("role") != "reference" or name.casefold() in question.casefold()):
                area_targets.append(name)
    for edit in decision.get("constraints") or ():
        field, operation, value = edit.get("field"), edit.get("operation"), edit.get("value")
        if operation == "keep" or field == "record_limit" and operation == "set":
            continue
        if operation != "set":
            return False
        if field == "area":
            area_targets.append(value)
        elif field == "property_type" and saved_type and property_type_value(value) == saved_type:
            continue
        elif field not in {"bedrooms", "month", "year", "from_date", "to_date"} or str(value) != prior.get(field):
            return False
    saved = canonical_area_name(ranked_area["place"]).casefold()
    return all(canonical_area_name(target).casefold() == saved for target in area_targets if target)


def _ranked_area_project_list(question, ranked_area, *, limit=8):
    """Browse projects in the exact area and window of the previous sales ranking."""
    from datetime import date, timedelta
    from app.answers.turn_resolve import market_today
    from app.retrieval import dld_query

    place, previous = ranked_area["place"], ranked_area["spec"]
    today = market_today()
    start = previous.get("date_from") or (today - timedelta(days=365)).isoformat()
    end = min(previous.get("date_to") or "9999", (today + timedelta(days=1)).isoformat())
    spec = {**previous, "places": [], "group_by": ["project"], "limit": limit,
            "date_from": start, "date_to": end,
            "filters": [*(previous.get("filters") or []),
                        {"field": previous["group_by"][0], "op": "eq", "value": place}]}
    sql, params = dld_query.compile_spec(spec, today)
    rows = dld_query.fetch(sql, params)
    if not rows:
        return None
    rows = [{"project": row["project"], "sales": int(row["metric_1_count_none"])} for row in rows if row.get("project")]
    if not rows:
        return None
    last = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    answer = f"Here are the top projects by registered sales in **{place}** from {start} to {last}.\n\n"
    answer += "| Project | Registered sales |\n| --- | ---: |\n" + "\n".join(
        "| " + row["project"].replace("|", "\\|") + f" | {row['sales']:,} |" for row in rows
    )
    receipt = {"source": "dld_query", "data": {"spec": {**spec, "places": [place]}, "rows": rows}}
    try:
        cards = _dld_project_list_cards([receipt], answer, "search")
    except Exception:
        logging.getLogger("acot.validation").warning("Could not link ranked area projects to catalog cards", exc_info=True)
        cards = []
    record_evidence("ranked_area_project_list", {"place": place, "from": start, "through": last, "rows": rows})
    turn = _fast_answer(question, answer, projects=cards, question_type="search")
    turn["comparison_has_internal_evidence"] = True
    return turn


def _dld_project_list_cards(receipts, answer, action):
    """Link a single-area DLD project list to exact catalog entries."""
    from app.retrieval.place_lock import norm_place
    from app.retrieval.propai_catalog import canonical_area_name, exact_project_candidates

    if action not in {"search", "project_browse", "top_projects"}:
        return []
    result = next((item["data"] for item in reversed(receipts) if item.get("source") == "dld_query"), {})
    spec = result.get("spec") or {}
    places = spec.get("places") or []
    if (spec.get("table") != "sales" or spec.get("mode") != "aggregate"
            or spec.get("group_by") != ["project"] or len(places) != 1):
        return []

    place = norm_place(canonical_area_name(places[0]))
    if not place or place in {"DUBAI", "ALL DUBAI", "UAE"}:
        return []

    def matches_area(label):
        # Catalog labels can append an alternate area name in parentheses.
        # Compare the complete label or its primary name, preserving phase numbers.
        primary = re.sub(r"\s+\([^()]+\)\s*$", "", label)
        return place in {norm_place(canonical_area_name(value)) for value in (label, primary)}

    cards = {}
    for row in result.get("rows") or []:
        name = row.get("project")
        if not name or not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", answer, re.I):
            continue
        candidates = {
            candidate["catalog_key"]: candidate
            for candidate in exact_project_candidates(name)
            if candidate.get("catalog_key")
            and any(matches_area(candidate.get(field) or "") for field in ("master_project", "area"))
        }
        if len(candidates) == 1:
            key, candidate = next(iter(candidates.items()))
            cards.setdefault(key, _verified_project_card(candidate))
    return list(cards.values())


def _input_only_calculation(plan):
    """A personal calculation cannot be repaired with unrelated market records."""
    return (
        plan.get("requested_action") == "calculate"
        and (plan.get("route") == "buyer_calculation"
             or (plan.get("route") == "delegate" and plan.get("calculation") == "handover_break_even"))
        and plan.get("calculation") != "portfolio_split"
        and plan.get("information_source") in (None, "none", "conversation", "user_inputs")
        and not set(plan.get("evidence_sources") or ()) - {"conversation", "user_inputs"}
        and bool(plan.get("operands") or plan.get("calculation"))
        and not any(plan.get(key) for key in ("actions", "secondary_actions", "project", "developer"))
        and not _requires_registered_records(plan)
    )


def _requires_registered_records(plan):
    """Public asking prices cannot stand in for a requested register or one of its metrics."""
    from app.answers.analytical_context import RENT_COMPARISON_FIELDS, SALE_COMPARISON_FIELDS
    from app.answers.plan_scope import PROJECT_RECORD_METRICS, normalize_card_sales_metric

    for step in (plan, *(plan.get("actions") or ())):
        if not isinstance(step, dict):
            continue
        action = step.get("requested_action")
        if (action in {"sales_list", "sales_count", "sales_stat", "registered_rents", "rent_stat"}
                or step.get("route") in {"area_sales", "registered_rents"}):
            return True
        sources = step.get("evidence_sources") or ()
        if {"sales", "leases"}.intersection(sources):
            return True
        metrics = {m for m in (step.get("requested_metric"), step.get("metric"), *(step.get("requested_metrics") or ()))
                   if isinstance(m, str)}
        if metrics.intersection(PROJECT_RECORD_METRICS) or metrics & {
            "registered_rent", "registered_annual_rent", "latest_sale_record", "latest_recorded_sale", "latest_transaction_date",
        }:
            return True
        # Generic rent and price measures can also refer to listings or buyer-supplied inputs.
        if "listings" in sources or "user_inputs" in sources:
            continue
        if action == "area_rank" and step.get("kind") in _AREA_RANK_TEXT:
            return True
        if action in {"area_rank", "area_comparison", "project_comparison"} and metrics & {"gross_yield", "gross_rental_yield"}:
            return True
        if metrics & RENT_COMPARISON_FIELDS or any(normalize_card_sales_metric(m) in SALE_COMPARISON_FIELDS for m in metrics):
            return True
    return False


def _has_reviewed_results(prepared):
    """A verified part of a request must survive a limitation on another part."""
    summary = prepared.get("structured_summary") or {}
    # An empty report from the same registry cannot establish zero leases
    # for a period outside its recorded coverage. Keep the reviewed dates.
    plan = prepared.get("response_judge_router") or {}
    if plan.get("requested_action") == "registered_rents" and not plan.get("actions") and not plan.get("secondary_actions"):
        for receipt in (prepared.get("response_judge_evidence") or {}).get("retrieval_receipts") or ():
            if receipt.get("source") != "registered_rent_coverage":
                continue
            for bounds in receipt.get("data") or ():
                if (isinstance(bounds, dict) and bounds.get("contract_before") and bounds.get("coverage_start")
                        and bounds["contract_before"] <= bounds["coverage_start"]):
                    return True
    return bool(
        prepared.get("verified_calculation") or prepared.get("recommendation_evidence")
        or summary.get("transactions") or summary.get("listings")
        or (summary.get("projects") and summary.get("search_page"))
        or any(item.get("status") == "verified" for item in prepared.get("requested_action_coverage") or ())
    )


async def _dld_query_rescue(question, memory, working, language, status, answer, *, direct=False):
    """When the fixed handlers end in a dead end or a failed check on a records question, answer it with the
    general DLD query engine (app/retrieval/dld_query.py), checked by the same judge. None keeps the old result."""
    from app.answers import response_validation as validation
    from app.answers.turn_resolve import market_today
    from app.retrieval import dld_query
    from app.retrieval.evidence_capture import capture_evidence

    if os.getenv("ACOT_DLD_QUERY", "1").strip().lower() in {"0", "false", "no"}:
        return None
    weak = bool(answer) and (status.get("verdict") == "VALID_LIMITATION" or bool(_NO_RECORDS.search(answer)))
    if not direct and (not working or (answer and not weak)):
        return None
    turn_memory = working.get("conversation_memory") or memory
    understood = {} if direct else getattr(turn_memory, "last_understanding", None) or {}
    from app.answers.semantic_contract import TurnContract

    if TurnContract.from_plan(understood).requires_displayed_projects:
        # This query accepts only free text, so it cannot enforce the exact
        # displayed project keys or resolve missing positions safely.
        return None
    client = getattr(turn_memory, "llm_client", None)
    if (status.get("preserve_recommendation") or understood.get("requested_action") == "recommend"
            or understood.get("information_source") == "conversation" or client is None):
        return None
    # A records-only report cannot replace a whole-project answer (details, status, plans, rents); keep it.
    if not direct and understood.get("requested_action") == "project_detail" and answer and not _DEAD_END.match(answer):
        return None
    asked = understood.get("standalone_question") or question
    from app.core.progress import report

    report("analysing", "Running a detailed query on DLD records")
    try:
        async with asyncio.timeout(60):  # Per-call ceiling also covers direct reports.
            with capture_evidence() as receipts:
                text = await _engine_answer(dld_query, asked, client, memory)
            if understood.get("requested_action") == "search":
                # An individual transaction list cannot fulfil a property browse.
                spec = next((r["data"].get("spec") or {} for r in reversed(receipts)
                             if r.get("source") == "dld_query" and r.get("data")), {})
                if text and spec.get("table") == "sales" and spec.get("mode") == "rows":
                    return None
            if not text:
                if any(row.get("source") in {"property_lookup_error", "dld_query_error"} for row in receipts):
                    status["reason"] = "lookup_failed"
                elif any(row.get("source") in {"dld_query", "dld_report"} for row in receipts):
                    status["reason"] = "records_unverified"
                logging.getLogger("acot.validation").info("dld_query_none question=%r", asked)
                return None
            prepared = {"response_judge_evidence": {"retrieval_receipts": list(reversed(receipts))},
                        "advice_kind": "dld_query", "response_judge_router": understood}
            payload = validation.evaluation_payload(question, validation.conversation_context(memory), prepared, text, language)
            review = await validation.review(payload, validation.judge_generator(client))
    except Exception:
        status["reason"] = "lookup_failed"
        logging.getLogger("acot.validation").warning("DLD query rescue failed", exc_info=True)
        return None
    if not review and not direct:
        # A web answer would depend on the same unavailable judge.
        status["reason"] = "review_unavailable"
    if not review or review["verdict"] not in validation.ACCEPTED or (weak and review["verdict"] != "PASS"):
        if review and not direct:
            status["reason"] = "records_unverified"
        logging.getLogger("acot.validation").info("dld_query_rejected verdict=%s reason=%s answer=%r",
                                                  (review or {}).get("verdict"), (review or {}).get("reason", "")[:300], text[:300])
        return None
    logging.getLogger("acot.validation").info("dld_query_rescue was=%s now=%s", status.get("verdict"), review["verdict"])
    projects = []
    if review["verdict"] == "PASS":
        try:
            projects = await asyncio.to_thread(_dld_project_list_cards, receipts, text, understood.get("requested_action"))
        except Exception:
            logging.getLogger("acot.validation").warning("Could not link DLD project results to catalog cards", exc_info=True)
    turn = {**_fast_answer(question, text, projects=projects), **prepared}
    evidence = next((item["data"] for item in reversed(receipts) if item.get("source") == "dld_query"), {})
    spec = evidence.get("spec") or {}
    rows = evidence.get("rows") or []
    group = spec.get("group_by")
    if (understood.get("requested_action") == "area_rank" and spec.get("table") == "sales"
            and spec.get("mode") == "aggregate" and group in (["community"], ["dld_area"])
            and spec.get("metrics") == [{"fn": "count", "field": "none"}]
            and spec.get("order_dir") == "desc" and spec.get("order_by") == "metric_1"
            and len(rows) == 1 and (place := rows[0].get(group[0]))
            and place.casefold() in text.casefold()):
        turn["retrieval_result"]["_dld_ranked_area"] = {"place": place, "spec": spec}
    return turn, text, {**status, "verdict": review["verdict"], "resolution": "dld_query"}


_PUBLIC_LABEL = {"en": "From public sources", "hi": "सार्वजनिक स्रोतों से"}

_MERGE_PROMPT = """Write one reply to the customer's question, in {language}.
Part A comes from ACOT's own records and takes precedence. Keep every fact, figure, date and name in Part A
exactly. Drop a Part A statement that something is unavailable or unconfirmed only where Part B now answers it.
Part B comes from public web pages. Present its facts as public information (for example "the developer's
materials list ..."), never as ACOT's records. Advertised prices are not registered sales. If Part B conflicts
with Part A, keep Part A and leave out the conflicting Part B claim. Add nothing that is in neither part.
For availability questions, lead with matching advertised examples and distinguish them from historical
benchmarks. An advertisement does not confirm availability. Preserve the scope of each source's limitations.
Only call a source official if its provenance is established. Preserve individual unit numbers exactly.
For published plans, report unit references and sizes by building. Omit ambiguous layout totals:
units, distinct sizes and distinct designs are different measures. Refer to attached files by label only.
Answer the question first, then the details. Keep the formatting simple. Do not name websites or URLs.

Question: {question}

Part A (ACOT records):
{internal}

Part B (public sources):
{public}"""


async def _merge_public_answer(question, internal, public, language, client, *, retain_sections=False):
    """One reply from our reviewed answer and the public facts. Falls back to a labelled public section when the
    rewrite fails or loses any of our figures."""
    from app.answers.chat_language import _numbers

    appended = f"{internal}\n\n**{_PUBLIC_LABEL.get(language, _PUBLIC_LABEL['en'])}**\n{public}"
    if retain_sections:
        return appended
    try:
        async with asyncio.timeout(30):
            merged = str(await client.generate(_MERGE_PROMPT.format(
                language="Hindi" if language == "hi" else "English",
                question=question, internal=internal, public=public)) or "").strip()
    except Exception:
        logging.getLogger("acot.validation").warning("Public answer merge failed", exc_info=True)
        return appended
    if not merged.strip() or set(_numbers(internal)) - set(_numbers(merged)):
        logging.getLogger("acot.validation").info("public_merge_kept_sections")
        return appended
    return merged


async def _public_search_turn(question, memory, working, language, status, answer, internal=None):
    """Our records could not answer all of it (a limitation, no answer, or an accepted answer with reviewed gaps):
    search public web sources for the open parts only and check the result with the same judge. An answer from our
    records stays and is combined with the public facts into one reply. The judge also sees the receipts from our
    records (`internal`), so a public claim that contradicts them fails. None keeps the old result."""
    from app.answers import response_validation as validation
    from app.core.progress import report
    from app.retrieval.evidence_capture import capture_evidence
    from app.retrieval.web_context import public_answer

    if os.getenv("ACOT_PUBLIC_SEARCH", "1").strip().lower() in {"0", "false", "no"}:
        return None
    gaps = status.get("public_gaps") or []
    if status.get("internal_gaps_only") and not gaps:
        return None
    if answer and status.get("verdict") != "VALID_LIMITATION" and not gaps:
        return None
    turn_memory = (working or {}).get("conversation_memory") or memory
    understood = getattr(turn_memory, "last_understanding", None) or {}
    client = getattr(turn_memory, "llm_client", None)
    if understood.get("information_source") == "conversation" or client is None:
        return None  # about this chat itself, not the market
    asked = understood.get("standalone_question") or question
    if gaps:
        asked = f"{asked}\nAnswer only these parts: {'; '.join(gaps)}"
    own = [row for row in ((internal or {}).get("response_judge_evidence") or {}).get("retrieval_receipts") or ()
           if row.get("source") not in {"public_web_search", "web_sources"}]
    report("analysing", "Searching public sources")
    try:
        async with asyncio.timeout(60):
            found = await asyncio.to_thread(public_answer, asked, answer)
            if not found:
                logging.getLogger("acot.validation").info("public_search_none question=%r", asked)
                return None
            sources = found.get("sources") or []
            text = found["text"]
            if not sources or not text.strip():
                return None
            if answer:
                report("analysing", "Combining our records with public sources")
                from app.answers.public_language import wants_one_sentence

                # Keep the reviewed page or file list intact. The combined response
                # still needs to pass the same evidence review below.
                summary = (internal or {}).get("structured_summary") or {}
                retain = bool(
                    gaps and status.get("verdict") in validation.ACCEPTED
                    and language == "en" and not wants_one_sentence(question)
                    and (summary.get("search_page") and summary.get("projects")
                         or any(doc.get("document_type") == "official_document"
                                for doc in (internal or {}).get("documents") or []))
                )
                text = await _merge_public_answer(question, answer, text, language, client, retain_sections=retain)
            with capture_evidence() as receipts:
                record_evidence("public_web_search", {
                    "question_searched": asked, "answer_from_web_search": found["text"], "cited_sources": sources,
                    "platform_records_result": {"verdict": status.get("verdict"),
                                                "answer": answer or "no verified answer from ACOT's own records"},
                    "note": "The public section's facts come from the cited public pages. ACOT's own records "
                            "take precedence over them."})
            # The judge's evidence is size-bounded: the public receipt goes first so our own rows cannot crowd it out.
            prepared = {"response_judge_evidence": {"retrieval_receipts": [*receipts, *own]},
                        "advice_kind": "public_web_search", "response_judge_router": understood}
            if answer and internal:
                # Validate the combined text against the same cards and scope the customer will see.
                for key in ("structured_summary", "retrieval_result", "documents", "response_judge_router"):
                    if internal.get(key):
                        prepared[key] = internal[key]
            report("checking", "Checking the public answer against its sources")
            payload = validation.evaluation_payload(question, validation.conversation_context(memory), prepared, text, language)
            review = await validation.review(payload, validation.judge_generator(client))
    except Exception:
        logging.getLogger("acot.validation").warning("Public search failed", exc_info=True)
        return None
    # Added to our answer, supported public facts may close some gaps and still leave an honest limitation (live
    # availability). They must close at least one.
    supplemented = answer and gaps and review and review["verdict"] == "VALID_LIMITATION" and (
        (review.get("checks") or {}).get("facts") == "pass") and len(validation.public_gaps(review)) < len(gaps)
    if not review or (review["verdict"] != "PASS" and not supplemented):
        logging.getLogger("acot.validation").info("public_search_rejected reason=%s", (review or {}).get("reason", "")[:300])
        return None
    logging.getLogger("acot.validation").info("public_search_answer was=%s now=%s", status.get("verdict"), review["verdict"])
    # The web answer's text carries no links (web_context._parse strips them), so a PDF it cited (a brochure) goes out
    # as a card.
    def pdf_title(url):
        name = re.sub(r"[-_]+", " ", url.split("?")[0].rsplit("/", 1)[-1][:-4]).strip()
        return name if re.search(r"[a-z]{3}", name, re.I) and not re.fullmatch(r"[0-9a-f ]{12,}", name, re.I) else "PDF document"
    turn = _fast_answer(question, text)
    prepared["documents"] = [*((internal or {}).get("documents") or [] if answer else []),
                             *({"document_title": pdf_title(url), "document_type": "public_document", "document_url": url}
                               for _, url in sources if url.split("?")[0].lower().endswith(".pdf"))]
    return {**turn, **prepared}, text, {**status, "verdict": review["verdict"], "resolution": "public_web_search"}


async def _metro_turn(question, memory, language):
    """Distance to the Dubai Metro from a named project or community (app/retrieval/metro.py), checked by the judge.
    None leaves the question to the normal path."""
    from app.answers import response_validation as validation
    from app.retrieval import metro
    from app.retrieval.evidence_capture import capture_evidence

    client = getattr(memory, "llm_client", None)
    if client is None or not metro.ASK.search(question) or parse_budget_aed(question):
        return None
    try:
        async with asyncio.timeout(45):
            with capture_evidence() as receipts:
                text = await asyncio.to_thread(metro.answer, question)
            if not text:
                return None
            prepared = {"response_judge_evidence": {"retrieval_receipts": list(reversed(receipts))},
                        "advice_kind": "metro_distance"}
            payload = validation.evaluation_payload(question, validation.conversation_context(memory), prepared, text, language)
            review = await validation.review(payload, validation.judge_generator(client))
    except Exception:
        logging.getLogger("acot.validation").warning("Metro distance failed", exc_info=True)
        return None
    if not review or review["verdict"] == "FAIL":
        logging.getLogger("acot.validation").info("metro_rejected reason=%s", (review or {}).get("reason", "")[:300])
        return None
    return {**_fast_answer(question, text), **prepared}, text, {"verdict": review["verdict"], "resolution": "metro_distance"}


async def _grade_and_correct(question, components, original_context, prepared, answer, working, language, *, streaming):
    """Grade, repair once, and when the judge still is not satisfied keep an evidence-backed answer with a caveat
    (validation.keep_with_caveat) instead of a dead-end "I couldn't verify" reply."""
    from app.answers import response_validation as validation

    trail = {}
    result = await _grade_and_correct_once(question, components, original_context, prepared, answer, working, language,
                                           streaming=streaming, trail=trail)
    status = result[3]
    if result[1] is not None or status.get("verdict") in validation.ACCEPTED:
        accepted = trail.get("second") if "repaired" in trail else trail.get("first")
        logging.getLogger("acot.validation").info("unanswered=%s", (accepted or {}).get("unanswered"))
        if gaps := validation.public_gaps(accepted):
            status["public_gaps"] = gaps
        elif (accepted or {}).get("unanswered"):
            status["internal_gaps_only"] = True
        return result
    candidates = []
    if "repaired" in trail:
        candidates.append((trail.get("second"), *trail["repaired"]))
        first = trail.get("first") or {}
        checks = first.get("checks") or {}
        if ((prepared.get("recommendation_evidence") or prepared.get("project_search_leases")
             or prepared.get("comparison_has_internal_evidence") or prepared.get("_ranked_areas")
             or (prepared.get("response_judge_evidence") or {}).get("retrieval_receipts"))
                and first.get("stage") == "response_generation"
                and first.get("verdict") == "PARTIAL" and all(checks.get(key) == "pass" for key in (
                    "relevance", "semantic_correctness", "logical_consistency", "facts", "faithfulness",
                    "context", "entities_and_constraints", "metric", "numbers", "hallucinations",
                ))):
            # All handlers use the same factual, numerical and evidence gates
            # below before a partial original can survive a failed rewrite.
            candidates.append((first, prepared, answer, working))
    else:  # a repair means the judge already discarded the first attempt
        candidates.append((trail.get("first"), prepared, answer, working))
    # A correct answer that only leaves public facts open (schools, commute, amenities) is completed from public
    # sources by the caller, outside this review budget. Without that, the result below stands.
    for review, kept_prepared, kept_answer, kept_working in (*candidates, (trail.get("first"), prepared, answer, working)):
        if kept_answer and (gaps := validation.public_gaps(review, partial=True)):
            logging.getLogger("acot.validation").info("partial_public_gaps=%s", gaps)
            status["partial_supplement"] = (kept_prepared, kept_answer, kept_working, gaps)
            break
    for review, kept_prepared, kept_answer, kept_working in candidates:
        if validation.keep_with_caveat(review, kept_prepared, kept_answer, question):
            logging.getLogger("acot.validation").info("answer_kept_with_caveat stage=%s", (review or {}).get("stage"))
            return kept_prepared, kept_answer + validation.KEEP_CAVEAT, kept_working, {**status, "verdict": "KEPT_WITH_CAVEAT"}
    return result


def _crm_companion_answer(prepared) -> bool:
    """A broker's CRM / claim answer (not a market one) from the companion."""
    companion = prepared.get("broker_companion")
    return isinstance(companion, dict) and str(companion.get("source") or "").lower() in {"crm", "claim"} \
        and not companion.get("market") and not companion.get("alsoMarket")


async def _grade_and_correct_once(question, components, original_context, prepared, answer, working, language, *,
                                  streaming, trail):
    from app.answers import response_validation as validation
    from app.answers.turn_resolve import resolve_contextual_turn

    if prepared.get("advice_kind") in {"shown_results", "agent"}:
        prepared.setdefault("timing_ms", {})["judge_review"] = 0
        return prepared, answer, working, {"verdict": "PASS", "resolution": "shown_results"}
    if validation.is_verified_area_browse(question, prepared, answer, language):
        prepared.setdefault("timing_ms", {})["judge_review"] = 0
        return prepared, answer, working, {"verdict": "PASS", "resolution": "verified_catalog_page"}

    memory = components.get("conversation_memory")
    initial_prepared = prepared
    generate = _llm_generate_from(memory, components)
    structured = validation.judge_generator(getattr(generate, "__self__", None))
    payload = validation.evaluation_payload(question, original_context, prepared, answer, language)
    review_started = time.perf_counter()
    first = await validation.review(payload, structured)
    review_ms = _elapsed_ms(review_started)
    trail["first"] = first
    if first and first["verdict"] not in validation.ACCEPTED:
        logging.getLogger("acot.validation").info("judge_first verdict=%s stage=%s kind=%s reason=%r", first["verdict"],
                                                  first.get("stage"), prepared.get("advice_kind"), str(first.get("reason"))[:300])
    if first and first["verdict"] in validation.ACCEPTED:
        return prepared, answer, working, {"verdict": first["verdict"], "initial": first["verdict"]}
    verified = validation.verified_template_verdict(prepared, answer, payload, first)
    if verified:
        return prepared, answer, working, {
            "verdict": verified, "initial": first["verdict"] if first else "UNAVAILABLE",
            "resolution": "verified_evidence",
        }
    if not first:
        return prepared, None, working, {"verdict": "UNAVAILABLE", "reason": "review_unavailable"}

    repair_started = time.perf_counter()
    stage = first["stage"]
    calculation = prepared["response_judge_evidence"].get("verified_calculation")
    plan = prepared.get("response_judge_router") or {}
    recommendation = _is_recommendation_plan(plan)
    recall_with_evidence = (stage == "conversation_context" and plan.get("information_source") == "conversation"
                            and plan.get("route") in {"conversation_recall", "brief_read", "brief_check"})
    evidence_matches_task = (
        stage == "data_retrieval" and any(
            row.get("source") == prepared.get("advice_kind") and row.get("data")
            for row in prepared["response_judge_evidence"].get("retrieval_receipts", [])
        )
        and first["checks"].get("entities_and_constraints") != "fail"
        and first["checks"].get("metric") != "fail"
        and not payload["evidence"]["lookup_error"]
    )
    needs_new_evidence = (stage in {"question_understanding", "intent_routing", "conversation_context"}
                          or (stage == "data_retrieval" and not evidence_matches_task))
    if (contract := prepared.get("_turn_contract")) and prepared.get("action_status") == "clarification":
        logging.getLogger("acot.validation").info(
            "Clarification review action=%s receipts=%d stage=%s",
            contract.action, len(prepared["response_judge_evidence"].get("retrieval_receipts") or ()), stage)
    input_only = _input_only_calculation(plan)
    if (input_only and stage == "data_retrieval" and calculation
            and prepared["response_judge_evidence"].get("financial_scenario")
            and not payload["evidence"]["lookup_error"]
            and all(first["checks"].get(key) == "pass" for key in (
                "context", "entities_and_constraints", "metric", "numbers", "facts", "faithfulness"))):
        # Correct the explanation against the original arithmetic, then review it again.
        needs_new_evidence = False
    reference = (validation.confirmed_sales_reference(question, memory, prepared)
                 if stage == "conversation_context" and not payload["evidence"]["lookup_error"] else None)
    if reference:
        # Correct the reference supplied to the second review, not the query.
        # A reviewer's guess about an older area is not a customer scope edit.
        original_context = {"resolved_area_reference": reference, **original_context}
    elif recommendation and prepared.get("recommendation_evidence") and not payload["evidence"]["lookup_error"]:
        answer = await validation.regenerate(payload, first, generate)
    elif (needs_new_evidence and not recall_with_evidence) or (stage == "calculation" and not calculation):
        working = _stage_judged_turn(components, memory)
        repair_plan = await resolve_contextual_turn(
            question, working.get("conversation_memory"), generate,
            review=f"{stage}: {first['reason']} Missing: {', '.join(first['missing'][:4])}",
        )
        if (not repair_plan or (recommendation and not _is_recommendation_plan(repair_plan))
                or (input_only and not _input_only_calculation(repair_plan))
                or (input_only and stage == "calculation" and plan.get("calculation")
                    and repair_plan.get("calculation") != plan["calculation"])
                or (plan.get("requested_action") == "search" and "catalog" in (plan.get("evidence_sources") or ())
                    and repair_plan.get("requested_action") in {"sales_list", "sales_count", "sales_stat"})):
            return prepared, None, working, {"verdict": "UNAVAILABLE", "initial": first["verdict"],
                                             "stage": stage, "repair_attempted": True}
        prepared, answer = await _judged_candidate(
            question, working, language, streaming=streaming, repair_plan=repair_plan,
        )
    elif stage == "translation" and prepared.get("response_judge_original_language_answer"):
        answer = await hindi_answer(prepared["response_judge_original_language_answer"], prepared, generate)
    elif stage == "calculation" and calculation:
        answer = await hindi_answer(calculation, prepared, generate) if language == "hi" else calculation
    else:
        answer = await validation.regenerate(payload, first, generate)
    answer = review_text(answer or "")
    if recommendation and language == "en":
        answer = validation.reconcile_recommendation_comparisons(prepared, answer)
    timing = prepared.setdefault("timing_ms", {})
    timing.update(judge_review=review_ms, judge_repair=_elapsed_ms(repair_started))
    can_review = bool(answer) and len(answer) <= validation.MAX_CANDIDATE
    second = (await validation.review(validation.evaluation_payload(question, original_context, prepared, answer, language), structured)
              if can_review else None)
    trail.update(second=second, repaired=(prepared, answer, working))
    status = {"verdict": second["verdict"] if second else "UNAVAILABLE", "initial": first["verdict"],
              "stage": stage, "repair_attempted": True}
    if can_review and not second:
        status["reason"] = "review_unavailable"
    if status["verdict"] not in validation.ACCEPTED and not prepared.get("search_edit_note"):
        if initial_prepared.get("search_edit_note"):
            prepared = initial_prepared
    return prepared, answer if status["verdict"] in validation.ACCEPTED else None, working, status


def _pending_purchase_filters(question, prepared):
    """Keep only independently grounded buyer inputs, never a rejected page."""
    from app.answers.intent_route import _property_type_from_text
    from app.answers.query_rewrite import has_exclusive_price_cap

    plan = prepared.get("response_judge_router") or {}
    if (plan.get("requested_action") != "search" or plan.get("actions") or plan.get("secondary_actions")
            or plan.get("task_relation") not in {"new", "switch"}
            or plan.get("buyer_context_hypothetical") or plan.get("developer") or plan.get("project")):
        return None
    receipts = (prepared.get("response_judge_evidence") or {}).get("retrieval_receipts") or ()
    scopes = [row["data"]["filters"] for row in receipts if row.get("source") == "project_search_scope"
              and (row.get("data") or {}).get("filters")]
    if len(scopes) != 1:
        return None
    filters = scopes[0]
    home, cap = _property_type_from_text(question), parse_budget_aed(question)
    if (not home or not cap or filters.get("property_types") != [home] or filters.get("max_price") != cap
            or filters.get("communities") or filters.get("developers") or filters.get("offplan_only")
            or filters.get("handover_year_min") or filters.get("handover_year_max")
            or parse_bedrooms(question) != ([] if filters.get("bedrooms") is None else [filters["bedrooms"]])):
        return None
    return {"home_type": home, "budget_aed": cap, "beds": filters.get("bedrooms"),
            "ready": bool(filters.get("ready_only")), "operator": "lt" if has_exclusive_price_cap(question) else "lte"}


def _resume_purchase_area_edit(plan, pending):
    """A location-only edit may refer to the immediately preceding search attempt."""
    edits = plan.get("constraints") or ()
    if (plan.get("requested_action") != "search" or plan.get("task_relation") != "continue"
            or plan.get("project") or plan.get("developer") or plan.get("result_positions")
            or not any(e.get("field") == "area" and e.get("operation") == "set" for e in edits)
            or any(e.get("field") != "area" and e.get("operation") != "keep" for e in edits)):
        return plan
    carried = [e for e in edits if e.get("field") == "area"]
    carried.append({"field": "budget_aed", "operation": pending["operator"], "value": str(pending["budget_aed"])})
    for field, slot in (("bedrooms", "beds"), ("property_type", "home_type"), ("ready", "ready")):
        value = pending[slot]
        carried.append({"field": field, "operation": "set" if value is not None else "clear",
                        "value": str(value).lower() if value is not None else None})
    return {**plan, "constraints": carried, "entities": [e for e in plan.get("entities") or ()
            if e.get("kind") not in {"property_type", "bedrooms", "budget_aed"}],
            **{k: pending[k] for k in ("beds", "home_type", "ready", "budget_aed")}}


async def _validated_chat_turn(question, components, language, *, streaming=False):
    from app.answers import response_validation as validation

    answer_started = time.perf_counter()
    lock = components.setdefault("_response_validation_lock", asyncio.Lock())
    async with lock:
        memory = components.get("conversation_memory")
        reported = None
        from app.agent import loop as agent

        # With the agent on, the chatbot never uses the old pipeline: metro and report questions go to the agent,
        # which has the same records and public search.
        old_shortcuts = not agent.enabled()  # old-pipeline shortcuts and recovery: only with the agent switched off
        if old_shortcuts and (reported := await _metro_turn(question, memory, language)):  # metro distance
            working = _stage_judged_turn(components, memory)
        elif (old_shortcuts and _REPORT_ASK.search(question) and not _pending_project_information(memory)
              and not await asyncio.to_thread(looks_like_comparison, question)):
            working = _stage_judged_turn(components, memory)
            reported = await _dld_query_rescue(question, memory, working, language, {"verdict": "UNAVAILABLE"}, None,
                                               direct=True)
        if reported:
            history = working.setdefault("agent_history", list(components.get("agent_history") or []))
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": reported[1]}]
            prepared, answer, status = reported
        if not reported:
            try:
                prepared, answer, working, status = await _review_and_repair(
                    question, components, memory, language, streaming=streaming,
                )
            except Exception as exc:
                logging.getLogger("acot.validation").warning("Validated chat stopped (%s)", type(exc).__name__,
                                                             exc_info=os.getenv("ACOT_DEBUG_TRACE") == "1")
                prepared, answer, working, status = {}, None, {}, {"verdict": "UNAVAILABLE"}
            recommendation = _is_recommendation_plan(prepared.get("response_judge_router") or {})
            if recommendation or _recommendation_rental_followup(
                    memory, prepared.get("response_judge_router") or {}, question):
                status["preserve_recommendation"] = True
            preserve_answer = answer and (
                prepared.get("advice_kind") in {"project_information_clarification", "buying_costs"}
                or status["verdict"] == "KEPT_WITH_CAVEAT"
                or status["verdict"] == "VALID_LIMITATION" and _has_reviewed_results(prepared)
                or prepared.get("comparison_has_internal_evidence") and status["verdict"] in {"PASS", "VALID_LIMITATION"}
            )
            # A broker's question about their own leads has no answer in DLD records or on the web.
            broker_part = prepared.get("broker_companion") or {}
            crm_turn = bool(broker_part) and not broker_part.get("alsoMarket")
            # An answer carrying our own brochure / floor-plan cards is never swapped for a web or DLD answer.
            ours = any(d.get("document_type") == "official_document" for d in (prepared or {}).get("documents") or [])
            # A mixed question's fallback can only answer the market half, so it is asked that half and says so.
            market_half = broker_part.get("alsoMarket") and broker_part.get("marketQuestion")
            deadline = status.pop("_review_deadline", None)
            partial = status.pop("partial_supplement", None)
            judge_unavailable = (status.get("reason") in {"review_timeout", "review_unavailable"}
                                 or status.get("initial") == "UNAVAILABLE")
            searched = None
            public_tried = False
            if partial and old_shortcuts and not judge_unavailable and not crm_turn:
                kept_prepared, kept_answer, kept_working, gaps = partial
                completed = await _public_search_turn(
                    question, memory, kept_working, language, {**status, "public_gaps": gaps}, kept_answer, kept_prepared)
                if completed:
                    searched, working, preserve_answer = completed, kept_working, True
            calculation_plan = prepared.get("response_judge_router") or {}
            input_only = _input_only_calculation(calculation_plan)
            contract = prepared.get("_turn_contract")
            if contract and contract.requires_displayed_projects and prepared.get("action_status") == "clarification":
                preserve_answer = True
            if (old_shortcuts and not input_only and not preserve_answer and not ours and not crm_turn
                    and not judge_unavailable and working):
                # Missing evidence can warrant another lookup. A missing verdict cannot.
                plan = prepared.get("response_judge_router") or getattr(
                    working.get("conversation_memory"), "last_understanding", None) or {}
                receipts = (prepared.get("response_judge_evidence") or {}).get("retrieval_receipts") or ()
                lookup_failed = (
                    (prepared.get("timing_ms") or {}).get("evidence_lookup_error")
                    or any(row.get("source") == "property_lookup_error" for row in receipts)
                    or any(item.get("kind") == "lookup_failed" for item in prepared.get("compound_execution_failures") or ())
                )
                loop = asyncio.get_running_loop()
                if deadline is None:  # No candidate was graded.
                    deadline = loop.time() + validation.timeout_seconds()
                try:
                    async with asyncio.timeout_at(deadline):
                        if loop.time() < deadline:
                            rescued = await _dld_query_rescue(market_half or question, memory, working, language,
                                                              status, answer)
                            if rescued:
                                prepared, answer, status = rescued
                                if market_half:
                                    answer += ("\n\nआपकी लीड्स वाला हिस्सा मैं जाँच नहीं सका। कृपया उसे अलग से पूछें।" if language == "hi" else
                                               "\n\nI couldn’t check the part about your leads. Please ask that on its own.")
                        if (loop.time() < deadline and not lookup_failed and not status.get("reason")
                                and status.get("resolution") != "dld_query" and not _requires_registered_records(plan)):
                            searched = await _public_search_turn(question, memory, working, language, status, answer,
                                                                 prepared)
                            public_tried = True
                except TimeoutError:
                    logging.getLogger("acot.validation").info("Recovery deadline reached, retaining last reviewed result")
            # An accepted answer can still leave parts open (amenities, schools, no matching project). The
            # reviewed gaps are typed, so registered market figures never reach the web whatever the plan.
            if (not searched and not public_tried and answer and status.get("public_gaps")
                    and status.get("verdict") in validation.ACCEPTED and not judge_unavailable and not crm_turn
                    and old_shortcuts):
                searched = await _public_search_turn(question, memory, working, language, status, answer, prepared)
            if searched:
                identity = ((prepared or {}).get("retrieval_result") or {}).get("_project_identity")
                prepared, answer, status = searched
                if identity and prepared.get("retrieval_result"):  # a web answer about a project we hold keeps it in context
                    prepared["retrieval_result"]["_project_identity"] = identity
                    for rows in (prepared["structured_summary"]["projects"], prepared["retrieval_result"]["structured_data"]["projects"]):
                        if not rows:
                            rows.append(dict(identity))
        logging.getLogger("acot.validation").info(
            "answer_review initial=%s stage=%s final=%s repair=%s elapsed_ms=%s",
            status.get("initial"), status.get("stage"), status["verdict"], bool(status.get("repair_attempted")),
            _elapsed_ms(answer_started),
        )
        before_hooks, shown_reply = answer, None
        meant = (prepared.get("standalone_question") or "").strip()
        asked = question if not meant or meant.casefold() == question.strip().casefold() else f"{question}\n(Meaning: {meant})"
        contract = prepared.get("_turn_contract")
        about_shown = contract is not None and (getattr(contract, "subject", None) in {"shown_projects", "shown_agents", "shown_listings"}
                                                or bool(getattr(contract, "positions", None)))
        if (about_shown and status.get("verdict") != "PASS" and memory is not None
                and getattr(memory, "turns", None)):
            # A follow-up about the list on screen that no handler could verify: answer it from the shown rows.
            from app.answers.shown_results import answer as answer_from_shown

            chain = prepared.get("rag_chain") or components.get("rag_chain")
            if (shown := await answer_from_shown(getattr(chain, "llm", None), asked, memory)):
                status = {**status, "resolution": "shown_results"}
                if answer:  # an accepted "can't verify" reply: the user sees the answer from the shown rows instead
                    answer = shown
                else:  # a rejected reply: recorded like any limitation, so the rejected turn's state is never kept
                    shown_reply = shown
        if answer:
            # The judge accepted these facts; the LLM only rewords them for this question (ACOT_LLM_WRITER).
            from app.answers.answer_writer import finish as write_answer

            # The agent already wrote its answer from checked facts; a CRM answer's facts are invisible here.
            if prepared.get("advice_kind") != "agent" and not _crm_companion_answer(prepared):
                answer = await write_answer(components, prepared, status, asked, answer, language)
        if answer and answer != before_hooks:
            # Memory keeps what the user actually saw, so the next turn's conversation is the real one.
            for turn in reversed((getattr(working.get("conversation_memory"), "turns", None) or [])[-1:]):
                if turn.get("answer") == before_hooks or not turn.get("answer"):
                    turn["answer"] = answer
        if answer:
            if memory is not None:
                vars(memory).update(vars(working["conversation_memory"]))
            history = working.get("agent_history")
            if history and history != components.get("agent_history") and history[-1].get("role") == "assistant":
                _, separator, note = history[-1]["content"].partition("\n[internal note, not part of the reply.")
                history[-1] = {"role": "assistant", "content": answer + separator + note}
                session_id = working.get("session_id")
                if session_id and not session_id.startswith("guest:") and session_store.enabled():
                    await asyncio.to_thread(session_store.save, session_id, list(history), dict(working.get("profile") or {}))
            for key in ("agent_history", "profile", "memory_loaded", "_resolved_action"):
                if key in working:
                    components[key] = working[key]
        else:
            from app.answers.response_validation import limitation

            answer = shown_reply or limitation(prepared, status.get("stage"), language)
            timings = prepared.get("timing_ms") or {}
            # A rejected edit must neither overwrite nor erase the last accepted scenario.
            plan = prepared.get("response_judge_router") or {}
            prior = getattr(memory, "finance_scenario", None) or {}
            pending_purchase = _pending_purchase_filters(question, prepared)
            identity = (prepared.get("retrieval_result") or {}).get("_project_identity") or {}
            broker_part = prepared.get("broker_companion") or {}
            prepared = _fast_answer(question, answer)
            # A rejected overview must not commit unverified prose or project
            # facts. Keep only the exact database identity the user named.
            name = identity.get("name")
            if (plan.get("requested_action") == "project_detail" and name and identity.get("verified_sale_key")
                    and name.casefold() == str(plan.get("project") or "").casefold()
                    and name.casefold() in question.casefold() and not plan.get("actions")
                    and not plan.get("secondary_actions")):
                prepared["retrieval_result"]["_project_identity"] = {
                    "name": name, "verified_sale_key": identity["verified_sale_key"]}
            if pending_purchase:
                prepared["intent_attempt"] = {"action": "search", "status": "validation_limitation",
                                              "pending_purchase": pending_purchase}
            portfolio_edit = (plan.get("requested_action") == "calculate"
                              and plan.get("calculation") == "portfolio_split"
                              and not any(plan.get(k) for k in ("actions", "secondary_actions", "project", "developer"))
                              and str(plan.get("place") or "").casefold() in ("", "dubai"))
            if ((_input_only_calculation(plan) or portfolio_edit) and plan.get("task_relation") == "continue"
                    and prior.get("strategy_inputs") and plan.get("calculation") == prior.get("kind")):
                prepared["_keep_strategy"] = True
            prepared["timing_ms"] = timings
            if broker_part and not broker_part.get("alsoMarket"):
                prepared["broker_companion"] = {"source": broker_part.get("source")}  # not a market answer
            prepared["advice_kind"] = "shown_results" if shown_reply else "validation_limitation"
        prepared.update(question=question, conversation_memory=memory, fast_answer=answer, use_fast=True)
        prepared["response_judge_status"] = status
        return prepared, _finalize_acot_turn(prepared, answer, answer_started, defer_freshness=streaming)


def _iter_typewriter_pieces(text):
    """Split a finished database answer into small typewriter pieces."""

    tokens = re.findall(r"\S+\s*|\n+", text or "")
    if not tokens:
        if text:
            yield text
        return

    # Larger chunks cut artificial stream delay on SQL/fast answers.
    if len(tokens) <= 40:
        group_size = 5
    elif len(tokens) <= 120:
        group_size = 10
    else:
        group_size = max(12, len(tokens) // 18)
    buffer = []
    for token in tokens:
        buffer.append(token)
        if len(buffer) >= group_size:
            yield "".join(buffer)
            buffer = []
    if buffer:
        yield "".join(buffer)


def _stream_sources(prepared):
    sources = []
    projects = prepared["structured_summary"].get("projects") or []
    for project in projects[:6]:
        if not isinstance(project, dict):
            continue
        title = project.get("name") or "Project"
        bits = [
            project.get("community"),
            project.get("developer_name") or project.get("developer"),
        ]
        excerpt = " · ".join(
            str(bit).strip()
            for bit in bits
            if bit is not None and str(bit).strip()
        )
        sources.append({
            "title": title,
            "excerpt": excerpt[:240],
        })
    return sources


_TRANSACTION_FOLLOWUP = "Show me the recent transaction details"

_BROKER_FOLLOWUP = "Tell me the top agents for these projects"

_PROJECT_FOLLOWUPS = (
    ("brokers", _BROKER_FOLLOWUP),
    ("transactions", _TRANSACTION_FOLLOWUP),
    ("price", "What are their starting prices?"),
    ("bedroom", "Which of these have 2-bedroom options?"),
    ("handover", "What are their handover dates?"),
    ("developer", "Who is the developer of each of these projects?"),
    (
        "compare",
        "Compare the first and second ones based on price, bedroom range, and handover date.",
    ),
    (
        "amenities",
        "What amenities do those projects offer according to their documents?",
    ),
    ("size", "What is the size range of each project?"),
)


def _question_topics(text):
    question = (text or "").lower()
    topics = set()
    if any(term in question for term in ("price", "prices", "cost")):
        topics.add("price")
    if "bedroom" in question:
        topics.add("bedroom")
    if "handover" in question:
        topics.add("handover")
    if "developer" in question:
        topics.add("developer")
    if any(term in question for term in ("compare", "comparison", "versus", " vs ")):
        topics.add("compare")
    if "amenit" in question or "facilities" in question:
        topics.add("amenities")
    if any(term in question for term in ("size", "sqft", "square foot")):
        topics.add("size")
    if any(term in question for term in ("transaction", "transactions", "transcation", "sale history")):
        topics.add("transactions")
    if _BROKER.search(question):
        topics.add("brokers")
    return topics


def _questions_already_asked(prepared):
    asked = [prepared.get("question") or ""]
    memory = prepared.get("conversation_memory")
    turns = getattr(memory, "turns", None) or []
    for turn in turns:
        if isinstance(turn, dict):
            asked.append(turn.get("user_question") or "")
            asked.append(turn.get("standalone_question") or "")
    return asked


def _unused_followups(prepared, chips, pinned=None):
    asked = _questions_already_asked(prepared)
    asked_text = {_normalize_chat_text(item) for item in asked if item}
    covered = set()
    for item in asked:
        covered.update(_question_topics(item))

    unused = []
    for chip in chips:
        if _normalize_chat_text(chip) in asked_text:
            continue
        if _question_topics(chip) & covered:
            continue
        unused.append(chip)

    pinned_chip = pinned or None
    if pinned_chip and _normalize_chat_text(pinned_chip) not in asked_text:
        unused = [chip for chip in unused if _normalize_chat_text(chip) != _normalize_chat_text(pinned_chip)]
        unused = [pinned_chip, *unused]
    return unused[:3]


def _followup_place(prepared):
    summary = prepared.get("structured_summary") or {}
    for key in ("listings", "projects"):
        places = []
        for row in summary.get(key) or []:
            if not isinstance(row, dict):
                continue
            place = str(row.get("community") or "").strip()
            if place and place not in places:
                places.append(place)
        if len(places) == 1:
            return places[0]

    subject = str(summary.get("understood_subject") or "").strip()
    if subject and subject.lower() not in {"that request", "your request"}:
        return subject

    match = re.search(r"\bin\s+(.+)$", prepared.get("question") or "", flags=re.I)
    if not match:
        return None
    place = re.split(
        r"\b(?:and tell|tell me|which is|for rent|to rent)\b",
        match.group(1),
        maxsplit=1,
        flags=re.I,
    )[0]
    place = place.strip(" .?")
    return place or None


def _broker_followup_chip(place=None, project_name=None):
    if project_name:
        return f"Tell me the top agents for {project_name}"
    if place:
        return f"Tell me the top agents for {place}"
    return _BROKER_FOLLOWUP


def _listing_followup_chips(place, listings):
    broker_chip = _broker_followup_chip(place=place)
    if len(listings) == 1:
        title = listings[0].get("title") or listings[0].get("name") or "this rental"
        return [
            broker_chip,
            f"What is the yearly rent of {title}?",
            f"How many bedrooms does {title} have?",
            f"What is the size of {title}?",
        ]

    where = f" in {place}" if place else ""
    return [
        broker_chip,
        f"Compare the first two rentals{where} and tell me which is best.",
        "Which of these has the lowest yearly rent?",
        "Which of these are 1-bedroom apartments?",
    ]


def _followup_questions(prepared):
    if prepared.get("reply_language") == "hi":
        summary = prepared.get("structured_summary") or {}
        if summary.get("projects"):
            return ["हाल की बिक्री दिखाओ"]
        if summary.get("transactions"):
            return ["और बिक्री दिखाओ"]
        return []
    question = prepared.get("question") or ""

    companion = prepared.get("broker_companion") or {}
    if isinstance(companion, dict) and companion.get("suggestions"):
        return list(companion.get("suggestions") or [])[:3]

    if prepared.get("small_talk"):
        if (prepared.get("audience") or "buyer") == "broker":
            from app.answers.broker_companion import BROKER_STARTER_CHIPS

            return _unused_followups(prepared, BROKER_STARTER_CHIPS)
        return _unused_followups(prepared, _STARTER_CHIPS)

    # An answered calculation, law or privacy question: no agent or listing chips the buyer did not ask for.
    if prepared.get("advice_kind"):
        return []

    summary = prepared.get("structured_summary") or {}
    if summary.get("place_choice"):
        place = str(summary.get("understood_subject") or "").strip() or "Dubai"
        return [
            f"Show me properties in {place}",
            f"Show me agents in {place}",
        ]
    if summary.get("transaction_followup") or "transactions" in _question_topics(question):
        answer = prepared.get("fast_answer") or ""
        if "Recent Transactions" in answer or summary.get("transaction_followup"):
            return _unused_followups(
                prepared,
                [
                    _MORE_TRANSACTION_FOLLOWUP,
                    "What are their starting prices?",
                    "What are their handover dates?",
                    "Who is the developer of each of these projects?",
                ],
                pinned=_MORE_TRANSACTION_FOLLOWUP,
            )

    projects = [
        project
        for project in (summary.get("projects") or [])
        if isinstance(project, dict)
    ]
    listings = [
        listing
        for listing in (summary.get("listings") or [])
        if isinstance(listing, dict)
    ]
    broker_done = summary.get("broker_followup") or "brokers" in _question_topics(question)
    if not projects and (summary.get("broker_followup") or summary.get("transaction_followup")):
        items = getattr(prepared.get("conversation_memory"), "active_candidates", None) or []
        projects = [
            item
            for item in items
            if isinstance(item, dict)
            and str(item.get("entity_type") or "project").lower() == "project"
            and item.get("name")
        ]
    place = _followup_place(prepared)
    ranked_areas = [
        row
        for row in (summary.get("community") or [])
        if isinstance(row, dict)
        and str(row.get("name") or "").strip()
        and (row.get("signals") or row.get("ranking") or row.get("focus") in {"ranking", "investment"})
    ]

    if listings or asks_for_listings(question):
        chips = _listing_followup_chips(place, listings)
        if broker_done:
            chips = [chip for chip in chips if not _BROKER.search(chip)]
            return _unused_followups(prepared, chips)
        return _unused_followups(prepared, chips, pinned=chips[0] if chips else None)

    if ranked_areas:
        first = str(ranked_areas[0].get("name") or "").strip()
        broker_chip = _broker_followup_chip(place=first)
        chips = [broker_chip]
        if len(projects) >= 2:
            chips.extend(chip for topic, chip in _PROJECT_FOLLOWUPS if topic != "brokers")
        elif len(projects) == 1:
            name = projects[0].get("name") or "this project"
            chips.extend([
                _TRANSACTION_FOLLOWUP,
                f"What is the starting price of {name}?",
                f"What is the handover date of {name}?",
            ])
        else:
            chips.extend([
                f"Show me properties in {first}",
                f"What are typical rents in {first}?",
            ])
        if broker_done:
            chips = [chip for chip in chips if chip != broker_chip]
            return _unused_followups(prepared, chips)
        return _unused_followups(prepared, chips, pinned=broker_chip)

    if len(projects) == 1:
        name = projects[0].get("name") or "this project"
        broker_chip = _broker_followup_chip(project_name=name)
        chips = [
            broker_chip,
            _TRANSACTION_FOLLOWUP,
            f"What is the starting price of {name}?",
            f"What is the handover date of {name}?",
            f"Who is the developer of {name}?",
            f"What amenities does {name} offer?",
            f"What is the bedroom range of {name}?",
        ]
        if broker_done:
            chips = [chip for chip in chips if chip != broker_chip]
            return _unused_followups(prepared, chips, pinned=_TRANSACTION_FOLLOWUP)
        return _unused_followups(prepared, chips, pinned=broker_chip)

    if len(projects) >= 2:
        communities = []
        for project in projects:
            community = str(project.get("community") or "").strip()
            if community and community not in communities:
                communities.append(community)
        broker_chip = _broker_followup_chip(
            place=communities[0] if len(communities) == 1 else place
        )
        chips = [broker_chip, *[chip for topic, chip in _PROJECT_FOLLOWUPS if topic != "brokers"]]
        if broker_done:
            chips = [chip for chip in chips if chip != broker_chip]
            return _unused_followups(prepared, chips, pinned=_TRANSACTION_FOLLOWUP)
        return _unused_followups(prepared, chips, pinned=broker_chip)

    if place and re.search(r"\bprojects?\b", question, flags=re.I):
        broker_chip = _broker_followup_chip(place=place)
        chips = [
            broker_chip,
            _TRANSACTION_FOLLOWUP,
            f"What are the starting prices of projects in {place}?",
            f"What are the handover dates of projects in {place}?",
            f"Compare the first and second projects in {place}.",
        ]
        if broker_done:
            chips = [chip for chip in chips if chip != broker_chip]
            return _unused_followups(prepared, chips, pinned=_TRANSACTION_FOLLOWUP)
        return _unused_followups(prepared, chips, pinned=broker_chip)

    return []


def _slim_stream_response(response):
    """Drop brochure essays from the stream so the last event stays small."""

    if not isinstance(response, dict):
        return response

    slim = dict(response)
    data = dict(slim.get("data") or {})
    projects = []
    for project in data.get("projects") or []:
        if not isinstance(project, dict):
            continue
        item = dict(project)
        item.pop("description", None)
        photos = item.get("photos")
        if isinstance(photos, list):
            item["photos"] = photos[:4]
        projects.append(item)
    data["projects"] = projects
    listings = []
    for listing in data.get("listings") or []:
        if not isinstance(listing, dict):
            continue
        item = dict(listing)
        photos = item.get("photos")
        if isinstance(photos, list):
            item["photos"] = photos[:1]
        listings.append(item)
    data["listings"] = listings
    comparison = []
    for side in data.get("comparison") or []:
        if not isinstance(side, dict):
            continue
        item = dict(side)
        photos = item.get("photos")
        if isinstance(photos, list):
            item["photos"] = photos[:1]
        comparison.append(item)
    data["comparison"] = comparison
    slim["data"] = data

    summary = slim.get("ai_summary")
    if isinstance(summary, dict) and isinstance(summary.get("data"), dict):
        summary = dict(summary)
        summary_data = dict(summary["data"])
        summary_data["projects"] = projects
        summary["data"] = summary_data
        slim["ai_summary"] = summary
    return slim


async def stream_acot(
    question,
    components,
    mode="text",
    language=None,
):
    """Yield typed stream events: meta, delta, followups, then done.

    mode="voice" also yields `speech` events (a short spoken summary of the
    final chat answer) and one `speech_done` before `done`.

    Database answers are split into small pieces so the client can show
    them like a typewriter. Model answers keep the provider's own tokens.
    Memory is updated only after the full answer is assembled.
    """
    from app.answers.response_validation import enabled

    language = reply_language(question, language)
    if enabled():
        from app.core.progress import drain, progress_channel, report

        turn_started = time.perf_counter()
        with progress_channel() as progress:
            report("understanding", "Reading your question")
            turn = asyncio.create_task(_validated_chat_turn(question, components, language, streaming=True))
            try:
                async for event in drain(turn, progress):
                    yield "progress", event
            finally:
                if not turn.done():
                    turn.cancel()
            prepared, response = turn.result()
        answer = response["answer"]
        response.setdefault("meta", {})["answer_ms"] = round((time.perf_counter() - turn_started) * 1000)
        yield "meta", {"type": "meta", "sources": _stream_sources(prepared)}
        for piece in _iter_typewriter_pieces(answer):
            yield "delta", {"type": "delta", "text": piece}
        if response.get("followups"):
            yield "followups", {"type": "followups", "questions": response["followups"]}
        if mode == "voice":
            rag_chain = prepared.get("rag_chain") or components.get("rag_chain")
            llm = getattr(rag_chain, "llm", None)
            speech = start_spoken_reply(
                llm,
                question,
                prepared,
                components.get("user_name"),
                language,
                answer=answer,
            )
            try:
                async for text in speech.rest():
                    yield "speech", {"type": "speech", "text": text}
                yield "speech_done", {"type": "speech_done", "ok": speech.ok}
            finally:
                speech.cancel()
        if prepared.get("advice_kind") not in {"recall", "validation_limitation", "calc"}:
            from app.listings.tools import latest_sale_date

            response["meta"]["data_through"] = await asyncio.to_thread(latest_sale_date)
        yield "done", response
        return

    # No stdout redirect: the API installs a logging-backed sys.stdout at
    # startup, so pipeline output is captured without mutating global state
    # per request (which interleaved output across concurrent requests).
    preparing = asyncio.create_task(_prepare_chat_turn(question, components, language))
    try:
        prepared = await preparing
    finally:
        if not preparing.done():
            preparing.cancel()

    yield (
        "meta",
        {
            "type": "meta",
            "sources": _stream_sources(prepared),
        }
    )

    speech = None
    try:
        answer_started = time.perf_counter()
        if prepared["use_fast"]:
            answer = public_answer_text(prepared["fast_answer"] or _NO_ANSWER)
            for piece in _iter_typewriter_pieces(answer):
                yield (
                    "delta",
                    {"type": "delta", "text": piece}
                )
                await asyncio.sleep(0.001)
        else:
            parts = []
            reply_stream = PublicAnswerStream()

            async for delta in prepared["rag_chain"].stream_answer(**_answer_writer_inputs(prepared)):
                if not delta:
                    continue

                text = reply_stream.push(delta)
                if text:
                    parts.append(text)
                    yield ("delta", {"type": "delta", "text": text})

            text = reply_stream.finish()
            if text:
                parts.append(text)
                yield ("delta", {"type": "delta", "text": text})
            answer = "".join(parts).strip()

            if not answer:
                # The model failed (rate limit, outage): say so instead of an empty bubble.
                answer = _NO_ANSWER
                yield ("delta", {"type": "delta", "text": answer})

        if prepared.get("companion_suffix"):
            tail = public_answer_text(f"\n\n{prepared['companion_suffix']}")
            for piece in _iter_typewriter_pieces(tail):
                yield ("delta", {"type": "delta", "text": piece})
                await asyncio.sleep(0.001)
            answer = f"{answer}{tail}"

        verified_answer = _with_requirement_coverage(prepared, answer)
        if verified_answer != answer:
            yield ("delta", {"type": "delta", "text": verified_answer[len(answer):]})
            answer = verified_answer

        if mode == "voice":
            rag_chain = prepared.get("rag_chain") or components.get("rag_chain")
            llm = getattr(rag_chain, "llm", None)
            speech = start_spoken_reply(
                llm,
                question,
                prepared,
                components.get("user_name"),
                language,
                answer=answer,
            )

        followups = _followup_questions(prepared)
        if followups:
            yield (
                "followups",
                {"type": "followups", "questions": [public_answer_text(text) for text in followups]}
            )

        if speech:
            # Finish the spoken reply before `done`, so its tokens are billed with this turn.
            async for text in speech.rest():
                yield ("speech", {"type": "speech", "text": text})
            yield ("speech_done", {"type": "speech_done", "ok": speech.ok})

        yield (
            "done",
            _finalize_acot_turn(
                prepared,
                answer,
                answer_started,
            )
        )
    finally:
        if speech:
            speech.cancel()


def _elapsed_ms(started):
    return int(round((time.perf_counter() - started) * 1000))


# =========================================================
# SEQUENTIAL ANSWER OUTPUT
# =========================================================

def print_answer_sequentially(answer, delay=0.004):
    """
    Display the final ACOT answer progressively instead of printing
    the entire response at once.

    The answer itself is still generated by the same RAG pipeline.
    Only the terminal presentation is changed.
    """

    for char in str(answer):
        print(
            char,
            end="",
            flush=True
        )

        if char == "\n":
            continue

        time.sleep(delay)


# =========================================================
# MAIN CHAT LOOP
# =========================================================

def main():

    # Hide initialization logs/warnings from the terminal.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        components = initialize_acot()

    while True:

        try:
            question = input("\nQuestion: ").strip()

        except KeyboardInterrupt:
            print()
            break

        except EOFError:
            print()
            break

        if not question:
            continue

        if question.lower() in {
            "exit",
            "quit"
        }:
            print()
            break

        try:
            # Hide all internal ACOT/RAG/retriever/library output.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                response = asyncio.run(ask_acot(
                    question,
                    components
                ))

            print("\nACOT:")
            print_answer_sequentially(
                response.get("answer", "")
            )
            print(
                "\nACOT timing_ms:",
                response.get("meta", {}).get("timing_ms", {}),
            )

            #print("\n\nFRONTEND RESPONSE:")
            #print(
                #json.dumps(
                    #response,
                    #indent=2,
                    #ensure_ascii=False
                #)
            #)
            print()

        except Exception as e:
            print(f"\nACOT ERROR: {e}")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()
