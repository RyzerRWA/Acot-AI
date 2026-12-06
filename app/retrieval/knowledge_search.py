"""Hybrid search over rag.chunks: vector (text-embedding-3-small) + keyword (Postgres full text),
merged with reciprocal-rank fusion. Built by scripts/build_rag_chunks.py.

Keyword search keeps exact names and terms ("padel", "80/20", "Sobha") that vectors blur;
vectors catch paraphrases ("good for kids" -> "Kids' Play Area"). BEIR (Thakur et al., 2021)
and Anthropic's Contextual Retrieval (2024) both show the pair beats either alone.
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

from app.core.config import OPENAI_API_KEY, OPENAI_BASE_URL
from app.database.postgres import fetch

_LOG = logging.getLogger(__name__)
MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
_CANDIDATES = 30   # per retriever, before fusion
_RRF_K = 60        # standard reciprocal-rank-fusion constant

_SQL = """
with q as (select %(vec)s::vector as v, to_tsquery('english', %(terms)s) as t),
vec as (
  select id, row_number() over (order by embedding <=> (select v from q)) as r
  from rag.chunks where embedding is not null {where}
  order by embedding <=> (select v from q) limit %(n)s),
kw as (
  select id, row_number() over (order by ts_rank_cd(tsv, (select t from q)) desc) as r
  from rag.chunks where tsv @@ (select t from q) {where}
  order by ts_rank_cd(tsv, (select t from q)) desc limit %(n)s),
fused as (
  select id, sum(1.0 / (%(k)s + r)) as score from (select * from vec union all select * from kw) u group by id)
select c.id, c.location_key, c.project_name, c.master, c.area, c.developer, c.chunk_type, c.text, c.source,
       round((1 - (c.embedding <=> (select v from q)))::numeric, 3) as similarity, f.score
from fused f join rag.chunks c using (id)
order by f.score desc limit %(limit)s
"""


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)


@lru_cache(maxsize=512)
def _embed(text: str) -> tuple:
    return tuple(_client().embeddings.create(model=MODEL, input=[text[:2000]]).data[0].embedding)


# Words in nearly every passage: as keywords they rank noise above the feature asked for.
_GENERIC = {"project", "projects", "dubai", "uae", "property", "properties", "development", "developments", "community", "which", "show", "have", "has", "any"}


def _or_terms(question: str) -> str:
    """Any-word tsquery ('a | b | c'): AND-matching a whole question finds nothing."""
    words = [w for w in re.findall(r"[a-z0-9]+", (question or "").lower()) if len(w) > 1 and w not in _GENERIC]
    return " | ".join(dict.fromkeys(words)) or "none"


def search(question: str, *, location_keys=None, place: str | None = None, limit: int = 6) -> list[dict]:
    """Best passages for the question, optionally limited to projects or to an area / master community.
    Returns [] when the store is unavailable, so callers fall back to their old path."""
    where, params = "", {}
    if location_keys:
        where += " and location_key = any(%(keys)s)"
        params["keys"] = list(location_keys)
    if place and place.strip().lower() not in {"dubai", "uae"}:
        where += " and (lower(area) = lower(%(place)s) or lower(master) like lower(%(place_like)s))"
        params.update(place=place, place_like=f"%{place}%")
    try:
        vector = "[" + ",".join(map(str, _embed(question.strip()))) + "]"
        # ponytail: fusion only, no cross-encoder reranker yet; add one if top-6 precision falls short.
        return fetch(_SQL.format(where=where), {**params, "vec": vector, "terms": _or_terms(question),
                                                "n": _CANDIDATES, "k": _RRF_K, "limit": limit})
    except Exception:
        _LOG.warning("Knowledge search unavailable", exc_info=True)
        return []


def enabled() -> bool:
    return os.getenv("ACOT_KNOWLEDGE_RAG", "0").lower() in {"1", "true", "yes"}


# ponytail: a regex gate until the Stage 1 understanding call classifies intent; widen it from eval misses.
_KNOWLEDGE_ASK = re.compile(
    r"\b(?:amenit(?:y|ies)|features?|facilit(?:y|ies)|pools?|gyms?|fitness|padel|tennis|courts?|parks?|gardens?|"
    r"playground|play\s*area|kids?|children|famil(?:y|ies)|pets?|dogs?|suitable|good\s+for|lifestyle|green(?:ery)?|nature|"
    r"luxury|branded|beach|waterfront|sea\s+view|views?|smart\s+home|co-?working|clubhouse|spa|sauna|jogging|cycling|"
    r"payment\s+plans?|post[-\s]?handover|installments?|describe|about|highlights?|concept|design)\b", re.I)
_NUMERIC_ASK = re.compile(
    r"\b(?:sales?|sold|transactions?|rents?|rental|leases?|yield|roi|how\s+many|count|average|median|price\s+per|"
    r"per\s+sq|psf|trend|growth|cagr|mortgage|brokers?|agents?)\b", re.I)


def is_knowledge_question(question: str) -> bool:
    return bool(_KNOWLEDGE_ASK.search(question or "")) and not _NUMERIC_ASK.search(question or "")


KNOWLEDGE_PROMPT = """You are ACOT, a Dubai property assistant. Answer the buyer's question using ONLY the numbered \
passages below (developer project data from Prop-AI and developers' websites).
- Answer the question directly in the first sentence, then a short bulleted list. Name each project you mention in **bold**.
- Put the passage number after each fact, like [2]. Use only facts stated in the passages; never add amenities, prices, dates or \
claims that are not there. Developer marketing words ("luxury", "family-friendly") are the developer's claims: say so.
- The passages are the best matches from a search, not every project: never say "only", "all" or "the projects with X are"; say "projects on record with X include" and present them as matches found.
- If the passages do not answer the question, say plainly that it is not on record, and say what is on record instead.
- Under 200 words. AED with thousands separators.

Passages:
{passages}

Question: {question}"""


def format_passages(rows: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {r['text']}" for i, r in enumerate(rows, 1))


def as_documents(rows: list[dict]) -> list[dict]:
    """Shape passages for ContextBuilder's document section."""
    return [{"document_id": r["location_key"], "chunk_id": r["id"], "document_title": r["project_name"],
             "document_type": r["chunk_type"], "publisher": "Prop-AI project data" if r["source"] == "prop-ai" else "developer website",
             "content": r["text"], "similarity": r["similarity"]} for r in rows]
