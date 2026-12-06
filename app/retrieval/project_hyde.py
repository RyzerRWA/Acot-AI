"""Rank verified project passages, with one optional hypothetical-document query."""

from __future__ import annotations

import asyncio
import logging
import re

import numpy as np


_LOG = logging.getLogger(__name__)
_DOC = re.compile(r"\b(?:brochures?|catalog(?:ue)?s?|pdfs?)\b", re.I)
_DOC_REQUEST = re.compile(
    r"\b(?:send|share|download|open|link(?:\s+to)?)\b.{0,50}\b(?:brochures?|catalog(?:ue)?s?|pdfs?)\b"
    r"|^(?:please\s+)?(?:show|find|get|give)(?: me)? (?:the |a )?(?:brochure|catalog(?:ue)?|pdf)\b",
    re.I,
)
_DOC_CONTENT = re.compile(r"\b(?:says?|mention\w*|describ\w*|list\w*|discuss\w*|according to|information)\b", re.I)
_FEATURE = re.compile(
    r"\b(?:amenit(?:y|ies)|features?|facilit(?:y|ies)|pools?|fitness|gyms?|work\s*out|workouts?|exercise|parking|"
    r"(?:play|kids?|children(?:['’]s)?)\s+(?:to\s+)?(?:area|zone|space|play\w*)|playgrounds?|"
    r"(?:covered|shaded)\s+(?:place|space|area)|gardens?|saunas?|spas?|courts?|rinks?|security|interiors?|balcon(?:y|ies))\b",
    re.I,
)
_STRUCTURED = re.compile(
    r"\b(?:aed|budget|prices?|costs?|how much|how many|rent(?:s|al)?|sales?|sold|transactions?|yield|roi|forecast|prediction|"
    r"handover|availability|vacant|service charges?|compare|versus|vs|recommend|investment|payment\s+plans?)\b", re.I,
)
_MAX_PASSAGES = 48
_DIRECT_MATCH = 0.58
_QUERY_FLOOR = 0.25
_DRAFT_MATCH = 0.50


def is_project_content_question(question: str) -> bool:
    """Limit expansion to feature text and questions about document contents."""
    if _STRUCTURED.search(question) or _DOC_REQUEST.search(question):
        return False
    return bool(_FEATURE.search(question) or (_DOC.search(question) and _DOC_CONTENT.search(question)))


def _passages(sheet: dict, description: str | None) -> list[tuple[str, str]]:
    fields = (
        ("Listed amenity", sheet.get("amenities")),
        ("Project highlight", sheet.get("highlights")),
        ("Project details", sheet.get("project_details")),
        ("Project overview", sheet.get("executive_summary")),
        ("Project description", description),
    )
    passages = []
    seen = set()
    for label, values in fields:
        values = values if isinstance(values, (list, tuple)) else [values]
        for value in values:
            if not isinstance(value, str):
                continue
            for part in re.split(r"\n+|(?<=[.!?])\s+", value):
                text = " ".join(part.strip(" -•").split())[:650]
                normalized = text.casefold()
                if not text or normalized in seen or normalized in {"n/a", "none", "not found", "null"}:
                    continue
                seen.add(normalized)
                passages.append((label, text))
    return passages[:_MAX_PASSAGES]


def _similarity(matrix: np.ndarray, query) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return (matrix @ query) / np.maximum(norms, 1e-12)


async def project_text_evidence(question: str, project: dict, sheet: dict, embedder, generate) -> list[tuple[str, str]]:
    """Return original catalog passages only. The draft is used as a vector query."""
    from app.retrieval import knowledge_search as ks

    if ks.enabled() and project.get("key"):
        query = re.sub(re.escape(project["name"]), "", question, flags=re.I).strip() or question
        rows = await asyncio.to_thread(ks.search, query, location_keys=[project["key"]], limit=3)
        labels = {"amenities": "Listed amenity", "amenities_web": "Amenity on the developer's website",
                  "highlights": "Project highlight", "description": "Project description", "overview": "Project status",
                  "layouts": "Unit layouts", "payment_plan": "Payment plan", "service_charges": "Service charges",
                  "developer": "About the developer"}
        # The passage text opens with "Name (Area) by Developer. "; quote the fact after it.
        found = [(labels.get(r["chunk_type"], "Project data"), r["text"].split(". ", 1)[-1])
                 for r in rows if (r.get("similarity") or 0) >= _QUERY_FLOOR]
        if found:
            return found[:2]
    if embedder is None or not (passages := _passages(sheet, project.get("description"))):
        return []
    query = re.sub(re.escape(project["name"]), "", question, flags=re.I).strip() or question
    query = query[:400]
    try:
        batch = await asyncio.to_thread(embedder.embed_documents, [query, *(text for _, text in passages)])
        vectors = np.asarray(batch, dtype=float)
        real = vectors[1:]
        original = _similarity(real, vectors[0])
        strong = [i for i in np.argsort(-original, kind="stable") if original[i] >= _DIRECT_MATCH]
        if strong:
            return [passages[i] for i in strong[:2]]
        if generate is None or not np.any(original >= _QUERY_FLOOR):
            return []
        prompt = (
            "Write a short hypothetical Dubai property brochure passage that would help retrieve text relevant "
            "to this feature question. Use likely amenity terms and synonyms. Do not include a project name, "
            "numbers, a sales pitch, or claims about a real property. Return only the hypothetical passage.\n\n"
            f"Feature question: {query}"
        )
        draft = (await generate(prompt, max_output_tokens=160) or "").strip()
        if not draft:
            return []
        vector = np.asarray(await asyncio.to_thread(embedder.embed_query, draft[:500]), dtype=float)
        hypothetical = _similarity(real, vector)
        combined = (original + hypothetical) / 2
        ranked = [i for i in np.argsort(-combined, kind="stable")
                  if original[i] >= _QUERY_FLOOR and hypothetical[i] >= _DRAFT_MATCH]
        return [passages[i] for i in ranked[:2]]
    except Exception:
        _LOG.warning("Project text lookup was unavailable", exc_info=True)
        return []


def format_project_text_evidence(question: str, project_name: str, passages: list[tuple[str, str]]) -> str:
    lines = [f"**{project_name}**", ""]
    if _DOC.search(question):
        lines += ["I can verify these project descriptions. A brochure page reference is unavailable.", ""]
    else:
        lines += ["Confirmation is limited to the wording in these project descriptions.", ""]
    lines.extend(f"- **{label}** — “{text}”" for label, text in passages)
    return "\n".join(lines)
