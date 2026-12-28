"""One name resolver for places and projects: exact database match first, then pgvector, then SQL facts.

"Dubai Hils Estate", "Arabian Ranch 3", "Sobha Hartland two", "Binghati Hills": the user's spelling does not
match a stored label, so the exact lookups find nothing and the answer used to fall back to a web search. Here
the stored labels nearest in meaning (pgvector, the MiniLM column on propai_places) are re-scored by spelling
similarity, and only a clear winner is used. Nothing is corrected when the name already matches exactly, when
the best match is not clearly better than the next one, or when the spelling is too different.
"""

from __future__ import annotations

import difflib
import logging
import re
from functools import lru_cache

log = logging.getLogger("acot.name_resolver")

_NUMBERS = {"1": "i", "one": "i", "2": "ii", "two": "ii", "3": "iii", "three": "iii", "4": "iv", "four": "iv",
            "5": "v", "five": "v", "first": "i", "second": "ii", "third": "iii"}
_SKIP = {"dubai", "uae", "all dubai", "united arab emirates"}
_MIN_SPELLING = 0.72   # spelling similarity a correction needs on its own
_MIN_VECTOR = 0.55     # the vector score a candidate needs at all
_CLEAR_MARGIN = 0.03   # the winner must beat the next different label by this much
# A correction used without asking: real typos ("Dubai Hils Estate", "Palm Jumeria", "Business bey") score 0.88 and
# above. Below this the match may be a different place ("Zzyzx Gardens" -> Zazen Gardens, 0.77): ask the user.
SURE_SPELLING = 0.85


def is_sure(found: dict | None) -> bool:
    """A resolve() result close enough in spelling to use without asking the user."""
    return bool(found) and float(found.get("spelling") or 0) >= SURE_SPELLING


def _norm(text: str) -> str:
    words = re.sub(r"[^a-z0-9 ]+", " ", str(text or "").casefold()).split()
    return " ".join(_NUMBERS.get(word, word) for word in words)


_ROMAN = {"i", "ii", "iii", "iv", "v"}


def _family(label: str) -> str:
    """'BINGHATTI HILLS - 1' and 'DAMAC LAGOONS - NICE 1' belong to the families 'binghatti hills', 'damac lagoons'."""
    return _norm(str(label).split(" - ")[0])


def _spelling(asked: str, label: str) -> float:
    a, b = _norm(asked), _norm(label)
    if not a or not b:
        return 0.0
    whole = difflib.SequenceMatcher(None, a, b).ratio()
    # "Damac lagoon" vs "DAMAC LAGOONS - NICE 1": compare against the label's leading words of the same length.
    head = " ".join(b.split()[:len(a.split())])
    score = max(whole, difflib.SequenceMatcher(None, a, head).ratio() * 0.97)
    if len(a.split()) >= 2 and f" {a} " in f" {b} ":
        score = max(score, 0.95)  # "Marina Gate" inside "JUMEIRAH LIVING MARINA GATE"
    asked_numbers = {w for w in a.split() if w in _ROMAN}
    if asked_numbers and asked_numbers != {w for w in b.split() if w in _ROMAN}:
        score *= 0.85  # "Arabian Ranch 3" is phase III, never II or the parent
    return score


class _Unavailable(Exception):
    """The database could not be asked. Raised (never returned) so no cache keeps a failure as an answer."""


@lru_cache(maxsize=1024)
def _exact(name: str) -> bool:
    from app.retrieval.propai_catalog import exact_catalog_area, exact_project_candidates

    try:
        return bool(exact_catalog_area(name)) or bool(exact_project_candidates(name))
    except Exception as exc:
        raise _Unavailable from exc


def is_exact(name: str) -> bool:
    """True when the name is stored as written; also True when the database is unavailable (never correct a name
    that could not be checked)."""
    try:
        return _exact(name)
    except _Unavailable:
        return True


@lru_cache(maxsize=1024)
def _resolve(name: str) -> tuple | None:
    from app.retrieval.propai_vector_search import search_places, search_propai

    try:
        rows = search_propai(name, "places", 8) + search_places(name, 3)
    except Exception as exc:
        log.warning("vector name search unavailable", exc_info=True)
        raise _Unavailable from exc
    scored = []
    for row in rows:
        label, vector = row.get("label"), float(row.get("score") or 0)
        if not label or vector < _MIN_VECTOR:
            continue
        spelling = _spelling(name, label)
        scored.append((round(0.6 * spelling + 0.4 * vector, 4), spelling, vector, label, row.get("level")))
    scored.sort(reverse=True)
    if not scored or scored[0][1] < _MIN_SPELLING:
        return None
    best = scored[0]
    # A community and its own phases or buildings are one family; prefer the community when it is a candidate.
    family = _family(best[3])
    head = next((row for row in scored if _norm(row[3]) == family and row[4] in {"master", "area"}), None)
    if head and head[1] >= _MIN_SPELLING:
        best = head
    elif " - " in str(best[3]) and any(_family(row[3]) == family and _norm(row[3]) != _norm(best[3])
                                       and row[1] >= _MIN_SPELLING for row in scored):
        return None  # "Creek Beach": several projects of one family and no community of that name; do not pick one
    runner = next((row for row in scored if _family(row[3]) != family), None)
    if runner and best[0] - runner[0] < _CLEAR_MARGIN:
        return None  # two different places fit about equally: do not guess
    return best


_CACHE: dict = {}
_CACHE_SECONDS = 6 * 3600  # stored names change with the daily data load; a name is matched once per 6 hours
_CACHE_LOCK = __import__("threading").Lock()


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def resolve(name: str) -> dict | None:
    """{"asked", "name", "level", "spelling", "vector"} when `name` has no exact match and one stored place or
    project clearly fits it; None otherwise (including when the name is already exact).
    Each name is matched once and remembered: matching costs several database round trips, and one answer
    asks for the same names many times."""
    import time

    key = " ".join(str(name or "").split()).casefold()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit and time.monotonic() - hit[0] < _CACHE_SECONDS:
        return dict(hit[1]) if hit[1] else None
    try:
        found = _resolve_once(name)
    except _Unavailable:
        return None  # not remembered: the next question asks the database again
    with _CACHE_LOCK:
        if len(_CACHE) > 4000:
            _CACHE.clear()
        _CACHE[key] = (time.monotonic(), dict(found) if found else None)
    return found


def _resolve_once(name: str) -> dict | None:
    asked = re.sub(r"\s+", " ", str(name or "")).strip()
    if len(asked) < 3 or asked.casefold() in _SKIP or _exact(asked):
        return None
    found = _resolve(asked)
    if not found:
        return None
    _, spelling, vector, label, level = found
    if " ".join(re.sub(r"[^a-z0-9 ]+", " ", label.casefold()).split()) == " ".join(
            re.sub(r"[^a-z0-9 ]+", " ", asked.casefold()).split()):
        return None  # only the letter case differs: the name is already right
    log.info("name_resolver asked=%r matched=%r level=%s spelling=%.2f vector=%.2f", asked, label, level, spelling, vector)
    return {"asked": asked, "name": label, "level": level, "spelling": spelling, "vector": vector}


def correct_plan(decision: dict) -> dict:
    """The planner's place and project names, each replaced by its stored label when only pgvector finds it.

    Returns the same plan when nothing changed; otherwise a copy with `_name_corrections` listing what changed."""
    if not isinstance(decision, dict):
        return decision
    changes, plan = [], dict(decision)
    for key in ("place", "project"):
        if isinstance(plan.get(key), str) and (fix := resolve(plan[key])):
            plan[key] = fix["name"]
            changes.append(fix)
    entities = []
    for entity in plan.get("entities") or ():
        if (isinstance(entity, dict) and entity.get("kind") in {"area", "project"} and isinstance(entity.get("name"), str)
                and (fix := resolve(entity["name"]))):
            entity = {**entity, "name": fix["name"]}
            if not any(c["asked"] == fix["asked"] for c in changes):
                changes.append(fix)
        entities.append(entity)
    if not changes:
        return decision
    if plan.get("entities"):
        plan["entities"] = entities
    plan["_name_corrections"] = [{"asked": c["asked"], "matched": c["name"]} for c in changes]
    if isinstance(plan.get("standalone_question"), str):
        for change in changes:  # the query engine reads this question, so it must carry the stored name too
            plan["standalone_question"] = re.sub(re.escape(change["asked"]), change["name"], plan["standalone_question"],
                                                 flags=re.I)
    return plan


def _display(label: str) -> str:
    """'ARABIAN RANCHES III' -> 'Arabian Ranches III'."""
    return " ".join(w.upper() if w.casefold() in _ROMAN else w.capitalize() for w in str(label).split())


def correction_note(decision: dict, question: str = "") -> str:
    """'I matched “Dubai Hils Estate” to **Dubai Hills Estate** in our records.' for each name corrected in this
    question (a name carried over from an earlier turn was already explained there)."""
    asked = str(question or "").casefold()
    notes = [f"“{c['asked']}” to **{_display(c['matched'])}**" for c in (decision or {}).get("_name_corrections") or ()
             if not asked or c["asked"].casefold() in asked]
    return f"I matched {' and '.join(notes)} in our records.\n\n" if notes else ""
