"""How far is a project or community from the Dubai Metro: straight-line distance from its map pin to the stations.

Places come from propai_projects / sub_communities / communities coordinates; stations from data/dubai_metro_stations.json
(operating Red and Green lines). The question is matched to a place name with typo tolerance ("azizi vence 14").
"""
from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from app.core.progress import report
from app.database.postgres import fetch
from app.retrieval.evidence_capture import record_evidence

ASK = re.compile(r"\bmetro\b|\bmetro\s*station|\btube\b", re.I)
_STATIONS = json.loads((Path(__file__).resolve().parents[2] / "data" / "dubai_metro_stations.json").read_text())
_FILLER = {"the", "from", "to", "of", "in", "at", "near", "far", "how", "is", "it", "a", "dubai", "tower", "towers",
           "residence", "residences", "building", "by"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+", (text or "").casefold())


@lru_cache(maxsize=1)
def _places() -> tuple:
    rows = fetch("select distinct name, master_project as parent, latitude, longitude, 'project' as kind from propai_projects "
                 "where latitude is not null "
                 "union all select distinct name, community, latitude, longitude, 'sub-community' from sub_communities "
                 "where latitude is not null "
                 "union all select distinct name, null, latitude, longitude, 'community' from communities where latitude is not null")
    return tuple((r["name"], r["parent"], float(r["latitude"]), float(r["longitude"]), r["kind"], tuple(_tokens(r["name"])))
                 for r in rows if 24.6 < float(r["latitude"]) < 25.5)


_ASK_WORDS = {"metro", "station", "stations", "distance", "nearest", "closest", "km", "walk", "walking"}


def _asked(question: str) -> set[str]:
    """Question words, plus the full name behind any short alias (JVC, JLT, DIP)."""
    from app.retrieval.propai_catalog import known_dubai_label

    words = [w for w in _tokens(question) if w not in _ASK_WORDS]
    for w in words:
        if 2 <= len(w) <= 4 and not w.isdigit() and (label := known_dubai_label(w)):
            words += _tokens(label)
    return set(words)


def _covers(words: list[str], asked: set[str]) -> bool:
    """Every name word asked; a typo ("vence") is forgiven only next to an exact word of the same name."""
    exact = [w in asked for w in words]
    if not any(exact):
        return False
    return all(hit or (len(w) >= 5 and not w.isdigit() and
                       any(SequenceMatcher(None, w, a).ratio() >= 0.8 for a in asked if not a.isdigit()))
               for w, hit in zip(words, exact))


def find_place(question: str):
    """Best place named in the question: every word of its name present (typos allowed), most words wins."""
    asked = _asked(question)
    best, best_score = None, 0
    for place in _places():
        words = [w for w in place[5] if w not in _FILLER] or list(place[5])
        if not _covers(words, asked):
            continue
        score = (len(words), sum(len(w) for w in words), place[4] == "project")
        if best is None or score > best_score:
            best, best_score = place, score
    return best


def _km(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def nearest(lat: float, lon: float, n: int = 3) -> list[dict]:
    found = [{"station": s["name"], "km": round(_km(lat, lon, s["lat"], s["lon"]), 1)} for s in _STATIONS["stations"]]
    return sorted(found, key=lambda s: s["km"])[:n]


def answer(question: str) -> str | None:
    """Markdown answer, or None when no place in the question has a map pin."""
    report("understanding", "Looking up the place on the map")
    place = find_place(question)
    if place is None:
        return None
    name, parent, lat, lon, kind, _ = place
    stations = nearest(lat, lon)
    report("fetching", f"Measured {name} to {len(_STATIONS['stations'])} Dubai Metro stations")
    record_evidence("metro_distance", {
        "place": name, "place_type": kind, "within": parent, "latitude": lat, "longitude": lon,
        "nearest_stations": stations, "method": "straight-line (great-circle) distance from the place's map pin; "
        "road and walking routes are longer", "stations_source": _STATIONS["source"],
        "stations_covered": "operating Dubai Metro Red and Green lines (incl. Route 2020); Blue Line not yet open",
        "walking_guide": "within 1 km straight-line: a short walk (about 10-15 minutes); over 3 km: too far to walk, "
                         "so a car, taxi or bus is needed to reach the station"})
    first, rest = stations[0], stations[1:]
    where = f" ({parent})" if parent else ""
    lines = [f"The nearest Dubai Metro station to **{name}**{where} is **{first['station']}**, "
             f"about **{first['km']} km** away in a straight line."]
    if first["km"] <= 1:
        lines.append("That is within walking distance for most people (roughly 10–15 minutes on foot).")
    elif first["km"] > 3:
        lines.append("That is too far to walk; you would need a car, taxi or bus to reach the station.")
    lines.append("\nNext closest: " + "; ".join(f"{s['station']} ({s['km']} km)" for s in rest) + ".")
    pin = "the community's central map pin (parts of a large community can be closer or farther)" \
        if kind != "project" else "the project's map pin"
    lines.append(f"\nDistances are straight-line from {pin}; the actual road or walking route "
                 "is longer. Stations covered: operating Red and Green lines (Blue Line not yet open). "
                 "Source: station locations from OpenStreetMap.")
    return "\n".join(lines)
