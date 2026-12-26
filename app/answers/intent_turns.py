"""Fast turns for predict and recommend (no LLM). Search/agent path stays unchanged."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from app.answers.intent_route import (
    _OFFPLAN,
    _READY_HOME,
    _property_type_from_text,
    classify_intent,
    extract_place,
    family_area_focus,
    merge_family_area_focus,
    goal_for_route,
    household_size,
    parse_bedrooms,
    parse_budget_aed,
    prior_anchor_question,
)
from app.answers.buyer_context import property_type_value
from app.answers.query_rewrite import has_exclusive_price_cap, price_floor
from app.answers.predict import (
    fetch_areas_near_budget,
    fetch_bedroom_median,
    fetch_place_trend,
    format_snapshot_answer,
    format_trend_answer,
)
from app.answers.recommend import (
    RECOMMEND_POOL,
    attach_market_activity,
    evidence_projects,
    format_afford_answer,
    fetch_family_areas,
    fetch_recommend_projects,
    fetch_studio_projects_under_budget,
    fetch_villa_projects_under_budget,
    format_family_areas,
    format_cheapest,
    format_open_areas,
    format_open_best,
    format_ranked_picks,
    format_ready_offplan,
    fetch_ready_offplan_stats,
    format_yield_areas,
    format_split_answer,
    rank_projects,
    wanted_bedrooms,
    within_months,
    _has_transaction_evidence,
)


def _summary(projects: list[dict], extra: dict | None = None) -> dict:
    payload = {
        "community": [],
        "projects": projects,
        "sub_communities": [],
        "listings": [],
        "brokers": [],
        "filter_no_match": False,
        "filter_evidence_projects": [],
        "project_total": len(projects),
    }
    if extra:
        payload.update(extra)
    return payload


def _shown_labels(conversation_memory) -> set[str]:
    names: set[str] = set()
    for item in getattr(conversation_memory, "active_candidates", None) or []:
        if not isinstance(item, dict):
            continue
        for key in ("name", "community", "area", "official_area"):
            value = item.get(key)
            if value:
                names.add(str(value).strip().lower())
    for turn in getattr(conversation_memory, "turns", None) or []:
        if not isinstance(turn, dict):
            continue
        for value in turn.get("candidate_names") or []:
            if value:
                names.add(str(value).strip().lower())
    return {name for name in names if name}


def _turn(
    question: str,
    answer: str,
    projects: list[dict],
    question_type: str = "search",
    standalone_question: str | None = None,
) -> dict:
    from app.answers.explain_contract import scrub_user_facing

    summary = _summary(projects)
    return {
        "question": question,
        "standalone_question": standalone_question or question,
        "question_type": question_type,
        "structured_summary": summary,
        "documents": [],
        "investment_analysis": None,
        "retrieval_result": {
            "question_type": question_type,
            "structured_data": {
                "community": [],
                "projects": projects,
                "sub_communities": [],
            },
            "documents": [],
        },
        "use_fast": True,
        "fast_answer": scrub_user_facing(answer),
        "context": None,
        "small_talk": None,
    }


def _search(
    filters: dict,
    limit: int = 6,
    skip_names: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Catalog ingress for recommend cards — oversample, then keep sale/rent evidence only."""
    skip = {str(name).strip().lower() for name in (skip_names or set()) if name}
    from app.retrieval.place_lock import drop_numbered_siblings

    fetch_n = max(limit * 3, limit + len(skip) + 8)
    if skip or limit > 10:
        from app.retrieval.propai_catalog import agent_projects

        raw: dict[str, Any] = {}
        if filters.get("communities"):
            raw["communities"] = filters["communities"]
        if filters.get("bedrooms") is not None:
            raw["bedrooms"] = filters["bedrooms"]
        if filters.get("max_price") is not None:
            raw["max_price"] = filters["max_price"]
        if filters.get("min_price") is not None:
            raw["min_price"] = filters["min_price"]
        if filters.get("handover_year") is not None:
            raw["handover_year"] = filters["handover_year"]
        rows, _ = agent_projects(raw, limit=min(fetch_n, 48), sort="cheapest")
        from app.answers.grounding import ground_project_rows

        matches = ground_project_rows(
            drop_numbered_siblings(
                [
                    row for row in rows
                    if str(row.get("name") or "").strip().lower() not in skip
                ],
                filters.get("communities") or [],
            )
        )
        return evidence_projects(matches)[:limit], []

    from app.listings.tools import search_projects

    raw: dict[str, Any] = {"limit": fetch_n, "sort": "cheapest"}
    if filters.get("communities"):
        raw["communities"] = filters["communities"]
    if filters.get("bedrooms") is not None:
        raw["bedrooms"] = filters["bedrooms"]
    if filters.get("max_price") is not None:
        raw["max_price_aed"] = filters["max_price"]
    if filters.get("handover_year") is not None:
        raw["handover_year"] = filters["handover_year"]
    if filters.get("property_types"):
        raw["property_types"] = filters["property_types"]
    result = search_projects(raw)
    matches = drop_numbered_siblings(
        [card["row"] for card in (result.cards or []) if isinstance(card, dict) and card.get("row")],
        filters.get("communities") or [],
    )
    closest = []
    for row in (result.output or {}).get("closest_matches") or []:
        closest.append({
            "id": row.get("id"),
            "name": row.get("name"),
            "price": row.get("starting_price_aed") or row.get("price"),
            "community": row.get("community"),
            "handover_time": row.get("handover"),
            "status": row.get("status"),
            "bedroom_min": None,
            "bedroom_max": None,
        })
    closest = drop_numbered_siblings(closest, filters.get("communities") or [])
    # One attach_market_activity pass for matches+closest (was 2× DB work).
    pool = list(matches) + list(closest)
    if pool:
        attach_market_activity(pool)
    matches = [row for row in matches if _has_transaction_evidence(row)][:limit]
    closest = [row for row in closest if _has_transaction_evidence(row)][:limit]
    return matches, closest


def predict_turn(question: str, conversation_memory=None, route: dict | None = None) -> dict | None:
    route = route or classify_intent(question, conversation_memory)
    if route.get("intent") != "predict":
        return None
    place = route.get("subject") or "Dubai"
    trend = fetch_place_trend(place)
    projects, closest = [], []
    try:
        projects, closest = _search({"communities": [place]}, limit=3)
    except Exception:
        projects, closest = [], []
    shown = projects or closest
    if route.get("kind") == "snapshot":
        beds = route.get("bedrooms")
        if isinstance(beds, int):
            beds = [beds]
        bedroom_stats = None
        if beds:
            bedroom_stats = []
            for count in beds:
                row = fetch_bedroom_median(place, int(count))
                bedroom_stats.append(row or {"bedrooms": int(count), "median": None, "sales": 0})
        answer = format_snapshot_answer(place, trend, shown, bedroom_stats)
        return _turn(question, answer, shown, question_type="search")
    answer = format_trend_answer(place, trend, shown)
    return _turn(question, answer, shown, question_type="prediction")


def _remember_recommend_state(
    conversation_memory,
    route: dict,
    projects: list[dict] | None = None,
) -> None:
    """Persist recommend slots so Phase 2 follow-ups re-run the same action."""
    if conversation_memory is None:
        return
    names = []
    for row in projects or []:
        name = str((row or {}).get("name") or "").strip()
        if name:
            names.append(name)
    updates = {
        "action": "recommend",
        "goal": goal_for_route(route),
        "kind": route.get("kind"),
        "place": route.get("subject"),
        "beds": route.get("bedrooms"),
        "budget_aed": route.get("budget_aed"),
        "month": None,
        "year": None,
        "ready_only": bool(route.get("ready_only")),
        "offplan_only": bool(route.get("offplan_only")),
        "search_preferences": route.get("search_preferences") or {},
        "search_property_type": route.get("property_type"),
        "search_budget_operator": route.get("search_budget_operator"),
        "prefer_cheaper": bool(route.get("prefer_cheaper")),
        "exclude_names": names[:40],
        "offset": 0,
        "last_result": {"project_total": len(projects or [])},
        "source_question": route.get("source_question") or None,
    }
    if hasattr(conversation_memory, "set_dialogue_state"):
        from app.memory.dialogue_state import normalize_dialogue_state

        conversation_memory.set_dialogue_state(normalize_dialogue_state(updates))
        return
    if hasattr(conversation_memory, "patch_dialogue_state"):
        conversation_memory.patch_dialogue_state(updates)
        return
    conversation_memory.dialogue_state = updates


def recommend_data_turn(question: str, conversation_memory=None, route: dict | None = None) -> dict | None:
    route = route or classify_intent(question, conversation_memory)
    if route.get("intent") != "recommend":
        return None
    kind = route.get("kind")
    if kind in {None, "shortlist"}:
        return None
    if kind in {"filtered", "afford", "cheapest"}:
        requirements = recommendation_requirements(question, route)
        if requirements.get("ready_only") or requirements.get("exclusive_max_price"):
            route = dict(route)
            if requirements.get("ready_only"):
                route["ready_only"] = True
            if requirements.get("exclusive_max_price"):
                route["search_budget_operator"] = "lt"
    if kind in {"filtered", "afford", "open_best"}:
        requirements = recommendation_requirements(question, route)
        if floor := requirements.get("min_price"):  # "above 10 million" is a search, and "show more" must keep it
            kind = "filtered"
            route = {**route, "kind": kind, "budget_aed": floor,
                     "search_budget_operator": "gt" if requirements["exclusive_min_price"] else "gte"}
    if not route.get("source_question"):
        route = dict(route)
        route["source_question"] = (
            prior_anchor_question(conversation_memory, question) or question
        )
    # Explicit requirements need a verified project pool.
    if kind == "open_best" and recommendation_requirements(question, route):
        route = dict(route)
        route["kind"] = "filtered"
        kind = "filtered"
    if kind == "community_shortlist":
        turn = _open_best_turn(question, route, conversation_memory)
    elif kind == "family_areas":
        turn = _family_areas_turn(question, route, conversation_memory)
    elif kind == "yield_areas":
        turn = _yield_areas_turn(question, route, conversation_memory)
    elif kind == "ready_offplan":
        turn = _ready_offplan_turn(question, route, conversation_memory)
    elif kind == "open_best":
        turn = _open_best_turn(question, route, conversation_memory)
    elif kind == "cheapest":
        turn = _cheapest_turn(question, route, conversation_memory)
    elif kind == "afford":
        turn = _afford_turn(question, route, conversation_memory)
    elif kind == "split":
        turn = _split_turn(question, route)
    elif kind == "filtered":
        turn = _filtered_turn(question, route, conversation_memory)
    else:
        return None
    if turn is not None:
        projects = (turn.get("structured_summary") or {}).get("projects") or []
        _remember_recommend_state(conversation_memory, route, projects)
        if ((kind in {"community_shortlist", "family_areas"} or route.get("community_examples")) and turn["structured_summary"].get("community")
                and hasattr(conversation_memory, "patch_dialogue_state")):
            names = [row["name"] for row in turn["structured_summary"]["community"]]
            conversation_memory.patch_dialogue_state({"last_result": {"communities": names}})
        if kind == "filtered" and projects:
            turn["recommendation_evidence"] = record_project_recommendation_evidence(
                projects, route, ranking=turn.pop("_investment_basis", None),
            )
    return turn


def record_project_recommendation_evidence(projects, scope, *, ranking=None):
    from app.retrieval.evidence_capture import record_evidence
    from app.retrieval.propai_catalog import RECOMMENDATION_RENT_MONTHS

    rows = []
    for row in projects:
        sale = row.get("recommendation_sale_evidence")
        rent = row.get("median_rent_aed")
        if not sale and not rent:
            continue
        evidence = {"project": row.get("name"), "project_key": row.get("location_key") or row.get("key") or row.get("id"),
                    "community": row.get("community"), "catalogue_status": row.get("project_status") or row.get("status")}
        if sale:
            evidence["sales"] = {**sale, "median_aed": row.get("price"), "latest_recorded_sale": row.get("last_sold_on")}
        if rent and row.get("rent_contracts"):
            evidence["registered_leases"] = {
                "median_annual_aed": rent, "count": row["rent_contracts"],
                "window_months": RECOMMENDATION_RENT_MONTHS,
                "bedrooms": sale.get("bedrooms") if sale else None, "gross_yield_pct": row.get("gross_yield_pct"),
                "count_basis": "Qualifying registered lease rows in the recommendation estimate; not a distinct contract count",
            }
        rows.append(evidence)
    if not rows:
        return False
    record_evidence("recommendation_project_cohorts", {
        "scope": {key: scope[key] for key in (
            "subject", "bedrooms", "property_type", "budget_aed", "ready_only", "offplan_only", "search_budget_operator",
        ) if scope.get(key) is not None},
        "projects": rows,
        **({"ranking": ranking} if ranking and len(rows) == len(projects) else {}),
    })
    return True


def _open_best_turn(question: str, route: dict | None = None, conversation_memory=None) -> dict:
    if (route or {}).get("kind") == "community_shortlist":
        from app.retrieval.evidence_capture import record_evidence
        from app.retrieval.propai_catalog import area_ranking

        beds = route.get("bedrooms")
        home = route.get("property_type") or "apartment"
        investing = route.get("goal") == "invest"
        cap = route.get("budget_aed")
        exclusive = route.get("search_budget_operator") == "lt"
        scope = {"budget_aed": cap, "exclusive": exclusive, "home_type": home,
                 "bedrooms": beds, "status": "Existing", "days_back": 365}
        metric = "best_yield" if investing else "ready_sales"
        rows = area_ranking(metric, beds, limit=route.get("limit") or 3, purchase_scope=scope)
        unit = ("studio " if beds == 0 else f"{beds}-bedroom " if beds is not None else "") + home
        ceiling = (f" {'below' if exclusive else 'at or below'} AED {cap:,}" if cap else "")
        basis = f"completed {unit} sales over the past year, with median prices{ceiling}" if cap else f"completed {unit} sales over the past year"
        lines = []
        if rows:
            lines.append(f"I’d start with **{rows[0]['place']}** " + (
                "for its indicative gross rental yield." if investing else
                "for the largest number of comparable sales in this shortlist."
            ))
            lines.extend(["", f"These communities were screened using {basis}.", ""])
            for i, row in enumerate(rows, 1):
                reason = (f" Median annual rent was **AED {row['rent']:,}** across {row['rents']:,} registered rentals, "
                          f"giving an indicative gross yield of **{row['yield_pct']:g}%**." if investing else "")
                lines.append(f"{i}. **{row['place']}** — median price **AED {row['price']:,}** "
                             f"across {row['sales']:,} sales.{reason}")
            lines.extend(["", "These are recorded prices. Check current asking prices and availability for the specific home."])
            if investing:
                lines.append("Yield compares area median annual rent with median sale price. The homes may differ. "
                             "Vacancy, maintenance and service charges reduce your return.")
            elif route.get("goal") == "family":
                lines.append("More sales give you more price comparisons. For family fit, check school access, "
                             "layout and commuting time for each building.")
        else:
            lines.append(f"I couldn’t confirm a community with enough comparable records for {basis}. "
                         "Individual homes may still be available. Which requirement can you adjust?")
        turn = _turn(question, "\n".join(lines), [])
        communities = [{"name": row["place"], "entity_type": "community", "signals": row} for row in rows]
        turn["structured_summary"]["community"] = communities
        turn["retrieval_result"]["structured_data"]["community"] = communities
        record_evidence("purchase_community_shortlist", {"metric": metric, "scope": scope, "areas": rows})
        turn["recommendation_evidence"] = bool(rows)
        return turn
    skip = _shown_labels(conversation_memory) if (route or {}).get("more") else set()
    areas = []
    try:
        from app.listings.tools import top_areas_by_sales

        areas = top_areas_by_sales(10 if skip else 5)
        if skip:
            areas = [
                row for row in areas
                if str(row.get("area") or "").strip().lower() not in skip
            ][:5]
    except Exception:
        areas = []
    projects: list[dict] = []

    def _open_area_card(name: str) -> dict | None:
        try:
            rows, _ = _search({"communities": [name]}, limit=1)
        except Exception:
            rows = []
        if not rows:
            return None
        tagged = dict(rows[0])
        tagged.setdefault("community", name)
        tagged.setdefault("entity_type", "project")
        return tagged

    area_names = [area.get("area") for area in areas[:3] if area.get("area")]
    if area_names:
        with ThreadPoolExecutor(max_workers=min(3, len(area_names))) as pool:
            futures = {
                pool.submit(_open_area_card, name): name for name in area_names
            }
            by_name = {}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    card = future.result()
                except Exception:
                    card = None
                if card:
                    by_name[name] = card
            for name in area_names:
                if name in by_name and by_name[name] not in projects:
                    projects.append(by_name[name])
    if not projects:
        matches, closest = _search({}, limit=5)
        projects = matches or closest
    if areas:
        answer = format_open_areas(
            areas,
            question=question,
            more=bool((route or {}).get("more")),
        )
    else:
        ranked = rank_projects(
            projects[:8],
            wanted_beds=wanted_bedrooms(question),
            attach_sales=False,
            goal="open_buy",
        )
        answer = format_open_best(ranked, question=question)
    turn = _turn(
        question,
        answer,
        projects[:5],
        question_type="search",
        standalone_question=(route or {}).get("source_question") or question,
    )
    if areas:
        turn["structured_summary"]["community"] = [
            {
                "name": row.get("area"),
                "official_area": row.get("official_area"),
                "signals": {
                    "price_psf": row.get("median_price_per_sqft_aed"),
                    "sales_12m": row.get("sales_12m"),
                },
            }
            for row in areas
            if row.get("area")
        ]
    return turn


def _cheapest_turn(question: str, route: dict | None = None, conversation_memory=None) -> dict:
    skip = _shown_labels(conversation_memory) if (route or {}).get("more") else set()
    place = (route or {}).get("subject")
    areas: list[dict] = []
    if not place:
        try:
            from app.listings.tools import top_areas_by_cheapest

            areas = top_areas_by_cheapest(10 if skip else 5)
            if skip:
                areas = [
                    row for row in areas
                    if str(row.get("area") or "").strip().lower() not in skip
                ][:5]
        except Exception:
            areas = []
    filters = recommendation_requirements(question, route or {})
    try:
        if filters:
            matches, closest = _verified_recommendation_pool(filters, limit=8, skip_names=skip), []
        else:
            matches, closest = _search(filters, limit=8, skip_names=skip)
    except Exception:
        matches, closest = [], []
    projects = (matches or closest)[:5]
    if filters and not projects:
        return _turn(question, "I couldn’t verify any projects that meet all the requested requirements.", [])
    if (route or {}).get("more") and not areas and not projects:
        answer = (
            "Those were the main low-price matches I have from recorded sales. "
            "Share a bedroom count or a nearby area and I’ll keep going."
        )
        return _turn(
            question,
            answer,
            [],
            question_type="search",
            standalone_question=(route or {}).get("source_question") or question,
        )
    answer = format_cheapest(
        areas,
        projects,
        place=place,
        more=bool((route or {}).get("more")),
    )
    turn = _turn(
        question,
        answer,
        projects[:5],
        question_type="search",
        standalone_question=(route or {}).get("source_question") or question,
    )
    if areas:
        turn["structured_summary"]["community"] = [
            {
                "name": row.get("area"),
                "official_area": row.get("official_area"),
                "signals": {
                    "price_psf": row.get("median_price_per_sqft_aed"),
                    "sales_12m": row.get("sales_12m"),
                    "median_sale_price_aed": row.get("median_sale_price_aed"),
                },
            }
            for row in areas
            if row.get("area")
        ]
    return turn


def _yield_areas_turn(question: str, route: dict | None = None, conversation_memory=None) -> dict:
    skip = _shown_labels(conversation_memory) if (route or {}).get("more") else set()
    place = (route or {}).get("subject")
    areas = []
    try:
        from app.listings.tools import top_areas_by_rent

        areas = top_areas_by_rent(10 if skip else 5)
        if skip:
            areas = [
                row for row in areas
                if str(row.get("area") or "").strip().lower() not in skip
            ][:5]
    except Exception:
        areas = []
    if (route or {}).get("more") and not areas:
        answer = (
            "Those were the main rental-activity areas I have. "
            "Share a budget and I’ll match buy options from the same data."
        )
        return _turn(
            question,
            answer,
            [],
            question_type="search",
            standalone_question=(route or {}).get("source_question") or question,
        )
    projects: list[dict] = []
    for area in areas[:5]:
        name = area.get("area")
        if not name:
            continue
        try:
            rows, _ = _search({"communities": [name]}, limit=1)
        except Exception:
            rows = []
        for row in rows:
            tagged = dict(row)
            tagged.setdefault("community", name)
            tagged.setdefault("entity_type", "project")
            key = str(tagged.get("name") or tagged.get("id") or "").strip().lower()
            if key and any(
                str(item.get("name") or item.get("id") or "").strip().lower() == key
                for item in projects
            ):
                continue
            projects.append(tagged)
        if len(projects) >= 5:
            break
    answer = format_yield_areas(areas, place=place)
    if (route or {}).get("more") and areas:
        answer = answer.replace(
            "From recorded rents, these Dubai areas currently have the most rental contracts:",
            "More areas with recorded rental contracts:",
            1,
        )
    turn = _turn(
        question,
        answer,
        projects[:5],
        question_type="search",
        standalone_question=(route or {}).get("source_question") or question,
    )
    if areas:
        communities = [
            {
                "name": row.get("area"),
                "official_area": row.get("official_area"),
                "entity_type": "community",
                "signals": {
                    "rent_contracts": row.get("rent_contracts"),
                    "median_yearly_rent_aed": row.get("median_yearly_rent_aed"),
                    "median_sale_price_aed": row.get("median_sale_price_aed"),
                    "sales_12m": row.get("sales_12m"),
                },
            }
            for row in areas
            if row.get("area")
        ]
        turn["structured_summary"]["community"] = communities
        data = (turn.get("retrieval_result") or {}).get("structured_data") or {}
        data["community"] = communities
        data["communities"] = communities
        turn["recommendation_evidence"] = True
    return turn


def _project_handover_year(row: dict) -> int | None:
    raw = row.get("handover_time") or row.get("handover")
    if not raw:
        return None
    year = getattr(raw, "year", None)
    if year is not None:
        return int(year)
    match = re.search(r"(19|20)\d{2}", str(raw))
    return int(match.group(0)) if match else None


def _is_ready_project(row: dict, this_year: int) -> bool:
    year = _project_handover_year(row)
    if year is not None:
        return year <= this_year
    status = str(row.get("status") or row.get("project_status") or "")
    return bool(re.search(r"complet|ready|existing|finished", status, re.I))


def _is_offplan_project(row: dict, this_year: int) -> bool:
    year = _project_handover_year(row)
    if year is not None:
        return year > this_year
    status = str(row.get("status") or row.get("project_status") or "")
    return bool(re.search(r"off[\s-]?plan|on sale|upcoming|presale|announced", status, re.I))


def _project_pool(filters: dict, limit: int = 8, sort: str = "cheapest") -> list[dict]:
    """Ready/off-plan examples must still have sales/rent evidence — not handover alone."""
    from app.answers.grounding import ground_project_rows
    from app.retrieval.propai_catalog import agent_projects

    raw: dict[str, Any] = {}
    if filters.get("communities"):
        raw["communities"] = filters["communities"]
    rows, _ = agent_projects(raw, limit=max(limit * 3, 24), sort=sort)
    return evidence_projects(ground_project_rows(rows or []))[:limit]


def _ready_offplan_turn(question: str, route: dict | None = None, conversation_memory=None) -> dict:
    from datetime import date

    skip = _shown_labels(conversation_memory) if (route or {}).get("more") else set()
    place = (route or {}).get("subject")
    stats = {}
    try:
        stats = fetch_ready_offplan_stats(place)
    except Exception:
        stats = {}
    filters: dict[str, Any] = {}
    if place:
        filters["communities"] = [place]
    this_year = date.today().year
    try:
        early = _project_pool(filters, limit=8, sort="earliest_handover")
        late = _project_pool(filters, limit=8, sort="latest_handover")
    except Exception:
        early, late = [], []
    ready = [
        row for row in early
        if _is_ready_project(row, this_year)
        and str(row.get("name") or "").strip().lower() not in skip
    ][:2]
    offplan = [
        row for row in late
        if _is_offplan_project(row, this_year)
        and str(row.get("name") or "").strip().lower() not in skip
    ][:2]
    shown = ready + [row for row in offplan if row not in ready]
    try:
        answer = format_ready_offplan(stats, ready, offplan, place=place)
    except (OSError, OverflowError, ValueError, TypeError):
        answer = format_ready_offplan(stats, [], [], place=place)
    if (route or {}).get("more"):
        answer = answer.replace(
            "From recorded sales in the last 12 months:",
            "More ready and off-plan examples from the same split:",
            1,
        )
    return _turn(
        question,
        answer,
        shown[:5],
        question_type="search",
        standalone_question=(route or {}).get("source_question") or question,
    )


def _described_as_townhouses(row: dict) -> bool:
    """The sale records file townhouses as villas; the project's own description is what tells them apart."""
    text = str(row.get("description") or row.get("text") or "")
    return bool(re.search(r"\btown\s?(?:house|home)s?\b", text, re.I)) and not re.search(r"\bvillas?\b", text, re.I)


def _usable_family_project(row: dict) -> bool:
    raw = row.get("handover_time") or row.get("handover")
    if not raw:
        return True
    year = getattr(raw, "year", None)
    if year is None:
        match = re.search(r"(19|20)\d{2}", str(raw))
        year = int(match.group(0)) if match else None
    if year is not None and year < 2016:
        return False
    return True


def _family_areas_turn(question: str, route: dict | None = None, conversation_memory=None) -> dict:
    # Always re-read the latest message so kids/towers follow-ups re-rank.
    asked = family_area_focus(question)
    focus = merge_family_area_focus(question, route)
    limit = (route or {}).get("limit") or 5
    limit = limit if type(limit) is int and 1 <= limit <= 5 else 5
    budget = (route or {}).get("budget_aed")
    prefer_cheaper = bool(
        (route or {}).get("prefer_cheaper")
        or re.search(
            r"\b(?:affordable|cheaper|low[- ]cost|budget[- ]friendly|lowest[- ]priced|cheapest)\b",
            question or "",
            re.I,
        )
    )
    prefer_premium = bool((route or {}).get("prefer_premium")) and not prefer_cheaper
    # Skip prior cards only for "show more" — focus refinements must reshuffle.
    skip = _shown_labels(conversation_memory) if (route or {}).get("more") else set()
    refined = bool(
        asked.get("avoid_towers") or asked.get("kids") or asked.get("want_villas")
    )
    logger = logging.getLogger("acot.validation")
    if logger.isEnabledFor(logging.INFO):
        state = (
            conversation_memory.get_dialogue_state()
            if hasattr(conversation_memory, "get_dialogue_state") else {}
        )
        logger.info("FAMILY_SCOPE_DEBUG %s", {
            "prefer_cheaper": prefer_cheaper,
            "budget": budget,
            "focus": focus,
            "route_exclusions": {key: value for key, value in (route or {}).items() if "exclu" in key.lower()},
            "state_exclusions": {key: value for key, value in state.items() if "exclu" in key.lower()},
        })
    areas = []
    try:
        pool = None if budget or prefer_cheaper or prefer_premium or skip or refined else 5
        areas = fetch_family_areas(pool, focus=focus)
        if skip:
            areas = [
                row for row in areas
                if str(row.get("area") or "").strip().lower() not in skip
            ]
        if (prefer_cheaper or prefer_premium) and areas:
            priced = [
                row for row in areas
                if row.get("median_family_sale")
            ]
            priced.sort(
                key=lambda row: int(row["median_family_sale"]),
                reverse=prefer_premium,
            )
            rest = [row for row in areas if row not in priced]
            areas = priced + rest
            if not budget:
                areas = areas[:5]
        elif not budget:
            areas = areas[:5]
    except Exception:
        areas = []
    fitting = None
    if budget and areas:
        fitting = [
            row for row in areas
            if row.get("median_family_sale") and int(row["median_family_sale"]) <= int(budget)
        ]
        if fitting:
            areas = fitting[:5]
        else:
            areas = areas[:5]
    areas = areas[:limit]
    projects: list[dict] = []
    villa_first = bool(focus.get("want_villas") or focus.get("avoid_towers") or focus.get("kids"))

    villas_only = (route or {}).get("home_type") == "villa" or bool(re.search(r"\bvillas?\b", question or "", re.I)
                                                                   and not re.search(r"\btown\s?(?:house|home)", question or "", re.I))

    def usable(row: dict) -> bool:
        return _usable_family_project(row) and not (villas_only and _described_as_townhouses(row))

    def _family_area_card(name: str) -> dict | None:
        mandatory = recommendation_requirements(question, route or {})
        if mandatory:
            try:
                verified = _verified_recommendation_pool(
                    {**mandatory, "communities": mandatory.get("communities", [name])},
                    limit=3,
                    skip_names=(),
                )
            except Exception:
                verified = []
            return next((row for row in verified if usable(row)), None)
        filters: dict[str, Any] = {"communities": [name], "bedrooms": 3}
        if villa_first:
            filters["property_types"] = ["VILLA"]
        try:
            rows, closest = _search(filters, limit=3)
        except Exception:
            rows, closest = [], []
        chosen = next((row for row in (rows or closest) if usable(row)), None)
        if chosen is None and villa_first:
            try:
                rows, closest = _search({"communities": [name], "bedrooms": 3}, limit=3)
            except Exception:
                rows, closest = [], []
            chosen = next((row for row in (rows or closest) if usable(row)), None)
        if not chosen:
            return None
        tagged = dict(chosen)
        tagged.setdefault("community", name)
        tagged.setdefault("entity_type", "project")
        return tagged

    if fitting != []:
        area_names = [area.get("area") for area in areas[:5] if area.get("area")]
        if area_names:
            with ThreadPoolExecutor(max_workers=min(5, len(area_names))) as pool:
                futures = {
                    pool.submit(_family_area_card, name): name for name in area_names
                }
                by_name: dict[str, dict] = {}
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        card = future.result()
                        if card:
                            expected = str(name).strip().casefold()
                            actual = {
                                str(card.get(key) or "").strip().casefold()
                                for key in ("community", "area")
                            }
                            if expected not in actual:
                                card = None
                    except Exception:
                        card = None
                    if card:
                        by_name[name] = card
                for name in area_names:
                    card = by_name.get(name)
                    if card and card not in projects:
                        projects.append(card)
                    if len(projects) >= 5:
                        break
    if areas:
        answer = format_family_areas(
            areas,
            focus=focus,
            budget_aed=budget,
            prefer_cheaper=prefer_cheaper,
            prefer_premium=prefer_premium,
        )
        if focus.get("avoid_towers") or focus.get("kids"):
            answer += ("\n\nVilla share compares completed sales. Building heights and the number "
                       "of high-rises need a separate check.")
        from app.retrieval.evidence_capture import record_evidence

        record_evidence("recommendation_family_area_cohorts", {
            "window_months": 12,
            "existing_sales": "Recorded completed villa and apartment sales after sale quality filters",
            "existing_villas": "Villa sales within those completed sales",
            "villa_sales": "All villa sales including off-plan. Entries labelled completed use existing_villas only.",
            "median_family_sale": "Median recorded sale price for completed homes with three or more bedrooms",
            "areas": [{key: area.get(key) for key in (
                "area", "existing_sales", "existing_villas", "existing_villa_share", "existing_family_sales",
                "villa_sales", "family_sales", "median_family_sale",
            )} for area in areas[:5]],
        })
    elif (route or {}).get("more"):
        answer = (
            "I already showed the main family communities from that ranking. "
            "Share a budget or ask for townhouses only and I’ll narrow the next list."
        )
        projects = []
    else:
        matches, closest = _search({"bedrooms": 3}, limit=5)
        projects = [row for row in (matches or closest) if _usable_family_project(row)][:5]
        ranked = rank_projects(
            projects[:8],
            wanted_beds=3,
            attach_sales=False,
            goal="family",
        )
        answer = format_ranked_picks(
            ranked,
            intro=(
                "Families usually need more bedrooms. "
                "These 3-bedroom options in our data are a practical starting point,"
            ),
            question=question,
            beds=3,
            goal="family",
        )
    if (route or {}).get("more") and areas:
        if prefer_cheaper:
            lead = "Cheaper family communities from the same ranking:"
        elif prefer_premium:
            lead = "Higher-priced family communities from the same ranking:"
        else:
            lead = "More family communities from the same ranking:"
        answer = lead + "\n\n" + "\n".join(
            answer.split("\n", 1)[-1].lstrip("\n").split("\n")
        )
    turn = _turn(
        question,
        answer,
        projects[:5],
        question_type="search",
        standalone_question=(route or {}).get("source_question") or question,
    )
    if areas:
        communities = [
            {
                "name": row.get("area"),
                "official_area": row.get("official_area"),
                "entity_type": "community",
                "signals": {
                    "existing_villas": row.get("existing_villas"),
                    "family_sales": row.get("existing_family_sales") or row.get("family_sales"),
                    "villa_townhouse_sales": row.get("villa_townhouse_sales"),
                    "median_family_sale": row.get("median_family_sale"),
                },
            }
            for row in areas
            if row.get("area")
        ]
        turn["structured_summary"]["community"] = communities
        turn["structured_summary"]["communities"] = communities
        data = (turn.get("retrieval_result") or {}).setdefault("structured_data", {})
        data["community"] = communities
        data["communities"] = communities
    return turn


def _afford_evidence_rows(rows: list[dict], budget: int | None, limit: int = 4) -> list[dict]:
    """Keep under-budget recent sales with real activity; never promote over-budget closest."""
    under = []
    for row in evidence_projects(rows, attach_sales=False):
        price = _num_price(row)
        if price is None:
            continue
        if budget and price > budget:
            continue
        under.append(row)
    if not under:
        return []
    ranked = sorted(
        under,
        key=lambda row: (
            -int(row.get("sales_count") or row.get("sales") or 0),
            _num_price(row) or 0,
        ),
    )
    strong = [
        row for row in ranked
        if int(row.get("sales_count") or row.get("sales") or 0) >= 3
    ]
    # Keep handover_time for compare tables. Cards hide past completion via the UI
    # when price_kind is recent_sale, so do not wipe the date here.
    return (strong if len(strong) >= 2 else ranked)[:limit]


def _afford_turn(question: str, route: dict, conversation_memory=None) -> dict:
    place = route.get("subject") or "Dubai"
    budget = int(route.get("budget_aed") or 0)
    beds = int(route["bedrooms"]) if route.get("bedrooms") is not None else 1
    skip = _shown_labels(conversation_memory) if route.get("more") else set()
    filters = recommendation_requirements(question, {**route, "bedrooms": beds})
    median = fetch_bedroom_median(place, beds) if not (filters.get("ready_only") or filters.get("property_type")) else None
    matches, closest = [], []
    try:
        matches, closest = _recommend_pool({**filters, "verify_recommendation_scope": True}, skip_names=skip)
    except Exception:
        matches, closest = [], []
    nearby = []
    if not matches and budget and median and budget < median["median"] * 0.92:
        nearby = fetch_areas_near_budget(budget)
    # Afford never promotes over-budget "closest" rows into the main list.
    shown = _afford_evidence_rows(matches, budget or None, limit=4)
    answer = format_afford_answer(
        place, budget or 0, median, shown, nearby, bedrooms=beds
    )
    if route.get("more"):
        answer = (
            answer.replace("You're asking whether", "More options for whether", 1)
            if shown
            else (
                f"Those were the main {beds}-bedroom matches in {place} around that budget. "
                "I can raise the budget or check a nearby community."
            )
        )
    return _turn(
        question,
        answer,
        shown,
        standalone_question=route.get("source_question") or question,
    )


def _split_turn(question: str, route: dict) -> dict:
    """Evidence-first split: only projects with recorded sales (industry comps pattern)."""
    from app.answers.intent_route import parse_bedrooms, parse_budget_aed

    budget = route.get("budget_aed")
    if budget is None:
        budget = parse_budget_aed(question)
    beds = parse_bedrooms(question) or []
    villa_beds = next((b for b in beds if isinstance(b, int) and b >= 3), 4)
    scope = recommendation_requirements(question, route)

    def candidates(property_type, bedrooms):
        return _verified_recommendation_pool(
            {**scope, "property_type": property_type, "property_types": [property_type], "bedrooms": bedrooms},
            limit=8,
            skip_names=(),
        )

    # Studios / villas from propai_sales in parallel — never catalog handover-only towers.
    with ThreadPoolExecutor(max_workers=2) as pool:
        if any(scope.get(field) for field in ("communities", "ready_only", "exclusive_max_price")):
            studio_future = pool.submit(candidates, "apartment", 0)
            villa_future = pool.submit(candidates, "villa", villa_beds)
        else:
            studio_future = pool.submit(fetch_studio_projects_under_budget, budget, limit=8)
            villa_future = pool.submit(
                fetch_villa_projects_under_budget, budget, limit=8, property_type="villa", bedrooms=villa_beds,
            )
        studio_rows = studio_future.result() or []
        villa_rows = villa_future.result() or []
    studios = [row for row in studio_rows if _has_transaction_evidence(row)][:2]
    villas = [row for row in villa_rows if _has_transaction_evidence(row)][:2]
    answer = format_split_answer(
        studios,
        villas,
        budget,
        villa_beds=villa_beds,
        question=question,
    )
    return _turn(question, answer, (studios + villas)[:6])


def _num_price(row: dict) -> float | None:
    value = row.get("price") or row.get("price_aed") or row.get("starting_price_aed")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def catalog_preferences(decision, prior=None):
    """Project evidence requested by the planner. Never inherit from a fresh task."""
    from app.retrieval.metro import ASK

    prior = prior if (prior and prior.get("action") in {"recommend", "search"}
                      and decision.get("task_relation") == "continue" and decision.get("scope") != "fresh") else {}
    prefs = dict(prior.get("search_preferences") or {})
    offplan = bool((prior or {}).get("offplan_only"))
    if decision.get("ready") is True:
        offplan = False
    if decision.get("metro_walk") is True:
        prefs["metro"] = "required"
    elif decision.get("metro_walk") is False:
        prefs.pop("metro", None)
    qualifiers = {str(value).strip().casefold() for value in decision.get("qualifiers") or ()}
    if any(ASK.search(value) for value in qualifiers):
        prefs["metro"] = "required"
    if "waterfront" in qualifiers:
        prefs["waterfront"] = "required"
    for edit in decision.get("constraints") or ():
        field, op = edit.get("field"), edit.get("operation")
        value = str(edit.get("value", "")).strip().casefold() if edit.get("value") is not None else ""
        if field == "ready" and op != "keep":
            # A false ready_only flag alone can also mean either status is allowed.
            offplan = op == "set" and value in {"false", "off-plan", "off_plan", "offplan"}
        if field not in {"feature", "transport"} or op == "keep":
            continue
        if field == "feature" and op == "clear" and not value:
            prefs.pop("waterfront", None)
            prefs.pop("metro", None)
        facet = "metro" if ASK.search(value) else "waterfront" if value == "waterfront" else None
        if not facet:
            continue
        if op in {"clear", "remove"}:
            prefs.pop(facet, None)
        elif op in {"set", "add", "prefer"}:
            if op != "prefer" or facet not in prefs:
                prefs[facet] = "preferred" if op == "prefer" else "required"
    return offplan, prefs


def recommendation_requirements(question, route):
    """Use the current recommendation's supplied requirements, not its score."""
    place = route.get("subject")
    home_type = property_type_value(route.get("property_type")) or _property_type_from_text(question)
    ready = route.get("ready_only") or (
        _READY_HOME.search(question or "") and not _OFFPLAN.search(question or "")
        and not re.search(r"\b(?:not|no preference for|either)\s+(?:a\s+)?(?:ready|completed)\b", question or "", re.I)
    )
    filters = {}
    if place and place.casefold() not in {"dubai", "on_screen"}:
        filters["communities"] = [place]
    beds = route.get("bedrooms")
    if beds is None and len(selections := parse_bedrooms(question)) == 1:
        beds = selections[0]
    if beds is not None:
        filters["bedrooms"] = beds
    budget = route.get("budget_aed") or parse_budget_aed(question)
    operator = route.get("search_budget_operator")
    floor = operator if operator in {"gt", "gte"} else None if operator else price_floor(question, budget)
    if budget and floor:
        filters.update(min_price=budget, exclusive_min_price=floor == "gt")
    elif budget:
        filters["max_price"] = budget
        if route.get("search_budget_operator") == "lt" or has_exclusive_price_cap(question):
            filters["exclusive_max_price"] = True
    if home_type:
        filters.update(property_type=home_type, property_types=[home_type])
    if ready:
        filters["ready_only"] = True
    elif route.get("offplan_only"):
        filters["offplan_only"] = True
    for key in ("metro", "waterfront", "near_area"):
        if value := (route.get("search_preferences") or {}).get(key):
            filters[key] = value
    return filters


def _verified_recommendation_pool(filters, *, limit, skip_names, sort="cheapest"):
    from app.retrieval.propai_catalog import agent_projects, exact_catalog_area

    query = {**filters, "verify_recommendation_scope": True, "strict_budget": True}
    place = (filters.get("communities") or [None])[0]
    if place:
        scope = exact_catalog_area(place)
        if scope is None:
            return []
        name, level = scope
        query.update(communities=[name], catalog_place_level=level)
    if filters.get("property_type") == "apartment":
        query["verify_apartment_type"] = True
    rows, _ = agent_projects(query, limit=limit, sort=sort, skip_names=skip_names)
    return _eligible_recommendation_rows(rows, filters)


def _eligible_recommendation_rows(rows, filters):
    budget, beds, floor = filters.get("max_price"), filters.get("bedrooms"), filters.get("min_price")
    return [
        row for row in rows
        if row.get("sale_evidence_scoped") and row.get("price_kind") == "recent_sale"
        and (beds is None or row.get("bedroom_min") == row.get("bedroom_max") == beds)
        and (budget is None or (price := _num_price(row)) is not None
             and (price < budget if filters.get("exclusive_max_price") else price <= budget))
        and (floor is None or (price := _num_price(row)) is not None
             and (price > floor if filters.get("exclusive_min_price") else price >= floor))
        and _has_transaction_evidence(row)
    ]


def eligible_shown_projects(question, projects, state):
    """Recheck mandatory filters without expanding the caller's selected set."""
    purchase = state if state.get("action") in {"search", "recommend"} else {}
    beds = parse_bedrooms(question)
    budget = parse_budget_aed(question)
    route = {
        "subject": extract_place(question) or purchase.get("place"),
        "bedrooms": beds[0] if len(beds) == 1 else purchase.get("beds"),
        "budget_aed": budget or purchase.get("budget_aed"),
        "property_type": _property_type_from_text(question) or purchase.get("search_property_type"),
        "ready_only": purchase.get("ready_only"),
        "search_budget_operator": None if budget is not None else purchase.get("search_budget_operator"),
    }
    filters = recommendation_requirements(question, route)
    if not filters:
        return projects
    keys = [key for row in projects if (key := row.get("key") or row.get("id"))]
    if not keys:
        return []
    verified = _verified_recommendation_pool({**filters, "catalog_keys": keys}, limit=len(keys), skip_names=())
    by_key = {row.get("key") or row.get("id"): row for row in verified}
    return [
        {**row, **by_key[key]} for row in projects
        if (key := row.get("key") or row.get("id")) and key in by_key
    ]


def _recommend_pool(
    filters: dict,
    skip_names: set[str] | None = None,
    pool_size: int = RECOMMEND_POOL,
) -> tuple[list[dict], list[dict]]:
    """30–50 bedroom-sale candidates for a place, inside the budget band when given."""
    communities = filters.get("communities") or []
    place = communities[0] if communities else None
    skip = {str(name).strip().lower() for name in (skip_names or set()) if name}
    fetch_limit = max(int(pool_size), RECOMMEND_POOL) + len(skip)
    if filters.get("verify_recommendation_scope"):
        return _verified_recommendation_pool(filters, limit=fetch_limit, skip_names=skip), []
    if not place:
        if filters.get("property_type") in {"villa", "townhouse"}:
            rows = fetch_villa_projects_under_budget(
                filters.get("max_price"),
                limit=fetch_limit,
                property_type=filters["property_type"],
                bedrooms=filters.get("bedrooms"),
            )
            kept = [
                row for row in rows
                if str(row.get("name") or "").strip().lower() not in skip
                and _has_transaction_evidence(row)
            ]
            return kept, []
        if filters.get("bedrooms") == 0 or filters.get("property_type") == "apartment":
            if filters.get("bedrooms") == 0:
                rows = fetch_studio_projects_under_budget(
                    filters.get("max_price"),
                    limit=fetch_limit,
                )
                kept = [
                    row for row in rows
                    if str(row.get("name") or "").strip().lower() not in skip
                    and _has_transaction_evidence(row)
                ]
                return kept, []
        return _search(filters, limit=fetch_limit, skip_names=skip)
    try:
        matches, closest = fetch_recommend_projects(
            place,
            bedrooms=filters.get("bedrooms"),
            budget=filters.get("max_price"),
            limit=fetch_limit,
            property_type=filters.get("property_type"),
        )
    except Exception:
        matches, closest = [], []
    matches = [
        row for row in matches
        if str(row.get("name") or "").strip().lower() not in skip
        and _has_transaction_evidence(row)
    ]
    closest = [
        row for row in closest
        if str(row.get("name") or "").strip().lower() not in skip
        and _has_transaction_evidence(row)
    ]
    return matches, closest


def _bed_request_label(bedrooms) -> str | None:
    if bedrooms is None:
        return None
    beds = int(bedrooms)
    if beds <= 0:
        return "studio"
    if beds == 1:
        return "1-bedroom"
    return f"{beds}-bedroom"


def _explain_filtered_request(
    route: dict,
    place: str | None,
    question: str | None = None,
    *,
    matched: bool = True,
) -> str | None:
    """Why this search: family size, bedrooms, place, and budget band.

    matched=True: listed rows sit in the requested band.
    matched=False: no in-band sales; never claim the list is 'near' that budget.
    """
    beds = route.get("bedrooms")
    people = route.get("household")
    if beds is None:
        parsed = parse_bedrooms(question)
        if parsed:
            beds = parsed[0]
    if people is None:
        people = household_size(question)
    if "budget_aed" in route:
        budget = route.get("budget_aed")
    else:
        budget = parse_budget_aed(question)
    label = _bed_request_label(beds)
    where = f" in {place}" if place else ""
    parts = []
    if people and label:
        if int(people) >= 4 and beds is not None and int(beds) >= 3:
            parts.append(
                f"A family of {int(people)} typically needs a {label}{where}: "
                "a room for the parents and separate rooms so the children are not sharing a studio or 1-bed"
            )
        elif int(people) >= 2 and beds is not None and int(beds) >= 1:
            parts.append(
                f"For {int(people)} people, a {label}{where} is a practical live-in size"
            )
        else:
            parts.append(f"You asked for a {label}{where} for {int(people)} people")
    elif label:
        parts.append(f"You asked for a {label}{where}")
    ptype = route.get("property_type")
    kind = f"{ptype}s" if ptype and str(ptype).strip().casefold() != "any" else None
    if kind and not label:
        parts.append(f"You asked for {kind}{where}")
    if budget and label:
        if matched:
            parts.append(
                f"the options below are recorded {label} sales{where} that sit near "
                f"AED {int(budget):,}, not far cheaper homes"
            )
        else:
            parts.append(
                f"I looked for recorded {label} sales{where} near AED {int(budget):,}, "
                f"not far cheaper homes"
            )
    elif budget and kind:
        if matched:
            parts.append(
                f"the options below are recorded {ptype} sales{where} that sit near "
                f"AED {int(budget):,}"
            )
        else:
            parts.append(
                f"I looked for recorded {ptype} sales{where} near AED {int(budget):,}"
            )
    elif budget:
        if matched:
            parts.append(
                f"the options below are recorded sales{where} that sit near AED {int(budget):,}"
            )
        else:
            parts.append(
                f"I looked for recorded sales{where} near AED {int(budget):,}"
            )
    if not parts:
        return None
    text = ". ".join(part[0].upper() + part[1:] if part else part for part in parts)
    return text.rstrip(".")


def _nearest_above_budget(rows: list[dict], budget: int, limit: int = 3) -> list[dict]:
    """Closest recorded sales above the ask — never treat them as in-budget matches."""
    ranked = []
    for row in rows:
        price = _num_price(row)
        if price is None or price <= budget:
            continue
        ranked.append((price - budget, row))
    ranked.sort(key=lambda item: item[0])
    return [row for _, row in ranked[:limit]]


def _filtered_turn(question: str, route: dict, conversation_memory=None) -> dict:
    place = route.get("subject")
    skip = _shown_labels(conversation_memory) if route.get("more") else set()
    if route.get("bedrooms") is None:
        parsed = parse_bedrooms(question)
        if parsed:
            route = dict(route)
            route["bedrooms"] = parsed[0]
    if route.get("household") is None:
        people = household_size(question)
        if people:
            route = dict(route)
            route["household"] = people
    filters = recommendation_requirements(question, route)
    if filters.get("min_price"):
        route = {**route, "budget_aed": 0}  # a minimum is not a spending limit, so nothing below ranks or words it as one
    ptype = filters.get("property_type")
    if place and route.get("general_area_shortlist") and not route.get("months") and set(filters) == {"communities"}:
        from app.retrieval.evidence_capture import record_evidence

        rows, _ = fetch_recommend_projects(place, limit=3, by_activity=True)
        rows = [row for row in rows if _has_transaction_evidence(row)]
        if rows:
            record_evidence("area_recommendation_basis", {
                "area": place, "order": "highest recorded sale count first",
                "price_basis": "median of recorded sale prices in the same 12-month area cohort",
                "window": "last 12 months", "projects": [row["name"] for row in rows],
            })
            lines = [f"Here are **{len(rows)} projects in {place}** to compare, ordered by recorded sales activity "
                     "over the last 12 months.", ""]
            for row in rows:
                lines.append(f"- **{row['name']}** — {row['sales_count']:,} recorded sales, "
                             f"median sale price **AED {row['price']:,}**.")
            lines.extend(["", "Sales activity shows how often units changed hands. The median is a project-level "
                          "benchmark. Share your budget, bedroom count, and whether you’re buying to live in or "
                          "invest, and I can narrow the shortlist. Current availability needs separate confirmation."])
            return _turn(question, "\n".join(lines), rows)
    if filters:
        filters["verify_recommendation_scope"] = True
    matches, closest = _recommend_pool(filters, skip_names=skip)
    if filters.get("verify_recommendation_scope"):
        matches = _eligible_recommendation_rows(matches, filters)
    months = route.get("months")
    exact = matches
    relaxed = None
    over_budget = False
    if months and matches:
        soon = [row for row in matches if within_months(row, int(months))]
        if soon:
            exact = soon
        else:
            exact = []
    bits = []
    if filters.get("ready_only"):
        bits.append("completed")
    elif filters.get("offplan_only"):
        bits.append("off-plan")
    if filters.get("bedrooms") is not None:
        bits.append(_bed_request_label(filters["bedrooms"]))
    bits.append(f"{ptype}s" if ptype else "properties")
    if filters.get("waterfront") == "required":
        bits.append("with waterfront evidence")
    if place:
        bits.append(f"in {place}")
    if filters.get("max_price"):
        operator = "below" if filters.get("exclusive_max_price") else "at or below"
        bits.append(f"{operator} AED {int(filters['max_price']):,}")
    elif filters.get("min_price"):
        operator = "above" if filters["exclusive_min_price"] else "at or above"
        bits.append(f"{operator} AED {int(filters['min_price']):,}")
    if months and not relaxed:
        bits.append("with an early handover")
    need = " ".join(bits) if bits else "this search"
    if route.get("more") and not matches:
        answer = (
            f"I already showed the closest recorded options for {need}. "
            "Nothing else in that area sits in the requested budget. "
            "Share a higher budget or a nearby area and I’ll keep going."
        )
        return _turn(
            question,
            answer,
            [],
            question_type="search",
            standalone_question=route.get("source_question") or question,
        )
    rows = exact
    if not rows and closest and not filters.get("verify_recommendation_scope"):
        if route.get("budget_aed"):
            rows = _nearest_above_budget(closest, int(route["budget_aed"]), limit=3)
            if rows:
                over_budget = True
                kind = f"{ptype} sales" if ptype else "sales"
                relaxed = (
                    f"There are no recorded {kind}"
                    f"{' in ' + place if place else ''} in that price band. "
                    f"These are the closest recorded {kind}, and they sit above "
                    f"AED {int(route['budget_aed']):,}."
                )
        else:
            rows = closest[:3]
    if not rows and filters.get("verify_recommendation_scope"):
        return _turn(
            question,
            f"I couldn’t verify any projects with recent recorded sales for {need}.",
            [],
            question_type="search",
            standalone_question=route.get("source_question") or question,
        )
    if not rows:
        need = " ".join(bits) if bits else "this search"
        alts: list[dict] = []
        if not filters.get("verify_recommendation_scope") and ptype in {"villa", "townhouse"} and route.get("budget_aed"):
            try:
                alts = [
                    row for row in fetch_villa_projects_under_budget(
                        int(route["budget_aed"]),
                        skip_place=place,
                        property_type=ptype,
                        bedrooms=route.get("bedrooms"),
                    )
                    if _has_transaction_evidence(row)
                ]
            except Exception:
                alts = []
        if alts:
            ranked = rank_projects(
                alts,
                budget_aed=route.get("budget_aed"),
                attach_sales=False,
                goal=goal_for_route(route) or route.get("goal") or "budget",
            )
            intro = (
                f"**Acot Recommend:** For {need}, the strongest latest recorded {ptype} "
                f"sales at or under AED {int(route['budget_aed']):,} are below — "
                "ranked by transaction activity first."
            )
            answer = format_ranked_picks(
                ranked,
                intro=intro,
                question=question,
                place=place,
                beds=route.get("bedrooms"),
                budget_aed=route.get("budget_aed"),
                goal=goal_for_route(route) or route.get("goal") or "budget",
            )
            ordered = []
            by_name = {str(row.get("name") or "").lower(): row for row in alts}
            for item in ranked.get("ranked") or []:
                row = by_name.get(str(item.get("name") or "").lower())
                if row and row not in ordered:
                    ordered.append(row)
            return _turn(
                question,
                answer,
                (ordered or alts)[:3],
                question_type="search",
                standalone_question=route.get("source_question") or question,
            )
        explain = _explain_filtered_request(route, place, question)
        if ptype in {"villa", "townhouse"}:
            miss = (
                f"**Acot Recommend:** Latest recorded {ptype} sales at that budget are thin. "
                "Share a community or a higher budget and I will match the strongest "
                "transaction-backed options for you."
            )
        else:
            miss = (
                f"**Acot Recommend:** Latest recorded options for {need} are thin right now. "
                "Share a community or tweak the budget and I will match stronger sales-backed picks."
            )
        answer = f"{explain}. {miss}" if explain else miss
        return _turn(
            question,
            answer,
            [],
            question_type="search",
            standalone_question=route.get("source_question") or question,
        )
    # Guardrail for every filtered ask: never ship over-budget rows as band matches.
    budget = route.get("budget_aed")
    if budget and not over_budget:
        rows = [
            row for row in rows
            if (price := _num_price(row)) is not None and price <= float(budget)
        ]
        if not rows:
            return _turn(
                question,
                (
                    f"{_explain_filtered_request(route, place, question, matched=False) or f'You asked for {need}'}. "
                    f"I couldn’t find recorded {need} in recorded sales."
                ),
                [],
                question_type="search",
                standalone_question=route.get("source_question") or question,
            )
    if filters.get("metro") and route.get("community_examples"):
        # The catalogue already ordered the eligible pins by distance.
        # A project is evidence for its community, not a community-wide walk time.
        examples = {}
        for row in rows:
            if row.get("community") and row.get("metro_station"):
                examples.setdefault(row["community"], row)
            if len(examples) == (route.get("record_limit") or 3):
                break
        if not examples:
            return _turn(question, "A mapped project and station are needed to check metro access within these filters.", [])
        lines = [f"For metro access, consider these communities. The examples are {need} "
                 "based on recorded sales over the last 12 months.", ""]
        for name, row in examples.items():
            station = row["metro_station"]
            lines.append(f"- **{name}** — {row['name']}, about **{station['km']:.1f} km** from "
                         f"{station['station']} station. Median recorded sale: **AED {row['price']:,}**.")
        lines.extend(["", "Distances are straight-line estimates from each project, not walking routes. "
                      "Check the pedestrian route to the station entrance before choosing a home. "
                      "Past sale prices do not confirm current availability."])
        turn = _turn(question, "\n".join(lines), list(examples.values()))
        communities = [{"name": name, "entity_type": "community"} for name in examples]
        turn["structured_summary"]["community"] = communities
        turn["retrieval_result"]["structured_data"]["community"] = communities
        return turn
    ranked = rank_projects(
        rows,
        wanted_beds=route.get("bedrooms"),
        budget_aed=None if over_budget else route.get("budget_aed"),
        attach_sales=False,
        goal=goal_for_route(route) or route.get("goal"),
    )
    explain = _explain_filtered_request(
        route, place, question, matched=not over_budget
    )
    if explain and filters.get("verify_recommendation_scope"):
        explain = explain.replace("that sit near ", "within your budget of ").replace(", not far cheaper homes", "")
    if over_budget:
        intro = explain or f"You asked for {need}"
    elif route.get("more"):
        intro = (
            "More options for " + " ".join(bits) + ","
            if bits else "More matching projects,"
        )
        if not relaxed:
            relaxed = "These are further options for the same request, beyond the ones already on screen."
    elif explain:
        intro = explain
    elif bits:
        lead = " ".join(bits)
        intro = lead[0].upper() + lead[1:] + "," if lead[:3] in {"in ", "at "} else "For " + lead + ","
    else:
        intro = "From the matching projects,"
    opening = None
    if (
        filters.get("verify_recommendation_scope")
        and not over_budget
        and not relaxed
        and not route.get("more")
        and not route.get("household")
        and not months
    ):
        count = len((ranked.get("ranked") or [])[:3])
        if count:
            count_label = {1: "one", 2: "two", 3: "three"}.get(count, str(count))
            description = []
            if filters.get("ready_only"):
                description.append("completed")
            elif filters.get("offplan_only"):
                description.append("off-plan")
            beds = filters.get("bedrooms")
            if beds is not None:
                description.append("studio" if beds == 0 else f"{beds}-bedroom")
            property_type = filters.get("property_type")
            description.append({
                "apartment": "apartment projects",
                "villa": "villa projects",
                "townhouse": "townhouse projects",
            }.get(property_type, "projects"))
            label = " ".join(description)
            where = f" in {place}" if place else ""
            budget = filters.get("max_price")
            budget_text = ""
            if budget:
                operator = "below" if filters.get("exclusive_max_price") else "at or below"
                budget_text = f" {operator} AED {budget:,}"
            elif filters.get("min_price"):
                operator = "above" if filters["exclusive_min_price"] else "at or above"
                budget_text = f" {operator} AED {filters['min_price']:,}"
            project_label = f"one {label.removesuffix('s')}" if count == 1 else f"{count_label} {label}"
            here = "here is" if count == 1 else "here are"
            if route.get("presentation_purpose") == "investment":
                opening = (
                    f"For investment{where}, I would shortlist "
                    f"{project_label}{budget_text} based on recorded market activity."
                )
            elif (goal_for_route(route) or route.get("goal")) == "family":
                opening = f"For families considering {place}, " if place else "For families, "
                opening += (
                    f"{here} {project_label} worth exploring based on the available bedroom options, "
                    "completion details and recorded prices"
                )
                if budget_text:
                    opening += f", with recorded median sale prices{budget_text}"
                opening += "."
            elif filters.get("ready_only"):
                opening = (
                    f"{here.capitalize()} {project_label}{where} worth reviewing"
                    + (f", with recorded median sale prices{budget_text}" if budget_text else "")
                    + "."
                )
            else:
                opening = (
                    f"Based on recent recorded sales, {here} {project_label}{where} worth considering"
                    + (f", with recorded median sale prices{budget_text}" if budget_text else "")
                    + "."
                )
    answer = format_ranked_picks(
        ranked,
        intro=intro,
        relaxed=None if over_budget else relaxed,
        question=question,
        place=place,
        beds=route.get("bedrooms"),
        budget_aed=route.get("budget_aed"),
        goal=goal_for_route(route) or route.get("goal"),
        opening=opening,
    )
    if filters.get("offplan_only"):
        answer += ("\n\n**Delivery risk:** Recorded sales support the price comparison. "
                   "They do not establish a developer’s delivery record. Check construction progress "
                   "and the contractual handover terms before relying on an estimated date.")
    if over_budget and relaxed:
        # Nothing matched the budget: say that first, not after a page of picks.
        answer = f"**{relaxed}**\n\n{answer}"
    ordered = []
    by_name = {str(row.get("name") or "").lower(): row for row in rows}
    for item in ranked.get("ranked") or []:
        row = by_name.get(str(item.get("name") or "").lower())
        if row and row not in ordered:
            ordered.append(row)
    turn = _turn(
        question,
        answer,
        (ordered or rows)[:3],
        question_type="search",
        standalone_question=route.get("source_question") or question,
    )
    shown = (turn.get("structured_summary") or {}).get("projects") or []
    if filters.get("offplan_only"):
        from app.answers.turn_resolve import market_today

        today = market_today().isoformat()
        dates = []
        for project in shown:
            estimate = str(project.get("handover_time") or "")
            if not estimate:
                continue
            if re.match(r"^\d{4}-\d{2}-\d{2}", estimate):
                estimate = estimate[:10]
                if estimate < today:
                    estimate += " (estimate has passed, confirm the revised date)"
            dates.append(f"- {project['name']}: {estimate}")
        if dates:
            turn["fast_answer"] += "\n\n**Estimated handovers**\n" + "\n".join(dates)
    if filters.get("metro"):
        turn["fast_answer"] += "\n\n**Metro access** (straight-line estimates, not walking routes)\n" + "\n".join(
            f"- {p['name']}: {p['metro_station']['km']:.1f} km to {p['metro_station']['station']}"
            for p in shown if p.get("metro_station"))
    items = (ranked.get("ranked") or [])[:len(shown)]
    if (ranked.get("goal") == "invest" and ranked.get("can_rank") and ranked.get("winner")
            and len(shown) == len(items) > 1 and all(i.get("row") == row for i, row in zip(items, shown))):
        # Keep the actual decision with its cohort for review, off the public cards.
        turn["_investment_basis"] = {
            "first_overall": ranked["winner"]["name"],
            "weighted_factors": ranked["used_factors"],
            "display_order": [item["name"] for item in items],
        }
    return turn
