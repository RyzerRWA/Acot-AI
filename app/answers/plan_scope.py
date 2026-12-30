"""Shared scope normalization for semantic market actions.
Dates are inclusive in the user/plan representation, exclusive at the SQL end.
Do not guess a missing year or silently downgrade a range to a calendar year.
"""
from datetime import date, timedelta
from calendar import month_name, monthrange
import re
from decimal import Decimal, InvalidOperation

_MONTHS = {n.lower(): i for i,n in enumerate(month_name) if i}
_MONTHS.update({n[:3]:i for n,i in list(_MONTHS.items())})
_M = '|'.join(sorted(_MONTHS,key=len,reverse=True))
_RANGE = re.compile(rf'\b(?:between|from)\s+({_M})\s*(?:(\d{{4}})\s*)?(?:and|to|through|until|[-–])\s+({_M})\s+(\d{{4}})\b',re.I)
_NAMED_WINDOW = re.compile(rf'\b({_M})\s+(?:(\d{{4}})\s+)?(?:to|through)\s+({_M})\s+(\d{{4}})\b', re.I)
_ISO = re.compile(r'\b(?:between|from)\s+(\d{4}-\d{2}-\d{2})\s+(?:and|to|through|until)\s+(\d{4}-\d{2}-\d{2})\b', re.I)
_HALF_YEAR = re.compile(r"\b(?:(first|second)\s+half\s+(?:of\s+)?|h([12])\s+)(20\d{2})\b", re.I)
_SALES = {'sales_list','sales_count','sales_stat'}
_SAME_PERIOD = re.compile(r'\b(?:same|unchanged|previous|existing)\s+(?:dates?|period|date range|time window|timeframe)\b', re.I)


ALL_TIME_START = date(1998, 1, 1)  # the first year with registered sales


def explicit_date_range(text):
    """Return a closed date interval when the original wording specifies one."""
    from app.answers.sales_window import asks_all_time
    from app.answers.turn_resolve import market_today

    text = text or ''
    if m := _ISO.search(text):
        a,b=map(date.fromisoformat,m.groups())
    elif m := (_RANGE.search(text) or _NAMED_WINDOW.search(text)):
        first,y1,last,y2=m.groups(); y2=int(y2); y1=int(y1 or y2)
        a=date(y1,_MONTHS[first.lower()],1)
        month=_MONTHS[last.lower()]; b=date(y2,month,monthrange(y2,month)[1])
    elif m := _HALF_YEAR.search(text):
        year = int(m[3])
        first = (m[1] or "").lower() == "first" or m[2] == "1"
        a, b = (date(year, 1, 1), date(year, 6, 30)) if first else (date(year, 7, 1), date(year, 12, 31))
    elif asks_all_time(text):
        a, b = ALL_TIME_START, market_today()
    else:
        return None
    if a>b: raise ValueError('Please confirm the start and end dates in chronological order.')
    return a.isoformat(), b.isoformat()


def period_label(start, last_day):
    """"2025-01-01 to 2025-06-30", or plain words when the range is every recorded year."""
    return f"all recorded years, up to {last_day}" if str(start) == ALL_TIME_START.isoformat() else f"{start} to {last_day}"


def date_scope(question, decision, previous, *, carry):
    """Resolve dates into existing sales_scope slots. None means no exact range.
    A calendar/rolling period supersedes old exact bounds, but location/bed edits do not.
    """
    edits={r['field']:r for r in decision.get('constraints') or [] if r.get('operation')!='keep'}
    explicit=explicit_date_range(question)
    from_edit,to_edit=edits.get('from_date'),edits.get('to_date')
    old=(previous.get('sales_scope') or {}) if carry else {}
    year, month = decision.get('year'), decision.get('month')
    if not explicit and from_edit and to_edit and type(year) is int and type(month) is int:
        first = date(year, month, 1)
        last = date(year, month, monthrange(year, month)[1])
        if (from_edit.get('value') == first.isoformat()
                and to_edit.get('value') == (last + timedelta(days=1)).isoformat()):
            return None  # The explicit month supersedes synthesized SQL bounds.
    if not explicit and old.get('date_from') and old.get('date_to'):
        old_last = (date.fromisoformat(old['date_to']) - timedelta(days=1)).isoformat()
        if (not any(key in edits for key in ('month', 'year', 'months'))
                and from_edit and to_edit and from_edit['value'] == old['date_from']
                and to_edit['value'] in {old_last, old['date_to']}):
            return {key: old[key] for key in ('date_from', 'date_to')}
    # Stored SQL end is exclusive. An unchanged user period must not be
    # reinterpreted as an inclusive planner date (which adds another day).
    text = question or ''
    temporal_change = re.search(rf'\b(?:{_M}|\d{{4}}|months?|years?|quarters?|weeks?|days?|yesterday|today|last|past|since|until|before|after|earlier|later|date range|period|dates?)\b', text, re.I)
    same_period = _SAME_PERIOD.search(text)
    if (not explicit and old.get('date_from') and old.get('date_to')
            and (not temporal_change or same_period and not re.search(rf'\b(?:{_M}|\d{{4}}|last|past|since|until|before|after|earlier|later)\b', text, re.I))):
        a, end = date.fromisoformat(old['date_from']), date.fromisoformat(old['date_to'])
        if a >= end:
            raise ValueError('Please confirm the requested date range.')
        return {'date_from':a.isoformat(), 'date_to':end.isoformat()}
    if explicit:
        a,b=map(date.fromisoformat,explicit)
        # Prefer original explicit complete interval over a lossy calendar year.
    elif from_edit or to_edit:
        if any(r and r.get('operation') not in {'set','clear'} for r in (from_edit,to_edit)):
            raise ValueError('Please confirm the requested date range.')
        if from_edit and to_edit and from_edit['operation']==to_edit['operation']=='clear': return None
        a=(date.fromisoformat(from_edit['value']) if from_edit and from_edit['operation']=='set' else date.fromisoformat(old['date_from']) if not from_edit and old.get('date_from') else None)
        b=(date.fromisoformat(to_edit['value']) if to_edit and to_edit['operation']=='set' else date.fromisoformat(old['date_to'])-timedelta(days=1) if not to_edit and old.get('date_to') else None)
        if not a or not b: raise ValueError('Please confirm both dates for the requested sales period.')
    elif any(k in edits for k in ('month','year','months')):
        return None
    elif any(decision.get(k) is not None for k in ('month','year','months')) and (
        not old.get('date_from') or re.search(rf'\b(?:{_M}|\d{{4}}|months?|years?|quarters?|weeks?|days?)\b', question or '', re.I)):
        return None
    elif old.get('date_from') and old.get('date_to'):
        a=date.fromisoformat(old['date_from']); b=date.fromisoformat(old['date_to'])-timedelta(days=1)
    else:
        return None
    if a>b: raise ValueError('Please confirm the start and end dates in chronological order.')
    return {'date_from':a.isoformat(),'date_to':(b+timedelta(days=1)).isoformat()}


def exact_period_note(scope):
    scope=scope or {}
    if scope.get('date_from') and scope.get('date_to'):
        end=date.fromisoformat(str(scope['date_to']))-timedelta(days=1)
        if str(scope['date_from']) == ALL_TIME_START.isoformat():
            return f'\n\nPeriod: **{period_label(scope["date_from"], end.isoformat())}**.'
        return f'\n\nPeriod: **{scope["date_from"]} to {end.isoformat()} inclusive**. Older and later records are excluded.'
    return ''


def referenced_area(question, decision, state, named):
    """Bind one area to a follow-up, never a project, a list label or a guessed place."""
    from app.answers.query_rewrite import _AREA_REFERENCE, _EXISTENTIAL
    from app.retrieval.propai_catalog import known_dubai_label

    place = state.get("place")
    if (not place or named or state.get("sale_project_key") or len(state.get("catalog_areas") or ()) > 1
            or state.get("action") not in _SALES | {"search", "availability", "rental_evidence",
                                                     "market_evidence", "market_cohort", "affordability", "recommend"}
            or decision.get("project") or decision.get("subject") in {"named_project", "shown_projects"}
            or decision.get("areas_add") or decision.get("areas_remove")):
        return None
    targets = [decision.get("place")]
    for entity in decision.get("entities") or ():
        if entity.get("kind") == "project" or entity.get("role") == "exclude":
            return None
        if entity.get("kind") == "area":
            targets.append(entity.get("name"))
    for edit in decision.get("constraints") or ():
        if edit.get("field") == "area":
            if edit.get("operation") not in {"keep", "set"}:
                return None
            targets.append(edit.get("value"))
    canonical = known_dubai_label(place) or place
    if any((known_dubai_label(item) or item).casefold() != canonical.casefold()
           for item in targets if isinstance(item, str) and item):
        return None
    # A new operation can explicitly point back to an area. Exclude existential
    # uses (e.g. "are there ...") even when the model leaves the area slot empty.
    reference = _AREA_REFERENCE.search(question) or re.search(r"\bthere\b", question, re.I)
    points_back = reference and not _EXISTENTIAL.search(question[:reference.start()])
    if not points_back and decision.get("task_relation") not in {"continue", "switch", "review"}:
        return None
    return canonical


def registered_rent_scope(question, decision, state):
    """Resolve area lease filters identically for an initial and a corrected plan."""
    from app.answers.area_comparison import areas_in
    from app.answers.analytical_context import comparison_bounds
    from app.answers.turn_resolve import market_today

    if (decision.get("project") or decision.get("subject") in {"named_project", "shown_projects"}
            or any(e.get("kind") == "project" for e in decision.get("entities") or ())):
        raise ValueError("Which building should I check for the registered leases?")
    named = areas_in(question)
    if len(named) > 1:
        raise ValueError("Which community should I use for these individual lease records?")
    slots = normalize_scope_slots(decision, project_comparison=True)
    prior = referenced_area(question, slots, state, named)
    place = next(iter(named), None) or prior or slots.get("place")
    edits = {c.get("field"): c.get("operation") for c in decision.get("constraints") or ()}
    same_task = state.get("action") == "rental_evidence" and decision.get("task_relation") == "continue"
    reuse = bool(prior or same_task)
    beds = slots.get("beds")
    if beds is None and reuse and edits.get("bedrooms") not in {"clear", "remove"}:
        beds = state.get("beds")
    selection = {"place": place, "beds": beds}
    home = slots.get("home_type")
    if home is None and reuse and edits.get("property_type") not in {"clear", "remove"}:
        home = state.get("sale_property_type") or state.get("search_property_type")
    if home in {"apartment", "villa", "townhouse", "flat"}:
        selection["home_type"] = "apartment" if home == "flat" else home
    count = decision.get("record_limit")
    if type(count) is int and count > 0:
        selection["limit"] = min(count, 15)
    elif same_task:
        selection["limit"] = state.get("limit")
    # A location reference alone does not request an old sales period or purchase cap.
    dates = {"year", "month", "months", "from_date", "to_date"}
    keep_dates = (same_task or (reuse and (_SAME_PERIOD.search(question)
                  or any(edits.get(k) == "keep" for k in dates))))
    if any(edits.get(k) in {"clear", "remove"} for k in dates):
        keep_dates = False
    # A "same period" reference binds to the last executed scope, even
    # when the planner filled an unrelated default window into the new plan.
    if (keep_dates and _SAME_PERIOD.search(question)
            and (state.get("year") or (state.get("sales_scope") or {}).get("date_from")
                 or (state.get("sales_window") or {}).get("months"))
            and not re.search(rf"\b(?:{_M}|\d{{4}}|last|past|since|until|before|after|earlier|later)\b",
                              question, re.I)):
        slots = dict(slots, year=None, month=None, months=None,
                     constraints=[c for c in slots.get("constraints") or () if c.get("field") not in dates])
        selection["period_from_state"] = True
    exact = date_scope(question, slots, state, carry=keep_dates)
    year, month, months = (slots.get(k) for k in ("year", "month", "months"))
    if keep_dates and not exact and not months and not year:
        year = state.get("year")
        if month is None:
            month = state.get("month")
            months = (state.get("sales_window") or {}).get("months")
    if exact:
        selection["sales_scope"] = exact
    elif months:
        start, end = comparison_bounds({"months": months}, market_today())
        selection["sales_scope"] = {"date_from": start, "date_to": end}
    elif month and not year:
        raise ValueError("Which year should I use for the lease records?")
    elif year:
        selection.update(year=year, month=month)
    return selection


def carry_task_scope(decision, state):
    action=decision.get('requested_action'); prior=state.get('action')
    return decision.get('task_relation')=='continue' and (action==prior or action in _SALES and prior in _SALES)


def shown_comparison_keeps_scope(decision, state):
    """A displayed set already embodies the filters used to produce it."""
    metric = decision.get("requested_metric")
    if (metric and metric not in CARD_SALES_METRICS) or decision.get("metric"):
        return False
    # The planner may copy the buyer's words into "attribute" ("cheapest projects"). Only a different card field
    # (developer, handover, size...) is a different measure; a restated sale-price label keeps the comparison.
    attribute = str(decision.get("attribute") or "").strip().casefold()
    if attribute and not (metric in CARD_SALES_METRICS and attribute not in _NON_SALE_CARD_FIELDS):
        return False
    return requested_scope_is_unchanged(decision, state)


_NON_SALE_CARD_FIELDS = frozenset({"developer", "handover", "bedrooms", "amenities", "status", "size"})


CARD_SALES_METRICS = {"sale_statistics", "sales_statistics", "recorded_sales", "recorded_sale_price",
                      "sale_price", "median_sale_price", "sale_count", "sales_activity", "recent_sales_activity"}
SALE_METRIC_IDS = ("recorded_sale_price", "median_sale_price", "mean_sale_price", "sale_count")
PROJECT_RECORD_METRICS = (*SALE_METRIC_IDS, "latest_sale_date", "median_annual_rent", "rental_contract_count", "latest_lease_date")
SALE_ORDERS = ("newest", "price_asc", "price_desc")
SALE_AGGREGATES = {"median_sale_price": "median", "mean_sale_price": "mean"}
_SALE_METRIC_ALIASES = {"recorded_sale_median": "median_sale_price", "count": "sale_count",
                        "recorded_sales_count": "sale_count", "transaction_count": "sale_count",
                        "sales_activity": "sale_count", "recent_sales_activity": "sale_count",
                        "sale_price": "recorded_sale_price"}


_PRICE_WORDS = re.compile(r"(?:^|[_\s])(?:prices?|priced|cheap\w*|expensive\w*|costl?\w*|afford\w*|lowest|highest)(?:$|[_\s])")
_NOT_SALE_PRICE = re.compile(r"sq\s*ft|sqft|per[_\s]|rent|lease|service|yield|fee|charge|psf")


def _card_price_label(name):
    """The planner words the card's price measure freely ("price", "cheapest_project"); on saved cards that is
    the median recorded sale price. Rent, fees, yields and per-sq-ft measures stay their own measures."""
    if name in _SALE_METRIC_ALIASES or name in CARD_SALES_METRICS:
        return name
    return "median_sale_price" if _PRICE_WORDS.search(name) and not _NOT_SALE_PRICE.search(name) else name


def normalize_card_sales_metric(metric, metrics=()):
    if metrics:
        parts = set(metrics)
        if parts == {"sale_count", "median_sale_price"} or parts == {"sale_count", "recorded_sale_price"}:
            return "sale_statistics"
        return next(iter(parts)) if len(parts) == 1 else None
    if not isinstance(metric, str):
        return metric
    names = re.split(r"(?:_and_|\s+and\s+|\s*[+,]\s*)", metric.casefold().strip())
    names = [_card_price_label(name) for name in names]
    parts = {_SALE_METRIC_ALIASES.get(name, name) for name in names}
    if parts in ({"sale_count", "median_sale_price"}, {"sale_count", "recorded_sale_price"}):
        return "sale_statistics"
    if len(names) == 1:
        return _SALE_METRIC_ALIASES.get(names[0], names[0] if names[0] == "median_sale_price" else metric)
    return metric


def normalize_sale_operation(decision):
    """An extrema aggregate can select one result; a batch is a paginatable list."""
    action, stat, limit = (decision.get(key) for key in ("requested_action", "stat", "record_limit"))
    if action in {"sales_list", "sales_stat"} and stat in {"cheapest", "highest"} and type(limit) is int and limit > 1:
        return {**decision, "requested_action": "sales_list", "stat": None}
    metrics = decision.get("requested_metrics") or ()
    if (action in {"sales_count", "sales_stat"} and isinstance(metrics, (list, tuple)) and metrics
            and all(isinstance(metric, str) and (metric in SALE_AGGREGATES or metric == "sale_count") for metric in metrics)):
        measures = [metric for metric in metrics if metric in SALE_AGGREGATES]
        if measures:
            return {**decision, "requested_action": "sales_stat", "requested_metric": measures[0], "stat": SALE_AGGREGATES[measures[0]]}
    if action == "sales_count" and stat:
        return {**decision, "stat": None}
    return decision


def same_sale_page_scope(page, state):
    if not page:
        return False
    scope = state.get("sales_scope") or {}
    window = {} if state.get("year") or scope.get("date_from") or scope.get("date_to") else state.get("sales_window") or {}
    fields = {"place": "place", "bedrooms": "beds", "year": "year", "month": "month",
              "property_type": "sale_property_type", "max_price": "budget_aed", "project_key": "sale_project_key"}
    return (all(page.get(key) == state.get(slot) for key, slot in fields.items())
            and (not page.get("catalog_place_level") or page.get("catalog_place_level") == state.get("catalog_place_level"))
            and (page.get("sales_scope") or {}) == scope and (page.get("window") or {}) == window
            and bool(page.get("exclusive_max_price")) == bool(state.get("strict_budget")))


def project_page_reference(question):
    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
    ordinal = re.search(r"\b(first|second|third|fourth|fifth|\d{1,2}(?:st|nd|rd|th))\s+(?:[\w-]+[ \t]+){0,3}(?:list|page|batch)\b", question, re.I)
    if ordinal:
        token = ordinal[1].lower()
        return ordinals[token] if token in ordinals else int(token[:-2])
    numbered = re.search(r"\b(?:list|page|batch)\s+(\d{1,2})\b", question, re.I)
    return int(numbered[1]) if numbered else None


def select_displayed_candidates(rows, names, excluded):
    """Select verified card IDs or unique display labels within the shown set."""
    def matching(name):
        value = name.strip().casefold()
        return [row for row in rows if value in {
            str(row.get(field) or "").strip().casefold() for field in ("name", "id", "key")
        }]

    included, omitted = [matching(name) for name in names], [matching(name) for name in excluded]
    if any(len(matches) != 1 for matches in (*included, *omitted)):
        return []
    return [row for row in rows if (not included or any(row is matches[0] for matches in included))
            and not any(row is matches[0] for matches in omitted)]


def resume_search_measures(plan, memory, question):
    """Use the accepted page's lease period only on a refinement of that search."""
    if (plan.get("task_relation") != "continue" or plan.get("scope") == "fresh" or plan.get("project")
            or plan.get("actions") or plan.get("secondary_actions")):
        return plan
    browse = getattr(memory, "project_browse", None) or {}
    period = browse.get("lease_period")
    if not period or not hasattr(memory, "get_dialogue_state"):
        return plan
    state, previous = memory.get_dialogue_state(), browse.get("scope") or {}
    if state.get("action") != "search" or any(state.get(k) != previous.get(k) for k in (
            "place", "catalog_areas", "budget_aed", "beds", "search_property_type", "ready_only")):
        return plan
    from app.answers.analytical_context import comparison_bounds
    from app.answers.turn_resolve import market_today
    from app.retrieval.propai_catalog import RECENT_SALE_MONTHS

    start, end = comparison_bounds({"months": RECENT_SALE_MONTHS}, market_today())
    through = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    if tuple(period) != (start, through) or explicit_date_range(question):
        return plan
    dates = {"from_date", "to_date", "month", "year", "months"}
    edits = plan.get("constraints") or ()
    supplied = [e for e in edits if e.get("field") in dates and e.get("operation") != "keep"]
    if (any(plan.get(k) is not None for k in ("year", "month"))
            or plan.get("months") not in (None, RECENT_SALE_MONTHS)):
        return plan
    # Planner dates can echo the inclusive UI end or exclusive SQL end.
    # Neither representation changes a previously verified window.
    allowed = {"from_date": {start}, "to_date": {through, end}, "months": {str(RECENT_SALE_MONTHS)}}
    if any(e.get("operation") != "set" or str(e.get("value")) not in allowed.get(e["field"], ())
           for e in supplied):
        return plan
    # A change to the active purchase filters keeps the measures from the
    # accepted page even when the planner omits unchanged date/metric slots.
    filter_edit = plan.get("requested_action") == "search" and any(
        e.get("field") in {"bedrooms", "budget_aed", "area", "ready", "property_type"}
        and e.get("operation") in {"set", "add", "remove", "replace", "clear"} for e in edits)
    if supplied and not (filter_edit or _SAME_PERIOD.search(question)) and any(e["field"] != "months" for e in supplied):
        return plan
    result = {**plan, "constraints": [
        {**e, "operation": "keep"} if e in supplied else e for e in edits]}
    if (not plan.get("requested_metric") and not plan.get("requested_metrics")
            and not plan.get("metric") and not plan.get("attribute")
            and (filter_edit or plan.get("requested_action") == "page_next" or _SAME_PERIOD.search(question)
                 or any(e.get("field") in dates and e.get("operation") == "keep" for e in edits))):
        result.update(requested_metrics=["median_annual_rent"],
                      evidence_sources=list(dict.fromkeys([*(plan.get("evidence_sources") or ()), "leases"])))
    return result


def requested_scope_is_unchanged(decision, state):
    """Distinguish copied filter values from actual changes to a saved result set."""
    sale = state.get("action") in _SALES
    if sale and decision.get("sale_order"):
        order = (state.get("displayed_sales") or {}).get("order") or state.get("sale_order") or "newest"
        if decision["sale_order"] != order:
            return False
    window = state.get("sales_window") or {}
    sold_scope = state.get("sales_scope") or {}
    end = sold_scope.get("date_to")
    if end:
        end = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    saved = {
        "area": state.get("place"), "bedrooms": state.get("beds"),
        "project": state.get("place") if sale and state.get("sale_project_key") else None,
        "budget_aed": state.get("budget_aed"),
        "property_type": state.get("sale_property_type" if sale else "search_property_type"),
        "developer": state.get("search_developers") or None,
        "ready": sold_scope.get("status") == "Existing" if sale else bool(state.get("ready_only")),
        "month": state.get("month"), "year": state.get("year"), "months": window.get("months"),
        "from_date": sold_scope.get("date_from"), "to_date": end,
    }
    cap_operator = ("lt" if state.get("strict_budget") else "lte") if sale else state.get("search_budget_operator")
    if not sale and state.get("catalog_areas"):
        from app.retrieval.propai_catalog import known_dubai_label

        targets = [item for item in decision.get("constraints") or ()
                   if item.get("field") == "area" and item.get("operation") != "keep"]
        if targets:
            if any(c.get("operation") != "set" or not c.get("value") for c in targets):
                return False

            def canonical(name):
                return (known_dubai_label(name) or name).strip().casefold()

            if {canonical(c["value"]) for c in targets} != {canonical(name) for name, _ in state["catalog_areas"]}:
                return False
    for item in decision.get("constraints") or []:
        field, operation = item.get("field"), item.get("operation")
        if field == "area" and not sale and state.get("catalog_areas"):
            continue  # Checked as a complete set, never against the display label.
        if operation == "keep" or (field == "record_limit" and operation == "set"):
            continue
        if operation == "clear" and saved.get(field) is None and field in saved:
            continue
        if field not in saved or operation not in {"set", "lt", "lte"}:
            return False
        if operation != "set" and (field != "budget_aed" or operation != cap_operator):
            return False
        value = item.get("value")
        if field == "developer":
            from app.retrieval.propai_catalog import developers_in_question

            developers = state.get("search_developers") or []
            if not value or not developers:
                return False
            requested = {group.casefold() for group in developers_in_question(f"projects by {value}")}
            if not requested:
                requested = {str(value).strip().casefold()}
            if requested != {group.casefold() for group in developers}:
                return False
            continue
        previous = saved[field]
        if field == "area" and value and previous:
            from app.retrieval.propai_catalog import known_dubai_label

            value, previous = (known_dubai_label(name) or name for name in (value, previous))
        if (value is None or previous is None
                or str(value).strip().casefold() != str(previous).strip().casefold()):
            return False
    return True


def normalize_scope_slots(decision, *, project_comparison=False):
    """Copy typed set/clear edits to the scalar adapter, never infer a preference is a cap."""
    result=dict(decision)
    if not project_comparison and result.get('requested_action') not in _SALES | {'search'}:
        return result
    for index, item in enumerate(decision.get('constraints') or []):
        field, op, value=item.get('field'),item.get('operation'),item.get('value')
        if (field == "bedrooms" and op == "set" and str(value).strip().casefold() == "any"
                and result.get("beds") is None):
            # An unrestricted category clears the inherited count, including studio.
            op = "clear"
            result["constraints"] = list(result["constraints"])
            result["constraints"][index] = {**item, "operation": op, "value": None}
        slot={'bedrooms':'beds','budget_aed':'budget_aed','months':'months','month':'month','year':'year','ready':'ready','property_type':'home_type','area':'place'}.get(field)
        if not slot: continue
        if op=='clear': result[slot]=None if slot!='ready' else False
        elif op=='set' or field=='budget_aed' and op in {'lt','lte'}:
            try:
                if slot=='ready':
                    if str(value).lower() not in {'true','false'}: raise ValueError('Invalid readiness flag')
                    result[slot]=str(value).lower()=='true'
                elif slot=='home_type':
                    home_type = str(value).strip().casefold()
                    if home_type in {'studio', 'studio apartment', 'studio flat'}:
                        result['beds'] = 0
                        home_type = 'apartment'
                    result[slot] = home_type
                elif slot=='place':
                    if not isinstance(value,str) or not value.strip(): raise ValueError('Missing place')
                    result[slot]=value.strip()
                else:
                    if slot == "beds" and isinstance(value, str) and not value.strip().isdecimal():
                        from app.answers.intent_route import parse_bedrooms

                        parsed = parse_bedrooms(value)
                        if len(parsed) == 1:
                            value = parsed[0]
                    if slot == 'month':
                        if match := re.fullmatch(r'(\d{4})-(0[1-9]|1[0-2])', str(value)):
                            year = int(match[1])
                            if not 1900 <= year <= 9998 or result.get('year') not in {None, year}:
                                raise ValueError('Conflicting calendar year')
                            result['year'], value = year, match[2]
                        elif isinstance(value, str):
                            value = _MONTHS.get(value.strip().casefold(), value)
                    if slot == "budget_aed" and result.get("requested_action") == "search" and isinstance(value, str):
                        # The typed edit can include the AED unit already implied by the slot.
                        amount = re.fullmatch(r"(AED\s*)?(\d{1,3}(?:,\d{3})+|\d+)(\s*AED)?", value.strip(), re.I)
                        if amount and bool(amount[1]) != bool(amount[3]):
                            value = amount[2].replace(",", "")
                            if result.get(slot) is not None and Decimal(str(result[slot])) != Decimal(value):
                                raise ValueError("Conflicting budget")
                    n=Decimal(str(value));
                    if not n.is_finite() or n!=n.to_integral_value(): raise ValueError('Invalid integer filter')
                    if slot=='beds' and not 0<=n<=20: raise ValueError('Invalid bedroom count')
                    if slot=='budget_aed' and n<=0: raise ValueError('Invalid budget')
                    if slot=='month' and not 1<=n<=12: raise ValueError('Invalid calendar month')
                    if slot=='months' and not 1<=n<=1200: raise ValueError('Invalid rolling period')
                    if slot=='year' and not 1900<=n<=9998: raise ValueError('Invalid calendar year')
                    result[slot]=int(n)
            except (InvalidOperation,ValueError,TypeError,OverflowError): raise ValueError(f'Please confirm the {field} filter.')
    if not result.get('place') and result.get('subject') not in {'named_project','shown_projects'}:
        targets=list(dict.fromkeys(e['name'] for e in result.get('entities') or [] if e.get('kind')=='area' and e.get('role') in {'target','replace'} and isinstance(e.get('name'),str) and e['name'].strip()))
        if len(targets)==1: result['place']=targets[0]
    return result


def candidate_cap_rows(rows, cap, exclusive=False):
    """Only use the same displayed recorded-price measure to enforce a hard cap."""
    out=[]
    for row in rows:
        try: price=Decimal(str(row.get('price')))
        except (InvalidOperation,TypeError,ValueError): continue
        if price.is_finite() and price>0 and (price<cap if exclusive else price<=cap): out.append(row)
    return out


def _portfolio_budget_reference(question, scenario):
    """Resolve a price reference only against the last accepted portfolio inputs."""
    from app.answers.intent_route import parse_budget_aed

    if not scenario or scenario.get("kind") != "portfolio_split":
        return None
    text = question or ""
    if (parse_budget_aed(text) or re.search(r"\b\d[\d,]{4,}\b", text)
            or re.search(r"\b(?:all[- ]in|including fees|rental budget|rent budget|original budget|"
                         r"ignore|disregard|without|remove|no budget|instead of)\b", text, re.I)):
        return None
    inputs = scenario.get("strategy_inputs") or {}
    try:
        total = Decimal(inputs["total_budget"])
        if not total.is_finite() or total <= 0 or total != total.to_integral_value():
            return None
        split = Decimal((scenario.get("scenario_results") or {}).get("equal_split_cap_aed") or 0)
    except (KeyError, InvalidOperation, TypeError, ValueError):
        return None
    per_unit = r"(?:per|each)[ -](?:unit|home|property|purchase|apartment|flat|studio|villa|townhouse)\b"
    reference = re.search(
        r"\b(?:my|our|that|this|the|same|within|revised|updated)\s+"
        r"(?:(?:revised|updated|new|current|total|overall|full|increased|reduced|same|purchase)\s+)*"
        rf"(?:(?P<each>{per_unit})\s+)?(?:budget|spending limit|price cap)\b", text, re.I)
    if not reference:
        return None
    if reference["each"] or re.match(rf"\s+(?:{per_unit}|for each\b)", text[reference.end():], re.I):
        if not split.is_finite() or not 0 < split < total or split != split.to_integral_value():
            return None
        return int(split)
    return int(total)


def bind_portfolio_search_budget(question, decision, scenario):
    """Keep the semantic cap and its typed filter consistent before search dispatch."""
    if (not scenario or scenario.get("kind") != "portfolio_split"
            or decision.get("requested_action") != "search" or decision.get("purpose") == "rental_home"
            or decision.get("subject") not in {None, "area", "unspecified"}
            or decision.get("buyer_context_hypothetical") or decision.get("budget_op") in {"clear", "adjust", "increase", "decrease"}):
        return decision
    edits = decision.get("constraints") or []
    caps = [e for e in edits if e.get("field") == "budget_aed"]
    if len(caps) > 1 or any(e.get("operation") not in {"set", "keep", "lt", "lte"} for e in caps):
        return decision
    cap = _portfolio_budget_reference(question, scenario)
    if cap is None:
        # A fresh browse without any price reference must not inherit an example's cap.
        from app.answers.intent_route import parse_budget_aed
        prior = {str((scenario.get("strategy_inputs") or {}).get("total_budget")),
                 str((scenario.get("scenario_results") or {}).get("equal_split_cap_aed"))}
        if (decision.get("task_relation") != "new" or decision.get("scope") == "continue"
                or not decision.get("budget_aed") or str(decision["budget_aed"]) not in prior
                or parse_budget_aed(question)
                or re.search(r"\b(?:budget|price|cap|amount|limit|same|previous|earlier)\b|\d[\d,]{4,}", question, re.I)):
            return decision
    filters = [e for e in edits if e.get("field") != "budget_aed"]
    if cap is not None:
        exclusive = re.search(r"\b(?:below|under|less than)\s+(?:[\w-]+\s+){0,4}(?:budget|price cap|spending limit)\b",
                              question, re.I)
        op = "lt" if exclusive or (caps and caps[0].get("operation") == "lt") else "lte"
        filters.append({"field": "budget_aed", "operation": op, "value": str(cap)})
    return {**decision, "budget_aed": cap, "constraints": filters}


def referenced_purchase_cap(question, memory):
    """Resolve an explicitly referenced purchase-price cap from the last user turn.

    Do not take a generated answer, a property median, or a random earlier amount
    as the buyer's budget. If several values could be the reference, clarify.
    """
    if not re.search(r'\b(?:below|under|less than|up to|at most|within)\s+(?:that|the same|this|previous)\s+(?:price|amount|budget|cap)\b',question or '',re.I):
        return False,None
    if cap := _portfolio_budget_reference(question, getattr(memory, "finance_scenario", None)):
        return True, cap
    prior=getattr(memory,'last_user_question',None) or ''
    from app.answers.semantic_contract import _parse
    # Preserve decimal points and thousands separators in source clauses.
    chunks=re.split(r'[.!?;](?!\d)|,(?!\d)|\b(?:and|but|instead)\b',prior,flags=re.I)
    values={_parse('purchase_price',c) for c in chunks}; values.discard(None)
    values={v for v in values if v.is_finite() and v>0 and v==v.to_integral_value()}
    return True,int(next(iter(values))) if len(values)==1 else None


def covered_by_verified_quote(requirement, request):
    """Match the verified request, allowing sentence-terminal punctuation only."""
    def norm(value):
        return ' '.join(str(value or '').casefold().split()).strip(' .!?;:।')
    a,b=norm(requirement),norm(request)
    return bool(a and b and f' {a} ' in f' {b} ')


def comparison_names(question, decision, detected, registered_aliases):
    """Retain exact mentioned catalog labels and grounded semantic targets.

    Known registered-sale aliases are not necessarily present in the project
    catalog's place list. Their existing mapping applies to sales only.
    """
    text = ' '.join(str(question or '').casefold().split())
    def mentioned(name):
        return isinstance(name,str) and bool(name.strip()) and bool(re.search(r'(?<!\w)'+re.escape(' '.join(name.casefold().split()))+r'(?!\w)',text))
    names=list(detected or [])
    for name in [decision.get('place'), *[item.get('name') for item in decision.get('entities') or [] if item.get('kind')=='area' and item.get('role') in {'target','replace'}], *registered_aliases]:
        if mentioned(name) and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    # A registered alias and its corresponding historical master are one cohort.
    found={str(n).casefold() for n in names}
    names=[n for n in names if not any(n.casefold()==master.casefold() and alias in found for alias,master in registered_aliases.items())]
    return names


def resolve_sales_comparison_area(name, resolve, registered_aliases):
    registered=registered_aliases.get(str(name).casefold())
    if registered:
        # This is the existing explicit sales-cohort mapping, not fuzzy matching.
        # Use the exact registered master in the same-filter sales query even
        # when the marketing label has no matching project catalog entry.
        return name, 'master'
    return resolve(name)


def comparison_date_decision(question, decision, state):
    """Use the same exact-period contract for aggregate comparisons and charts."""
    dates = date_scope(question, decision, state, carry=True)
    if not dates:
        return decision
    result = dict(decision, year=None, month=None, months=None)
    result['constraints'] = [item for item in decision.get('constraints') or []
                             if item.get('field') not in {'year','month','months','from_date','to_date'}]
    end = date.fromisoformat(dates['date_to']) - timedelta(days=1)
    result['constraints'].extend([
        {'field':'from_date','operation':'set','value':dates['date_from']},
        {'field':'to_date','operation':'set','value':end.isoformat()},
    ])
    return result
