import asyncio

from app.agent import tools


def test_every_tool_has_a_function_definition():
    for tool in tools.TOOLS.values():
        spec = tool.spec()
        assert spec["name"] and spec["description"] and spec["parameters"]["type"] == "object"


def test_public_search_needs_a_database_gap():
    result = asyncio.run(tools.run_tool("public_search", {"question": "x"}, {}))
    assert result["ok"] is False


def test_empty_database_result_opens_public_search(monkeypatch):
    async def empty(args, ctx):
        return {"ok": True, "empty": True}
    monkeypatch.setitem(tools.TOOLS, "search_projects", tools.Tool("search_projects", "d", {"type": "object"}, empty))
    ctx = {}
    asyncio.run(tools.run_tool("search_projects", {}, ctx))
    assert ctx["database_gap"] is True


def test_agents_are_five_star_with_brn_and_no_agency(monkeypatch):
    import app.retrieval.propai_catalog as catalog
    monkeypatch.setattr(catalog, "list_brokers", lambda *a, **k: [
        {"name_en": "A", "brn": "1", "card_rank": "Five Stars", "agency_name": "X LLC"},
        {"name_en": "B", "brn": "", "card_rank": "Five Stars", "agency_name": "Y"},
        {"name_en": "C", "brn": "3", "card_rank": "Three Stars", "agency_name": "Z"}])
    result = asyncio.run(tools.run_tool("find_agents", {"place": "Dubai Marina"}, {}))
    assert [a["name"] for a in result["agents"]] == ["A"]
    assert "agency" not in str(result["agents"]).lower()


def test_failure_is_returned_not_raised():
    result = asyncio.run(tools.run_tool("records_query", {"table": "nope"}, {}))
    assert result["ok"] is False and "error" in result


def test_shown_projects_keep_answer_order_even_with_ties():
    from app.agent.loop import _shown_projects
    ctx = {"shown_candidates": [{"name": "Joy", "key": "A_JOY"}, {"name": "Anya", "key": "A_ANYA"},
                                {"name": "Joy", "key": "A_JOY"}, {"name": "May", "key": "A_MAY"}],
           "card_rows": {"sobha one": {"name": "Sobha One", "key": "S_ONE"}}}
    # cards come from any tool (search or details), in the answer's order, one per project
    assert [r["name"] for r in _shown_projects("Anya then Joy, then Sobha One", ctx)] == ["Anya", "Joy", "Sobha One"]


def test_answer_number_check():
    from app.agent.loop import unsupported_numbers
    ctx = {"seen_numbers": {1485000.0, 8.08, 120000.0}, "question": "under 1.5M"}
    assert unsupported_numbers("AED 1,485,000 (1.49M), yield 8.1%, rent AED 120K, 2 bedrooms, 2026", ctx) == []
    assert unsupported_numbers("AED 1,700,000", ctx) == ["1,700,000"]


def test_self_corrections_are_rewritten():
    from app.agent.loop import rule_problems
    assert rule_problems("Anya was lower at AED 2,870,000? No—higher than Joy")
    assert rule_problems("Joy is the cheapest.") == []


def test_aed_amounts_are_whole_with_commas():
    from app.agent.loop import format_aed
    assert format_aed("AED 848888.5 and AED 1,500,000 and 3134342.9 درهم, 2026, 7.5%") == \
        "AED 848,889 and AED 1,500,000 and 3,134,343 درهم, 2026, 7.5%"
    assert format_aed("AED 58.8 rent per sq ft / AED 650.3 price per sq ft") == \
        "AED 58.8 rent per sq ft / AED 650.3 price per sq ft"


def test_search_flags_unusual_yield_and_limited_sales():
    from app.agent.tools import _flags
    assert any("unusual yield" in f for f in _flags({"gross_yield_pct": 1.9, "sales_count": 197}))
    assert any("limited data" in f for f in _flags({"gross_yield_pct": 6.0, "sales_count": 4}))
    assert _flags({"gross_yield_pct": 6.0, "sales_count": 40}) == []


def test_numbers_from_earlier_messages_and_amount_units_are_known():
    from app.agent.loop import rule_problems, unsupported_numbers
    ctx = {"seen_numbers": set(), "question": "off-plan within AED 1.8M", "earlier_user_text": "ok my budget is 2M"}
    assert unsupported_numbers("Within AED 1,800,000 and your AED 2M budget", ctx) == []
    assert rule_problems("below the required 8? **It does meet the threshold**")
    assert rule_problems("So the corrected shortlist is:")


def test_negative_wording_is_flagged_and_unverified_numbers_removed_not_fallback():
    from app.agent.loop import remove_unverified, rule_problems
    assert rule_problems("Unfortunately, our records do not confirm that.")
    assert not rule_problems("The closest match in DLD records is Damac Hills 2. Not financial advice.")
    text = "Median is AED 2,000,000. Growth was 37%.\n| A | 37% | 5 |"
    out = remove_unverified(text, ["37%"])
    assert "37%" not in out and "Median is AED 2,000,000." in out and "| A | \u2014 | 5 |" in out


def test_cards_match_names_whatever_the_dash_style():
    from app.agent.loop import _shown_projects
    ctx = {"card_rows": {"creek beach - surf": {"name": "Creek Beach - Surf", "key": "DCH_SURF"}}}
    assert [r["key"] for r in _shown_projects("**Creek Beach – Surf** is completed", ctx)] == ["DCH_SURF"]


def test_aed_shorthand_amounts_are_left_as_written():
    from app.agent.loop import format_aed
    assert format_aed("AED 3.3M offer vs AED 3.1 million and AED 450K; AED 2302753.4") == \
        "AED 3.3M offer vs AED 3.1 million and AED 450K; AED 2,302,753"


def test_project_asked_by_name_gets_its_card_even_if_answer_renames_it():
    from app.agent.loop import _shown_projects
    ctx = {"detail_cards": [{"name": "Creek Beach - Surf", "key": "DCH_SURF"}]}
    assert [r["key"] for r in _shown_projects("Surf at Creek Beach has two-bedroom plans", ctx)] == ["DCH_SURF"]


def test_one_card_per_property_and_per_community_in_area_answers():
    from app.agent.loop import _shown_projects

    rows = {
        "marina pinnacle": {"name": "Marina Pinnacle", "key": "K1", "community": "Dubai Marina"},
        "marina pinnacle tower": {"name": "MARINA PINNACLE", "key": "K1b", "community": "Dubai Marina"},
        "horizon tower": {"name": "Horizon Tower", "key": "K2", "community": "Dubai Marina"},
        "regent court": {"name": "Regent Court", "key": "K3", "community": "JVC"},
    }
    answer = "Marina Pinnacle leads, then Horizon Tower; in JVC, Regent Court."
    projects = _shown_projects(answer, {"card_rows": rows, "tools_used": {"search_projects"}})
    assert [p["key"] for p in projects] == ["K1", "K2", "K3"]  # same property once, every project kept
    areas = _shown_projects(answer, {"card_rows": rows, "tools_used": {"area_ranking", "records_query"}})
    assert [p["key"] for p in areas] == ["K1", "K3"]  # one card per community


def test_wrong_yield_division_and_demand_from_counts_are_rewritten():
    from app.agent.loop import evidence_problems

    ctx = {"yield_rows": [{"typical_price": 723000, "typical_annual_rent": 63000, "gross_yield_pct": 9.16,
                           "rent_per_sqft": 63.0, "price_per_sqft": 688.0}]}
    problems = evidence_problems("Gross yield is 8.71% from AED 63,000 rent and AED 723,000 price.", ctx)
    assert problems and "9.16" in problems[0]
    assert evidence_problems("Gross yield is 9.16% from 63.0 rent per sq ft and 688.0 price per sq ft.", ctx) == []
    assert evidence_problems("Gross yield is 9.16% from AED 63/sq ft and AED 688/sq ft.", ctx)
    from app.agent.loop import pin_yield_basis
    pinned = pin_yield_basis("Gross yield is 9.16% from AED 63 / AED 688.", ctx)
    assert "63.0" in pinned and "688.0" in pinned
    assert "AED 63 /" not in pinned
    assert evidence_problems("Strong demand is clear from 400 rent contracts.", {})
    assert evidence_problems("Strong demand is clear from 400 rent contracts.", {"contract_types_split": True}) == []
    net_ctx = {"question": "What is my net rental yield?",
               "calculations": [{"operation": "yield", "net_yield_pct": 6.14}]}
    assert evidence_problems("Net rental yield is 7.29%.", net_ctx)
    assert evidence_problems("Net rental yield is 6.14% after vacancy and costs.", net_ctx) == []
    price_ctx = {"question": "What maximum price should I pay?",
                 "calculations": [{"operation": "max_price", "max_price_aed": 375000}]}
    assert evidence_problems("The maximum price is 8% of the annual rental income.", price_ctx)
    assert evidence_problems("The maximum price is AED 375,000.", price_ctx) == []
    user_ctx = {"question": "The median sale price is AED 735,000 and the median rent is AED 105,000."}
    assert evidence_problems("The retrieved median sale price is AED 730,050.", user_ctx)
    assert evidence_problems("Your AED 735,000 and AED 105,000 imply 14.29%. Records show AED 730,050.", user_ctx) == []


def test_fresh_handover_prefers_latest_estimate_and_actual_completion():
    from app.agent.tools import fresh_handover

    assert fresh_handover("Under construction", None, "2027-09-30", "2025-06-30") == \
        ("2027-09-30", "latest DLD estimated completion")
    assert fresh_handover("Under construction", None, "", "2027-01-31") == \
        ("2027-01-31", "planned completion (no newer estimate)")
    assert fresh_handover("Completed", "2023-03-07", "2022-12-01", "2021-12-31") == ("2023-03-07", "completed on")
    assert fresh_handover(None, None, None, None) == (None, None)


def test_only_projects_with_complete_current_details_are_recommended(monkeypatch):
    import app.agent.tools as tools
    import datetime as dt

    monkeypatch.setattr(tools, "_today", lambda: dt.date(2026, 12, 24))
    full = {"developer_name": "Emaar", "handover_time": "2027-09-30", "price": 1500000, "sales_count": 20,
            "project_status": "Under construction"}
    assert tools._missing_details(full, "off-plan") == []
    assert "handover date out of date" in tools._missing_details({**full, "handover_time": "2025-01-31"}, "off-plan")
    assert "developer" in tools._missing_details({**full, "developer_name": None}, "off-plan")
    ready = {**full, "project_status": "Completed", "handover_time": "2020-01-01", "rent_contracts": 3}
    assert any("rents" in m for m in tools._missing_details(ready, "ready"))
    assert tools._missing_details({**ready, "rent_contracts": 20, "gross_yield_pct": 6.1}, "ready") == []


def test_any_status_judges_each_project_by_its_own_status(monkeypatch):
    import app.agent.tools as tools
    import datetime as dt

    monkeypatch.setattr(tools, "_today", lambda: dt.date(2026, 12, 24))
    offplan = {"developer_name": "Emaar", "handover_time": "2027-09-30", "price": 1500000, "sales_count": 20,
               "project_status": "Under construction"}
    ready = {**offplan, "project_status": "Completed", "handover_time": "2020-01-01"}
    assert tools._missing_details(offplan, "any") == []  # off-plan needs no rents
    assert tools._missing_details(ready, "any")  # ready needs rents and a yield
    assert tools._missing_details({**ready, "rent_contracts": 12, "gross_yield_pct": 6.5}, "any") == []


def test_agent_answers_from_what_it_found_when_time_runs_out_never_the_old_pipeline(monkeypatch):
    import asyncio
    from types import SimpleNamespace as NS
    import app.agent.loop as loop

    def reply(content=None, calls=None):
        return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])

    calls = {"n": 0}

    async def fake_chat(llm, messages, tools=True):
        calls["n"] += 1
        if calls["n"] == 1:  # first round asks for a tool
            return reply(calls=[NS(id="c1", function=NS(name="records_query", arguments="{}"))])
        if tools:  # the next round never comes back in time
            raise TimeoutError
        return reply("**Median rent: AED 85,500.**")  # closing answer, no tools

    async def fake_tool(name, args, ctx):
        ctx.setdefault("seen_numbers", set()).add(85500)
        return {"ok": True, "median_rent_aed": 85500}

    monkeypatch.setattr(loop, "_chat", fake_chat)
    monkeypatch.setattr(loop, "run_tool", fake_tool)
    monkeypatch.setattr(loop, "unsupported_numbers", lambda answer, ctx: [])
    memory = NS(turns=[], turn_total=0)
    done = asyncio.run(loop.run_agent("1-bed rent in Dubai Marina?", memory, object()))
    assert done and "85,500" in done["answer"]

    async def always_fails(llm, messages, tools=True):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(loop, "_chat", always_fails)
    done = asyncio.run(loop.run_agent("1-bed rent in Dubai Marina?", memory, object()))
    assert done and done["answer"].startswith(loop.WAIT_REPLY)


def test_communities_the_answer_names_get_cards_projects_and_dubai_do_not(monkeypatch):
    import app.agent.loop as loop
    import app.answers.area_comparison as area_comparison
    import app.retrieval.propai_catalog as catalog

    canonical = {"jvc": "Jumeirah Village Circle", "dubai marina": "Dubai Marina", "marina gate": "Marina Gate 1",
                 "dubai": "Dubai", "business bay": "Business Bay", "jumeirah lakes towers": "Jumeirah Lakes Towers"}
    official = {"Jumeirah Village Circle": "AL BARSHA SOUTH FOURTH", "Dubai Marina": "MARSA DUBAI",
                "Business Bay": "BUSINESS BAY", "Jumeirah Lakes Towers": "AL THANYAH FIFTH"}
    monkeypatch.setattr(catalog, "resolve_dubai_place", lambda t: canonical.get(t.casefold()))
    monkeypatch.setattr(area_comparison, "official_area", lambda n: official.get(n))
    ctx = {"place_names": ["Dubai Marina", "JVC", "Marina Gate", "Dubai", "Business Bay", "Jumeirah Lakes Towers"]}
    answer = "**JVC rents are lower than Dubai Marina and JLT.** Marina Gate leads in Dubai."
    cards = loop._shown_communities(answer, ctx, projects=[])
    # answer order; short forms count; projects, "Dubai" and places not named get no card
    assert [c["name"] for c in cards] == ["Jumeirah Village Circle", "Dubai Marina", "Jumeirah Lakes Towers"]
    assert cards[1]["official_area"] == "MARSA DUBAI"


def test_a_named_project_cluster_shows_its_projects_cards(monkeypatch):
    import app.agent.loop as loop
    import app.answers.area_comparison as area_comparison
    import app.retrieval.propai_catalog as catalog

    rows = [{"name": "Creek Beach - Breeze", "key": "B"}, {"name": "Creek Beach - Surf", "key": "S"},
            {"name": "Creek Beachfront Villas", "key": "X"}]
    monkeypatch.setattr(area_comparison, "official_area", lambda n: None)
    monkeypatch.setattr(catalog, "agent_projects", lambda args, limit: (rows, len(rows)))
    cards = loop._shown_projects("**Creek Beach offers a walkable lifestyle.**", {"place_names": ["Creek Beach"]})
    assert [c["key"] for c in cards] == ["B", "S"] and all("_at" not in c for c in cards)


def test_a_community_named_as_a_records_filter_counts_as_a_place():
    import app.agent.tools as tools

    ctx = {}
    tools._note_places(ctx, {"places": [], "filters": [
        {"field": "community", "op": "in", "value": "Dubai Hills Estate, Arabian Ranches"},
        {"field": "community", "op": "ne", "value": "JVC"}, {"field": "bedrooms", "op": "eq", "value": "4"}]}, {})
    assert ctx["place_names"] == ["Dubai Hills Estate", "Arabian Ranches"]
