"""A requested average (arithmetic mean) reaches every records lookup and the answer."""
import asyncio
import datetime as dt
from types import SimpleNamespace as NS

import pytest

import app.agent.averages as averages
import app.agent.loop as loop
import app.agent.tools as tools
import app.database.postgres as pg
import app.retrieval.dld_query as engine

ASK = ("For France Cluster in International City, give me the total number of property sales, median sale price, "
       "average sale price and median price per square foot, broken down by studio, one-bedroom and two-bedroom "
       "properties. Also give me the overall figures and explain whether the overall median can be calculated from "
       "the bedroom-level medians.")


@pytest.mark.parametrize("question, expected", [
    (ASK, ("value",)),
    ("median and average rent in JVC", ("value",)),
    ("Compare avg vs median price per sq ft in Dubai Marina", ("psf",)),
    ("average and median price per square foot in JVC", ("psf",)),
    ("What is the mean sale price in Business Bay?", ("value",)),
    ("Can you give me the mean for JVC rents?", ("value",)),
    ("arithmetic average of apartment prices in Arjan", ("value",)),
    ("average price in JVC, not the median", ("value",)),
    ("median and average size of villas in Arabian Ranches", ("size",)),
    ("JVC में औसत और माध्यिका कीमत", ("value",)),
    ("What is the average price in JVC?", ()),
    ("What is the median price in JVC?", ()),
    ("What do you mean by median price?", ()),
    ("What does the median price mean for me?", ()),
    ("What does median price mean, and is it useful?", ()),
    ("Can the overall median be calculated as the average of the bedroom medians?", ()),
    ("median price and average yield in JVC", ()),
    ("Is the median in JVC above average?", ()),
])
def test_when_an_average_is_the_mean(question, expected):
    assert averages.requested(question) == expected


def test_follow_ups_keep_the_request():
    assert averages.requested("and the average?", "median price in JVC") == ("value",)
    assert averages.requested("what about Arjan?", "median and average price in JVC") == ("value",)
    assert averages.requested("best schools in Arjan", "median and average price in JVC") == ()


def _fake_engine(monkeypatch, data):
    """data(groups) -> list of (group values, count, median, avg)."""
    seen = []

    def compile_spec(spec, today, cap=25):
        seen.append(spec)
        return spec, ()

    def fetch(spec, params=()):
        out = []
        for keys, count, median, mean in data(spec.get("group_by") or []):
            row = dict(keys)
            for i, m in enumerate(spec.get("metrics") or [{"fn": "count", "field": "none"}], 1):
                row[f"metric_{i}_{m['fn']}_{m['field']}"] = {"count": count, "avg": mean}.get(m["fn"], median)
            out.append(row)
        return out

    monkeypatch.setattr(engine, "compile_spec", compile_spec)
    monkeypatch.setattr(engine, "describe", lambda spec, today: "last 12 months")
    monkeypatch.setattr(engine, "_with_other_table", lambda spec, today, rows, sql: (rows, sql))
    monkeypatch.setattr(engine, "fetch", fetch)
    monkeypatch.setattr(pg, "fetch", fetch)
    return seen


def _homes(groups):
    if "bedrooms" in groups:
        return [({"bedrooms": 0}, 1856, 250000.0, 266429.5), ({"bedrooms": 1}, 1562, 355000.0, 375183.6)]
    return [({g: "X" for g in groups}, 3418, 320000.0, 316129.3)]


def _query(ctx, **spec):
    return asyncio.run(tools.run_tool("records_query", {"table": "sales", "places": [], **spec}, ctx))


BLANK = """**3,418 sales.**

| Bedrooms | Sales | Median sale price | Average sale price |
|---|---|---|---|
| Studio | 1,856 | AED 250,000 | — |
| 1-bedroom | 1,562 | AED 355,000 | — |
| 2-bedroom | 0 | — | — |
| Overall | 3,418 | AED 320,000 | — |
"""


def test_an_aggregate_without_avg_gets_it_and_blank_cells_are_filled(monkeypatch):
    seen = _fake_engine(monkeypatch, _homes)
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    ctx = {"question": ASK}
    out = _query(ctx, mode="aggregate", group_by=["bedrooms"],
                 metrics=[{"fn": "count", "field": "none"}, {"fn": "median", "field": "price"}])
    assert seen[0]["metrics"][2] == {"fn": "avg", "field": "price"}
    assert out["overall"][0]["metric_3_avg_price"] == 316129.3
    assert any("266,430" in p for p in loop.evidence_problems(BLANK, ctx))
    filled = averages.fill(BLANK, ctx)
    assert "| Studio | 1,856 | AED 250,000 | AED 266,430 |" in filled
    assert "| Overall | 3,418 | AED 320,000 | AED 316,129 |" in filled
    assert "| 2-bedroom | 0 | — | — |" in filled
    assert loop.evidence_problems(filled, ctx) == []


def test_a_plain_average_question_is_left_alone(monkeypatch):
    seen = _fake_engine(monkeypatch, _homes)
    ctx = {"question": "average price in Dubai"}
    _query(ctx, mode="aggregate", metrics=[{"fn": "median", "field": "price"}])
    assert seen[0]["metrics"] == [{"fn": "median", "field": "price"}]
    assert loop.evidence_problems("Median AED 320,000.", ctx) == []


def test_a_report_carries_averages(monkeypatch):
    import app.listings.tools as listings

    _fake_engine(monkeypatch, _homes)
    monkeypatch.setattr(listings, "latest_sale_date", lambda: "2026-12-28")
    ctx = {"question": ASK}
    out = _query(ctx, mode="report")
    assert out["averages"]["overall"][0]["metric_5_avg_price"] == 316129
    assert out["sections"]["by_bedrooms"][0]["metric_4_avg_price"] == 266430
    assert out["market_summary"]["overall"][0]["average_price"] == 316129.3
    assert len(averages.missing(BLANK, ctx)) == 3


@pytest.mark.parametrize("filters", [[], [{"field": "bedrooms", "op": "in", "value": "0,1"}]])
def test_a_list_of_sales_carries_averages(monkeypatch, filters):
    _fake_engine(monkeypatch, _homes)
    ctx = {"question": "median and average sale price"}
    out = _query(ctx, mode="rows", filters=filters)
    assert out["ok"] and ctx["mean_rows"]
    assert "AED 316,129" in averages.fill("The median is AED 320,000.", ctx)


def test_rounded_and_equal_averages():
    ctx = {"question": "median and mean price"}
    averages.record(ctx, 1, [{"metric_1_median_price": 1400000, "metric_2_avg_price": 1487321.4}], ["price"],
                    scope="s", place="JVC", overall=True)
    assert averages.missing("Median AED 1.4M, average AED 1.49M.", ctx) == []
    assert averages.missing("Median AED 1,400,000.", ctx)
    assert averages.missing("Did you mean JVT?", ctx) == []
    same = {"question": "median and mean price"}
    averages.record(same, 1, [{"metric_1_median_price": 500000, "metric_2_avg_price": 500000}], ["price"],
                    scope="s", place="JVC")
    assert averages.missing("Median AED 500,000.", same)
    assert averages.missing("Median and average are both AED 500,000.", same) == []


def test_the_agent_never_returns_the_blank_column(monkeypatch):
    _fake_engine(monkeypatch, _homes)
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    monkeypatch.setattr(loop, "_shown_projects", lambda *a: [])
    monkeypatch.setattr(loop, "_shown_communities", lambda *a: [])
    systems = []

    async def chat(llm, messages, tools=True):
        systems.append(messages[0]["content"])
        calls = None
        if len(systems) == 1:
            calls = [NS(id="c1", function=NS(name="records_query", arguments=(
                '{"table": "sales", "mode": "aggregate", "group_by": ["bedrooms"], '
                '"metrics": [{"fn": "count", "field": "none"}, {"fn": "median", "field": "price"}]}')))]
        return NS(choices=[NS(message=NS(content=None if calls else BLANK, tool_calls=calls))])

    monkeypatch.setattr(loop, "_chat", chat)
    done = asyncio.run(loop.run_agent(ASK, NS(turns=[], turn_total=0), object(), today=dt.date(2026, 12, 30)))
    assert "arithmetic mean of price" in systems[0]
    assert "AED 375,184" in done["answer"]


# --- bedroom reconciliation ---------------------------------------------------------------------------------

COUNT = [{"fn": "count", "field": "none"}]


def test_an_empty_bedroom_group_is_zero_and_keeps_the_earlier_check(monkeypatch):
    _fake_engine(monkeypatch, lambda g: [({"bedrooms": 0}, 40, 0, 0), ({"bedrooms": None}, 30, 0, 0)] if g
                 else [({}, 70, 0, 0)])
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    ctx = {"question": "sales by bedrooms"}
    _query(ctx, mode="aggregate", group_by=["bedrooms"], metrics=COUNT)
    _fake_engine(monkeypatch, lambda g: [] if g else [({}, 0, None, None)])
    out = _query(ctx, mode="aggregate", group_by=["bedrooms"], metrics=COUNT,
                 filters=[{"field": "bedrooms", "op": "eq", "value": "2"}])
    assert out["bedroom_reconciliation"]["grouped_count"] == 0
    assert out["bedroom_reconciliation"]["counts_match"] is True
    assert ctx["bedroom_reconciliation"]["overall_count"] == 70
    assert loop.evidence_problems("70 sales: 40 studios.", ctx)
    assert loop.evidence_problems("70 sales: 40 studios and 30 with bedrooms not recorded.", ctx) == []
    assert loop.evidence_problems("Studios are the busiest segment.", ctx) == []


def test_a_breakdown_without_a_count_gets_one(monkeypatch):
    _fake_engine(monkeypatch, _homes)
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    ctx = {"question": "median by bedrooms"}
    out = _query(ctx, mode="aggregate", group_by=["bedrooms"], metrics=[{"fn": "median", "field": "price"}])
    assert out["bedroom_reconciliation"]["counts_match"] is True


def test_a_cut_off_breakdown_is_not_a_mismatch():
    rows = [{"project": str(i), "bedrooms": 1, "metric_1_count_none": 5} for i in range(3)]
    recon = tools._reconcile_bedrooms({"limit": 3}, rows, [{"metric_1_count_none": 100}], rows)
    assert recon["counts_match"] is None


def test_shops_have_no_unknown_bedrooms(monkeypatch):
    _fake_engine(monkeypatch, lambda g: [({"bedrooms": None, "property_type": "Shop"}, 40, 0, 0),
                                         ({"bedrooms": 1, "property_type": "Apartment"}, 60, 0, 0)] if g
                 else [({}, 100, 0, 0)])
    monkeypatch.setattr(tools, "_summary_task", lambda *a, **k: None)
    ctx = {"question": "Compare 1-bed apartments and shops"}
    out = _query(ctx, mode="aggregate", group_by=["bedrooms"], metrics=COUNT)
    assert out["rows"][0]["bedrooms"] == "not applicable"
    assert loop.evidence_problems("100 sales: 40 shops and 60 one-bed apartments.", ctx) == []
