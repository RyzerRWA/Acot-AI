"""Run and grade the existing contextual router without retrieval or answer generation."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ACTIONS = {
    "search": "browse", "project_count": "count", "sales_count": "count",
    "sales_list": "get_records", "registered_rents": "get_records",
    "sales_stat": "measure", "rent_stat": "measure", "area_rank": "measure",
    "area_market": "describe", "project_detail": "describe", "attribute": "describe",
    "document_lookup": "get_documents", "guidance": "explain", "local_amenity": "explain",
    "market_evidence": "evaluate_evidence", "all_in_search": "browse",
    "brief_create": "modify_memory", "brief_update": "modify_memory", "acknowledge": "modify_memory",
    "recall": "recall", "brief_review": "recall", "brief_check": "evaluate_fit",
    "brief_draft": "draft", "calculate": "calculate", "area_comparison": "compare",
    "project_comparison": "compare", "clarify": "clarify",
}
ROUTES = {
    "project_browse": "search", "area_sales": "sales_list", "market_evidence": "market_evidence",
    "buyer_calculation": "calculate", "conversation_recall": "recall", "buyer_statement": "acknowledge",
    "brief_new": "brief_create", "brief_edit": "brief_update", "brief_read": "brief_review",
}
METRIC_GROUPS = (
    {"stock_share", "occupancy_rate", "vacancy_rate", "vacancy", "occupancy"},
    {"time_on_market", "days_on_market", "listing_duration"},
    {"sale_count", "sales_count", "sales_volume", "transaction_count"},
    {"median_sale_price", "median_recorded_sale_price", "recorded_sale_price_median"},
    {"registered_rent", "registered_rents", "recorded_rent", "achieved_rent", "registered_lease_amount",
     "median_achieved_rent", "median_registered_rent"},
    {"handover", "handover_date", "completion_date", "handover_status"},
    {"unit_availability", "vacant_possession", "availability", "live_availability"},
    {"asking_inventory", "asking_rent", "advertised_rent", "asking_vs_achieved_rent"},
    {"service_charge", "service_charges"},
    {"source_verification", "source_authentication"},
)


def normal(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().replace("_", " ").replace("-", " ").split())


def constraint_value(field, value):
    if field in {"budget_aed", "personal_budget_aed"}:
        text = normal(value).replace("aed", "").replace(",", "").strip()
        if text.isdecimal():
            return text
    return normal(value)


def constraint_row(field, value, operation):
    return field, "" if operation == "clear" else constraint_value(field, value), operation


def input_memory(case):
    state = case["context"].get("state") or {}
    return SimpleNamespace(
        turns=case["context"].get("turns") or [],
        buyer_brief=case["context"].get("brief"),
        active_candidates=case["context"].get("cards", []),
        get_dialogue_state=lambda: dict(state),
    )


def accepts_metric(expected, actual):
    if normal(expected) == normal(actual):
        return True
    return any(normal(expected) in group and normal(actual) in group
               for group in ({normal(value) for value in values} for values in METRIC_GROUPS))


def compare(case, decision):
    expected = case["expected"]
    decision = decision or {}
    route = decision.get("route")
    action = decision.get("requested_action") or ROUTES.get(route, route)
    actions = set(decision.get("secondary_actions") or []) | {action}
    entities = {(x.get("kind"), normal(x.get("name")), x.get("role")) for x in decision.get("entities") or []}
    constraints = {constraint_row(x.get("field"), x.get("value"), x.get("operation"))
                   for x in decision.get("constraints") or []}
    sources = set(decision.get("evidence_sources") or [])
    groups = expected.get("entity_groups", [])
    target_allowlist = {(kind, normal(name), role) for kind, names, role in groups for name in names}
    relevant_kinds = {kind for kind, _, _ in groups}
    expected_constraints = {constraint_row(*row) for row in expected["constraints"]}
    expected_changes = {constraint_row(*row) for row in expected["state_changes"]}
    actual_metric = decision.get("requested_metric")
    if normal(actual_metric) in {"sale price", "recorded sale price"} and decision.get("stat") == "median":
        actual_metric = "median_sale_price"
    wanted_sources = set(expected["sources"])
    allowed_sources = wanted_sources | set(expected.get("optional_sources", []))
    optional_actions = set(expected.get("optional_secondary", []))
    fields = {
        "intent": ACTIONS.get(action, action) in expected["intents"],
        "action": action in expected["actions"] and set(expected["secondary_actions"]) <= actions
                  and actions <= set(expected["actions"]) | set(expected["secondary_actions"]) | optional_actions,
        "entities": all(any((kind, normal(value), role) in entities for value in values) for kind, values, role in groups)
                    and all(entity in target_allowlist for entity in entities if entity[0] in relevant_kinds
                            and entity[2] in {"target", "exclude", "replace"}),
        "constraints": expected_constraints <= constraints and not any(
            field == actual_field and op == actual_op and value != actual_value
            for field, value, op in expected_constraints if field not in {"feature", "area", "property_type", "developer", "project"}
            for actual_field, actual_value, actual_op in constraints
        ) and not ("task_switch" in case["tags"] and any(
            row[2] == "keep" and row not in expected_constraints for row in constraints
        )),
        "metric": accepts_metric(expected["metric"], actual_metric),
        "source": wanted_sources <= sources <= allowed_sources,
        "relation": decision.get("task_relation") in expected["relations"],
        "state_changes": expected_changes <= constraints and not any(
            row[2] in {"increase", "decrease", "remove", "clear"} and row not in expected_changes for row in constraints
        ),
        "clarification": bool(decision.get("clarify_ask")) == expected["clarify"]
                         and (not expected["clarify"] or action == "clarify"),
        "recall": set(expected["recall_fields"]) <= set(decision.get("recall_fields") or []),
    }
    return {key: bool(decision) and passed for key, passed in fields.items()}


def summarize(rows):
    metrics = {}
    for field in rows[0]["checks"]:
        subset = [r for r in rows if r["relevant"][field]]
        metrics[field] = {"passed": sum(r["checks"][field] for r in subset), "total": len(subset)}
    cohorts = {}
    for label in sorted({tag for row in rows for tag in row["tags"]}):
        subset = [row for row in rows if label in row["tags"]]
        cohorts[label] = {
            "passed": sum(all(row["checks"].values()) for row in subset), "total": len(subset),
            **{key: sum(row["checks"][key] for row in subset) for key in ("action", "relation", "recall", "state_changes")},
        }
    return {"cases": len(rows), "fully_correct": sum(all(row["checks"].values()) for row in rows),
            "resolved": sum(bool(row.get("decision")) for row in rows),
            "metrics": metrics, "cohorts": cohorts,
            "failures": dict(Counter(field for row in rows for field, passed in row["checks"].items() if not passed))}


def load_cases(file):
    cases = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len({case["id"] for case in cases}) == len(cases)
    return cases


def rescore(cases, source):
    expected = {case["id"]: case for case in cases}
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["checks"] = compare(expected[row["id"]], row["decision"])
        rows.append(row)
    if {row["id"] for row in rows} != set(expected):
        raise ValueError("Captured rows do not match the selected dataset.")
    return rows


async def capture(cases, file, workers):
    from app.answers.turn_resolve import resolve_contextual_turn
    from app.llm.client import OpenAIClient
    from app.subscription import token_usage as accounting
    from evals.semantic_trace_app import langfuse

    model = OpenAIClient()
    gate = asyncio.Semaphore(workers)
    with file.open("x", encoding="utf-8") as output:
        async def process(case):
            async with gate:
                started = perf_counter()
                accounting.reset_tokens()
                context = input_memory(case)
                with langfuse.start_as_current_observation(name="Router question understanding", as_type="span",
                                                           metadata={"case": case["id"]}) as observation:
                    decision = await resolve_contextual_turn(case["question"], context, model.generate)
                    checks = compare(case, decision)
                    observation.update(metadata={"case": case["id"], "action": (decision or {}).get("requested_action"),
                                                 "validated_fields": sum(checks.values())})
                expected = case["expected"]
                relevant = dict.fromkeys(checks, True)
                relevant.update(entities=bool(expected.get("entity_groups")), constraints=bool(expected["constraints"]),
                                metric=expected["metric"] is not None,
                                state_changes=bool(expected["state_changes"]),
                                recall=bool(expected["recall_fields"]))
                row = dict(id=case["id"], tags=case["tags"], checks=checks, relevant=relevant, decision=decision,
                           elapsed_ms=round((perf_counter() - started) * 1_000),
                           tokens=accounting.get_tokens())
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                return row

        rows = await asyncio.gather(*(process(case) for case in cases))
    langfuse.flush()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--from-capture", type=Path, help="Regrade recorded structured decisions without a model call.")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    os.environ["ACOT_EVAL_TRACE_FILE"] = str(options.output.resolve() / "langfuse-spans.jsonl")
    os.environ.setdefault("ACOT_EVAL_PACKAGES", str(ROOT.parent / "outputs/acot-eval-tools/python/Lib/site-packages"))
    expected = load_cases(options.cases)
    destination = options.output / "understanding.jsonl"
    if options.from_capture:
        rows = rescore(expected, options.from_capture)
        with destination.open("x", encoding="utf-8") as output:
            output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    else:
        rows = asyncio.run(capture(expected, destination, options.workers))
    result = summarize(rows)
    (options.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
