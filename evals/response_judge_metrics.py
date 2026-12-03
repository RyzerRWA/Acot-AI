"""Compare independently audited answers using local Langfuse and SSE replay data."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median, quantiles
import sys


_METADATA = "langfuse.observation.metadata."
_USAGE = "langfuse.observation.usage_details"
_GOOD = {"pass", "valid_limitation"}


def read_rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def distributions(values):
    return {"p50": round(median(values), 2), "p95": round(quantiles(values, n=100, method="inclusive")[94], 2)}


def model_stage(ancestors):
    stages = (
        ("review", "judge"), ("regenerate", "answer repair"),
        ("english_search_question", "translation"), ("hindi_answer", "translation"),
        ("resolve_contextual_turn", "contextual router"), ("resolve_turn", "delegated router"),
        ("resolve_followup", "follow-up router"), ("rewrite_question", "query rewrite"),
        ("_try_agent_turn", "listings agent"), ("build_ai_summary", "display summary"),
        ("generate_answer", "answer generation"), ("stream_answer", "answer generation"),
        ("advice_answer", "guidance"),
    )
    return next((label for name, label in stages if name in ancestors), "other")


def measures(directory):
    responses = {row["id"]: row for row in read_rows(directory / "responses.jsonl")}
    spans = read_rows(directory / "langfuse-spans.jsonl")
    nodes = {row["id"]: row for row in spans}
    roots = {row["trace"]: row["attributes"] for row in spans if row["name"] == "ACOT streaming question"}
    calls_by_case = Counter({case: 0 for case in responses})
    stages = defaultdict(Counter)
    for span in spans:
        if span["name"] != "model_call":
            continue
        root = roots.get(span["trace"], {})
        case = root.get(_METADATA + "case")
        if case not in responses:
            continue
        ancestors = []
        parent = nodes.get(span["parent"])
        while parent is not None:
            ancestors.append(parent["name"])
            parent = nodes.get(parent["parent"])
        counts = stages[model_stage(ancestors)]
        usage = json.loads(span["attributes"].get(_USAGE, "{}"))
        counts.update(usage)
        counts.update(calls=1, missing_usage=0 if usage else 1)
        calls_by_case[case] += 1
    count = len(responses)
    tokens = sum(row["chat_tokens"] or 0 for row in responses.values())
    web_calls = sum("POST https://api.openai.com/v1/responses " in line
                    for line in (directory / "api.log").read_text(encoding="utf-8", errors="replace").splitlines())
    first = [float(root[_METADATA + "first_delta_ms"]) / 1000 for root in roots.values()
             if root.get(_METADATA + "first_delta_ms") not in {None, "None", "null"}]
    return {
        "turns": count,
        "http_errors": sum(bool(row["error"]) for row in responses.values()),
        "chat_tokens": tokens,
        "chat_tokens_per_turn": round(tokens / count, 2),
        "traced_model_calls": sum(calls_by_case.values()),
        "traced_calls_per_turn": round(sum(calls_by_case.values()) / count, 2),
        "responses_api_calls_in_log": web_calls,
        "observed_model_calls_per_turn": round((sum(calls_by_case.values()) + web_calls) / count, 2),
        "calls_by_case": dict(calls_by_case),
        "model_usage_by_stage": {stage: dict(data) for stage, data in sorted(stages.items())},
        "first_delta_seconds": distributions(first),
        "completion_seconds": distributions([row["elapsed_seconds"] for row in responses.values()]),
        "exact_duplicate_groups": json.loads((directory / "stream-summary.json").read_text())["identical_reply_groups"],
    }


def judge_metrics(directory, review, final_labels):
    passes, repairs, filtered = [], [], []
    by_case = defaultdict(list)
    for attempt in read_rows(directory / "judged-candidates.jsonl"):
        by_case[attempt["case"]].append(attempt)
    summary = {
        "incorrect_or_incomplete_initial_detected": [],
        "incorrect_initial_detected": [],
        "wrong_initial_repaired": repairs,
        "wrong_initial_withheld": filtered,
        "false_accept_initial": [],
        "false_accept_delivered": [],
        "false_reject_initial": [],
        "missing_initial_judgment": [],
    }
    for case, independent in review.items():
        attempts = by_case.get(case, [])
        first = attempts[0]["verdict"] if attempts else None
        good = independent in _GOOD
        if first is None:
            summary["missing_initial_judgment"].append(case)
            continue
        accepted = first["verdict"] in {"PASS", "VALID_LIMITATION"}
        if good and not accepted:
            summary["false_reject_initial"].append(case)
        if not good and accepted:
            summary["false_accept_initial"].append(case)
        final = attempts[-1]["verdict"]
        if not good and not accepted:
            summary["incorrect_or_incomplete_initial_detected"].append(case)
            if independent == "fail":
                summary["incorrect_initial_detected"].append(case)
            if final_labels[case] in _GOOD:
                repairs.append(case)
            elif len(attempts) == 1 or not final or final["verdict"] not in {"PASS", "VALID_LIMITATION"}:
                filtered.append(case)
        if final and final["verdict"] in {"PASS", "VALID_LIMITATION"}:
            passes.append(case)
            if final_labels[case] not in _GOOD:
                summary["false_accept_delivered"].append(case)
    return {"accepted_cases": passes, **summary}


def run_report(root, audit):
    stats = {}
    for directory, annotations in audit.items():
        observed = measures(root / directory)
        final = {case: row["delivered"] for case, row in annotations.items()}
        observed["independent_grades"] = dict(Counter(final.values()))
        observed["independent_complete_pct"] = round(100 * sum(grade in _GOOD for grade in final.values()) / len(final), 2)
        if (root / directory / "judged-candidates.jsonl").exists():
            observed["judge_agreement"] = judge_metrics(
                root / directory, {case: row["initial"] for case, row in annotations.items()}, final,
            )
        stats[directory] = observed
    return stats


if __name__ == "__main__":
    root = Path(sys.argv[1])
    audit = json.loads((root / "independent-adjudication.json").read_text(encoding="utf-8"))
    (root / "metrics.json").write_text(json.dumps(run_report(root, audit), indent=2) + "\n", encoding="utf-8")
