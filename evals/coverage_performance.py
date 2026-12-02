"""Compare actual OpenAI usage from Langfuse with the unchanged SSE token totals."""
from collections import defaultdict
from pathlib import Path
import json
import statistics
import sys


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def counts():
    return dict(calls=0, input_tokens=0, output_tokens=0, cached_input_tokens=0, without_usage=0)


def summarize(folder):
    rows = read(folder / "responses.jsonl")
    spans = read(folder / "langfuse-spans.jsonl")
    index = {span["id"]: span for span in spans}
    started = {
        span["trace"]: span["attributes"]["langfuse.observation.metadata.case"]
        for span in spans if "langfuse.observation.metadata.case" in span["attributes"]
    }
    stages, cases = defaultdict(counts), defaultdict(counts)
    case_stages = defaultdict(set)
    for span in spans:
        if span["name"] != "model_call":
            continue
        parent = index.get(span["parent"])
        stage = parent["name"] if parent else "unclassified"
        case = started.get(span["trace"], "unlabelled")
        usage = json.loads(span["attributes"].get("langfuse.observation.usage_details", "null"))
        case_stages[case].add(stage)
        for bucket in (stages[stage], cases[case]):
            bucket["calls"] += 1
            if usage is None:
                bucket["without_usage"] += 1
            else:
                bucket["input_tokens"] += usage["input"]
                bucket["output_tokens"] += usage["output"]
                bucket["cached_input_tokens"] += usage.get("cached_input", 0)
    latencies = [row["elapsed_seconds"] for row in rows]
    totals = {key: sum(item[key] for item in stages.values()) for key in counts()}
    billed = sum(row.get("chat_tokens") or 0 for row in rows)
    complete_cases = {row["id"] for row in rows if not row.get("error")}
    return {
        "requests": len(rows), "stream_errors": len(rows) - len(complete_cases),
        "traced_requests": len(started), "calls_per_question": round(totals["calls"] / len(rows), 2),
        "contextual_and_market_model_calls": sum({"resolve_contextual_turn", "resolve_turn"} <= stages for stages in case_stages.values()),
        "sse_chat_tokens": billed,
        "provider_tokens_observed": totals["input_tokens"] + totals["output_tokens"],
        "median_seconds": round(statistics.median(latencies), 2),
        "p95_seconds": round(statistics.quantiles(latencies, n=100, method="inclusive")[94], 2),
        "stages": stages, "observed_totals": totals,
        "per_question": {row["id"]: {**cases[row["id"]], "elapsed_seconds": row["elapsed_seconds"],
                                       "sse_chat_tokens": row["chat_tokens"],
                                       "stages": sorted(case_stages[row["id"]])} for row in rows},
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    folders = [root / name for name in sys.argv[2:]]
    result = {folder.name: summarize(folder) for folder in folders}
    (root / "performance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in value.items() if k != "per_question"} for key, value in result.items()}, indent=2))
