"""Summarize tail timings without confusing pool health checks with executed queries."""
import json
import statistics
import sys
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(folder):
    spans = read(folder / "langfuse-spans.jsonl")
    index = {span["id"]: span for span in spans}
    by_trace = {}
    for span in spans:
        by_trace.setdefault(span["trace"], []).append(span)

    def beneath(span, name):
        parent = index.get(span["parent"])
        return bool(parent and (parent["name"] == name or beneath(parent, name)))

    def elapsed(batch, label, *, outside=None, inside=None):
        return round(sum(span["elapsed_ms"] for span in batch if span["name"] == label
                         and (not outside or not beneath(span, outside)) and (not inside or beneath(span, inside))), 2)

    results = []
    case_key = "langfuse.observation.metadata.case"
    roots = {span["attributes"][case_key]: span for span in spans if case_key in span["attributes"]}
    for row in read(folder / "responses.jsonl"):
        root = roots.get(row["id"])
        if not root:
            results.append({"case": row["id"], "error": row.get("error") or "missing trace"})
            continue
        batch = by_trace[root["trace"]]
        attrs = root["attributes"]
        def value(key):
            return json.loads(attrs.get(f"langfuse.observation.metadata.{key}", "null"))

        results.append({
            "case": row["id"], "error": row["error"], "db_execute_ms": elapsed(batch, "db_execute", outside="db_checkout"),
            "db_checkout_ms": elapsed(batch, "db_checkout"), "llm_local_queue_ms": elapsed(batch, "llm_local_queue"),
            "provider_ms": elapsed(batch, "model_call"), "market_processing_ms": elapsed(batch, "_route_market_turn"),
            "cohort_processing_ms": elapsed(batch, "_cohort_turn"), "guidance_ms": elapsed(batch, "advice_answer"),
            "guidance_provider_ms": elapsed(batch, "model_call", inside="advice_answer"),
            "first_delta_ms": value("first_delta_ms"), "stream_completion_ms": value("completion_ms"),
            "client_seconds": row["elapsed_seconds"],
        })
    timings = [row["client_seconds"] for row in results if not row.get("error")]
    return {"requests": len(results), "median_client_seconds": statistics.median(timings) if timings else None,
            "p95_client_seconds": round(statistics.quantiles(timings, n=100, method="inclusive")[94], 2) if len(timings) > 1 else None,
            "samples": results}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    folders = sys.argv[2:] or ["tail-sequential", "tail-concurrent", "tail-cold-sequential", "tail-cold-concurrent"]
    output = {name: summarize(root / name) for name in folders if (root / name / "responses.jsonl").exists()}
    (root / "tail-performance.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
