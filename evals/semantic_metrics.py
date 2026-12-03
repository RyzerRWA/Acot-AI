"""Compare measured chat token counts and streaming latency by replay cohort."""
import json
import statistics
import sys
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metrics(rows):
    latency = [row["elapsed_seconds"] for row in rows]
    return {
        "responses": len(rows),
        "stream_errors": sum(bool(row.get("error") or row.get("http_status") != 200) for row in rows),
        "chat_tokens": sum(row.get("chat_tokens") or 0 for row in rows),
        "median_seconds": round(statistics.median(latency), 2),
        "p95_seconds": round(statistics.quantiles(latency, n=100, method="inclusive")[94], 2),
    }


def main():
    baseline, final, report = map(Path, sys.argv[1:4])
    baseline_rows, final_rows = read_rows(baseline), read_rows(final)
    final_workbook = [row for row in final_rows if row["id"].startswith("AI-")]
    final_unseen = [row for row in final_rows if row["id"].startswith("U")]
    assert len(baseline_rows) == len(final_workbook) == 100 and len(final_unseen) == 16
    assert {row["id"]: row["question"] for row in baseline_rows} == {row["id"]: row["question"] for row in final_workbook}
    result = {"baseline_workbook": metrics(baseline_rows), "final_workbook": metrics(final_workbook),
              "final_unseen": metrics(final_unseen)}
    result["change_workbook"] = {key: round((result["final_workbook"][key] / result["baseline_workbook"][key] - 1) * 100, 1)
                                 for key in ("chat_tokens", "median_seconds", "p95_seconds")}
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
