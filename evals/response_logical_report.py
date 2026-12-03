"""Assemble independent review, Langfuse and replay artifacts without model calls."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from response_judge_metrics import read_rows
from response_quality_report import audit, paired_responses


if __name__ == "__main__":
    root, report = map(Path, sys.argv[1:3])
    labels = json.loads((root / "independent-review.json").read_text(encoding="utf-8"))
    stats = {variant: audit(root / variant, entries) for variant, entries in labels.items()}
    for variant, summary in stats.items():
        summary["logical_comparison"] = [row["logic"] for row in labels[variant].values() if row["logic"] is not None]
        if variant in {"before", "after"}:
            language = defaultdict(list)
            for response in read_rows(root / variant / "responses.jsonl"):
                language[response["language"]].append(labels[variant][response["id"]]["answer"] in {"pass", "valid_limitation"})
            summary["accuracy_by_language"] = {name: [sum(grades), len(grades)] for name, grades in sorted(language.items())}
    (root / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if report.is_file() and (root / "summary.md").is_file():
        marker = "\n\n## 3 December follow-up evaluation\n"
        sections = [(root / "summary.md").read_text(encoding="utf-8").strip()]
        for title, before, after in (("20 independent turns", "before", "after"),
                                     ("Uninterrupted six-turn regression", "regression-before", "regression-after")):
            sections.extend([f"### {title}\n", *paired_responses(root, before, after, labels)])
        sections.append("### Separate targeted retest\n")
        for row in sorted(read_rows(root / "targeted" / "responses.jsonl"), key=lambda item: item["id"]):
            sections.append(f"#### {row['id']}\n\n{row['question']}\n\n{row['answer']}\n")
        history = report.read_text(encoding="utf-8").split(marker, 1)[0].rstrip()
        report.write_text(history + marker + "\n".join(sections) + "\n", encoding="utf-8")
