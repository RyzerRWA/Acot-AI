"""Build a paired response audit from the independently reviewed replay artifacts."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from response_judge_metrics import distributions, judge_metrics, measures, read_rows


def timing(directory):
    groups = defaultdict(list)
    collected = {"_judged_candidate", "resolve_contextual_turn", "_prepare_chat_turn", "review",
                 "regenerate", "db_execute", "db_checkout", "llm_local_queue", "advice_answer",
                 "build_ai_summary"}
    for span in read_rows(directory / "langfuse-spans.jsonl"):
        if span["name"] in collected:
            groups[span["name"]].append(span["elapsed_ms"])
    return {name: {"samples": len(values), **distributions(values if len(values) > 1 else values * 2)}
            for name, values in sorted(groups.items())}


def audit(directory, labels):
    model = measures(directory)
    final = {key: row["answer"] for key, row in labels.items()}
    model["understood"] = sum(row["understood"] for row in labels.values())
    model["correct"] = sum(answer in {"pass", "valid_limitation"} for answer in final.values())
    model["score_means"] = [round(mean(row["scores"][i] for row in labels.values()), 2) for i in range(3)]
    model["adjudication"] = judge_metrics(directory, {key: row["initial"] for key, row in labels.items()}, final)
    model["stages_ms"] = timing(directory)
    return model


def paired_responses(root, before, after, labels):
    observations = {variant: {row["id"]: row for row in read_rows(root / variant / "responses.jsonl")}
                    for variant in (before, after)}
    assert observations[before].keys() == observations[after].keys()
    for case in sorted(observations[before]):
        yield f"### {case}\n\n{observations[before][case]['question']}\n"
        for title, variant in (("Before", before), ("After", after)):
            row = observations[variant][case]
            review = labels[variant][case]
            yield (f"**{title} ({review['answer'].replace('_', ' ')}; "
                   f"explanation / clarity / usefulness {' / '.join(map(str, review['scores']))})**\n\n"
                   f"{row['answer']}\n")
        yield f"**Review** {labels[after][case]['reason']}\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    labels = json.loads((root / "independent-annotations.json").read_text(encoding="utf-8"))
    metrics = {variant: audit(root / variant, entries) for variant, entries in labels.items()}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    excerpts = []
    for title, before, after in (("16-turn regression", "regression-before", "regression-after"),
                                 ("Six unseen turns", "unseen-before", "unseen-after")):
        excerpts.extend([f"## {title} responses\n", *paired_responses(root, before, after, labels)])
    excerpts.append("## Targeted confirmations\n")
    for variant in ("calculation-confirmation", "unseen-confirmation"):
        for row in sorted(read_rows(root / variant / "responses.jsonl"), key=lambda item: item["id"]):
            excerpts.append(f"### {row['id']} confirmation\n\n{row['question']}\n\n{row['answer']}\n")
    report = (root / "report-summary.md").read_text(encoding="utf-8")
    (root / "ACOT Response Quality and Latency Report.md").write_text(
        report.rstrip() + "\n\n" + "\n".join(excerpts), encoding="utf-8",
    )
