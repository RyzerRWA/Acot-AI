"""Preserve each full conversation when replacing a run with a confirmation."""
import json
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])


def load(name):
    root = out / name
    rows = [json.loads(line) for line in (root / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "stream-summary.json").read_text(encoding="utf-8"))
    assert len(rows) == summary["turns"] == len({row["id"] for row in rows})
    return rows


def write(name, rows):
    with (out / name).open("w", encoding="utf-8") as file:
        for row in sorted(rows, key=lambda row: row["id"]):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


by_id = {}
changed = {}
for name in ("first", "confirm", *sys.argv[2:]):
    for row in load(name):
        old = by_id.get(row["id"])
        if old is not None:
            assert old["question"] == row["question"] and old["turn"] == row["turn"]
        by_id[row["id"]] = row
        if name not in {"first", "confirm"}:
            changed[row["id"]] = row

rows = list(by_id.values())
counts = Counter("workbook" if row["id"].startswith("AI-") else "unseen" if row["id"].startswith("U") else "known_followup" for row in rows)
assert counts == {"workbook": 100, "unseen": 16, "known_followup": 1}
write("responses.jsonl", rows)
if changed:
    write("changed-responses.jsonl", changed.values())
print(dict(counts))
