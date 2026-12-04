"""Score a replay_client_acceptance.py output for the reported symptoms.

Usage: python evals/symptom_score.py run.jsonl [other.jsonl]
"""
import json
import re
import sys
from difflib import SequenceMatcher
from statistics import median


def score(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    ok = [r for r in rows if r.get("transport_status") == "completed"]
    last, repeats, cut, cut_ids, rep_ids = {}, 0, 0, [], []
    for r in rows:
        a = (r.get("answer") or "").strip()
        if not a:
            continue
        prev = last.get(r["thread"])
        # ponytail: 0.9 text similarity = "same answer again"; tune if it flags legit re-asks.
        if prev and SequenceMatcher(None, prev, a).ratio() > 0.9:
            repeats += 1
            rep_ids.append(r["id"])
        last[r["thread"]] = a
        # Cut off = ends mid-sentence (no closing punctuation, bracket, digit, or list/table end).
        last_line = a.splitlines()[-1].strip()
        if not last_line.startswith(("-", "*", "|", "#")) and not re.search(r"[.!?:)\]|*`%\d؟۔]\s*$", a):
            cut += 1
            cut_ids.append(r["id"])
    times = [r["completion_s"] for r in ok if r.get("completion_s")]
    return {
        "turns": len(rows),
        "errors": len(rows) - len(ok),
        "repeated_answers": repeats,
        "cut_off_answers": cut,
        "median_s": round(median(times), 1) if times else None,
        "max_s": max(times) if times else None,
        "repeat_ids": rep_ids,
        "cut_ids": cut_ids,
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, json.dumps(score(p), indent=1))
