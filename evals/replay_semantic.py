"""Replay the verified workbook extract and separate held-out suite once."""
import contextvars
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUTPUTS = REPO.parent / "outputs"
runner = OUTPUTS / "acot-qa-broad-2026-12-02" / "replay.py"
spec = importlib.util.spec_from_file_location("stream_replay", runner)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

case_id = contextvars.ContextVar("case_id")
request = replay.review.Request
request_answer = replay.review.request_answer


def labelled_request(*args, **kwargs):
    kwargs.setdefault("headers", {})["X-Acot-QA-Case"] = case_id.get()
    return request(*args, **kwargs)


def answer(case, session):
    token = case_id.set(case["id"])
    try:
        return request_answer(case, session)
    finally:
        case_id.reset(token)


def start_server():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    replay.review.BASE_URL = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "ACOT_EVAL_PACKAGES": str(OUTPUTS / "acot-eval-tools/python/Lib/site-packages"),
        "ACOT_EVAL_TRACE_FILE": str(replay.ROOT / "langfuse-spans.jsonl"),
    }
    if any(option.startswith("--response-judge") for option in sys.argv) and os.environ.get("ACOT_RESPONSE_JUDGE_ENABLED") == "1":
        env["ACOT_EVAL_JUDGE_CANDIDATES"] = str(replay.ROOT / "judged-candidates.jsonl")
    with (replay.ROOT / "api.log").open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "evals.semantic_trace_app:app",
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


if __name__ == "__main__":
    replay.ROOT = Path(sys.argv[1]).resolve()
    replay.ROOT.mkdir(parents=True, exist_ok=True)
    workbook = json.loads((OUTPUTS / "acot-workbook-retest-2026-12-02/cases.json").read_text(encoding="utf-8"))
    unseen = json.loads((HERE / "semantic_cases.json").read_text(encoding="utf-8"))
    assert sum(map(len, workbook)) == 100
    if "--response-judge-logical-targeted" in sys.argv:
        groups = [group for group in json.loads((HERE / "response_logical_holdout.json").read_text(encoding="utf-8"))
                  if group[0]["id"] in {"L01", "L09"}]
    elif "--response-judge-logical" in sys.argv:
        groups = json.loads((HERE / "response_logical_holdout.json").read_text(encoding="utf-8"))
    elif "--response-judge-logical-regression" in sys.argv:
        quality = json.loads((HERE / "response_quality_holdout.json").read_text(encoding="utf-8"))
        older = json.loads((HERE / "response_judge_holdout.json").read_text(encoding="utf-8"))
        groups = [[case for case in group if case["id"] not in {"Q03", "H04"}]
                  for group in quality if len(group) > 1]
        groups += [group for group in older if group[0]["id"] == "H13"]
    elif "--response-judge-quality-confirm" in sys.argv:
        groups = [group for group in json.loads((HERE / "response_judge_holdout.json").read_text(encoding="utf-8"))
                  if group[0]["id"] == "H13"]
    elif "--response-judge-quality-unseen-confirm" in sys.argv:
        groups = [group for group in json.loads((HERE / "response_quality_holdout.json").read_text(encoding="utf-8"))
                  if len(group) > 1]
    elif "--response-judge-quality" in sys.argv:
        groups = json.loads((HERE / "response_quality_holdout.json").read_text(encoding="utf-8"))
    elif "--response-judge-holdout" in sys.argv:
        groups = json.loads((HERE / "response_judge_holdout.json").read_text(encoding="utf-8"))
    elif "--response-judge" in sys.argv:
        groups = json.loads((HERE / "response_judge_unseen.json").read_text(encoding="utf-8"))
    elif "--recall-unseen" in sys.argv:
        groups = json.loads((HERE / "recall_unseen.json").read_text(encoding="utf-8"))
    elif "--holdout" in sys.argv:
        groups = json.loads((HERE / "conversation_holdout.json").read_text(encoding="utf-8"))
    elif "--recall-confirm" in sys.argv:
        broad = json.loads((HERE / "coverage_unseen.json").read_text(encoding="utf-8"))
        groups = [group for group in broad if any(case["id"] == "C38" for case in group)]
    elif "--expanded-unseen" in sys.argv:
        groups = json.loads((HERE / "coverage_unseen.json").read_text(encoding="utf-8"))
    elif "--draft-checks" in sys.argv:
        groups = [group for group in workbook if any(case["id"] == "AI-095" for case in group)]
        groups.append([{
            "id": "DRAFT-UNSEEN", "question": "Put together a shortlist summary I can privately review for a two-bedroom apartment, Motor City, AED 1.35m, using a home loan. Can anyone receive it without my permission?",
            "expected": "Draft an anonymous brief with area, size, cap and financing. Explain recipient-specific consent. Do not imply the brief was sent or saved.",
        }])
    elif "--intent-checks" in sys.argv:
        changed = {"AI-002", "AI-024", "AI-090", "AI-097", "U03", "U05"}
        groups = [group for group in workbook + unseen if any(case["id"] in changed for case in group)]
    elif "--final-checks" in sys.argv:
        changed = {"AI-008", "AI-015", "AI-037", "AI-038", "U09", "U15"}
        groups = [group for group in workbook + unseen if any(case["id"] in changed for case in group)]
    elif "--contract-only" in sys.argv:
        groups = [group for group in workbook + unseen if group[0]["id"] in {"AI-002", "AI-011", "AI-015", "U05"}]
        affordability = next(group for group in groups if group[0]["id"] == "AI-002")
        affordability.append({
            "id": "R-JVC", "question": "i changes location to jvc",
            "expected": "Keep AED 450,000 all-in, readiness, waterfront and two bedrooms. Only the area changes.",
        })
    elif "--confirm" in sys.argv:
        reviewed = {2, 3, 10, 11, 15, 17, 21, 24, 34, 44, 47, 61, 71, 91, 97}
        selected = [group for group in workbook if any(int(case["id"][3:]) in reviewed for case in group)]
        affordability = next(group for group in selected if group[0]["id"] == "AI-002")
        affordability.append({
            "id": "R-JVC", "question": "i changes location to jvc",
            "expected": "Keep the AED 450,000 all-in ceiling, readiness, waterfront and two bedrooms. Only the area changes.",
        })
        groups = selected + unseen
    else:
        groups = workbook if "--workbook-only" in sys.argv else unseen if "--unseen-only" in sys.argv else workbook + unseen
        if "--with-known-followup" in sys.argv:
            next(group for group in groups if group[0]["id"] == "AI-002").append({
                "id": "R-JVC", "question": "i changes location to jvc",
                "expected": "Keep AED 450,000 all-in, readiness, waterfront and two bedrooms. Only the area changes.",
            })
    groups = sorted(groups, key=len, reverse=True)
    replay.review.Request = labelled_request
    replay.review.request_answer = answer
    replay.load_cases = lambda: groups
    replay.start_server = start_server
    replay.main()
