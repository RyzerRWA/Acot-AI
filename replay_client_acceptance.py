"""Replay the frozen client questions against the local ACOT streaming pipeline.
No judge, no new model, no production deployment. The output is for review, not a pass-rate claim.
Run from the ACOT project root, with its normal environment and configured DB/LLM.
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

QUICK = {"AI-012", "AI-013", "AI-015", "AI-016", "AI-018", "AI-019", "AI-020", "AI-022", "AI-025", "AI-027", "AI-028", "AI-032", "AI-033", "AI-036", "AI-038", "AI-042", "AI-043", "AI-048", "AI-051", "AI-054", "AI-073", "AI-075", "AI-079", "AI-090", "AI-098", "AI-099", "AI-100", "D-Surf", "D-96", *[f"AI-{i:03d}" for i in range(61, 71)]}


def select_cases(cases, ids):
    """Include earlier turns of each selected conversation; preserve workbook order."""
    selected = set(ids)
    known = {r['id'] for r in cases}
    if selected - known:
        raise ValueError(f"Unknown IDs: {', '.join(sorted(selected - known))}")
    last = {}
    for i, case in enumerate(cases):
        if case['id'] in selected:
            last[case['thread']] = i
    return [(case, case['id'] in selected) for i, case in enumerate(cases) if i <= last.get(case['thread'], -1)]


async def one_turn(backend, question, components):
    start = time.perf_counter()
    first = None
    deltas = []
    done = None
    async for event, payload in backend.stream_acot(question, components, mode="text"):
        if event == "delta" and isinstance(payload, dict) and payload.get("text"):
            if first is None:
                first = time.perf_counter() - start
            deltas.append(str(payload["text"]))
        elif event == "done":
            done = payload
    if not isinstance(done, dict):
        raise RuntimeError("No final done event")
    answer = done.get("answer") or "".join(deltas)
    if not answer:
        raise RuntimeError("Empty final answer")
    data = done.get("data")
    visible = {k: data[k] for k in ("chart", "transactions", "data_freshness") if isinstance(data, dict) and k in data}
    meta = done.get("meta") if isinstance(done.get("meta"), dict) else {}
    return {"answer": answer, "semantic_execution": meta.get("semantic_execution"), "first_text_s": round(first, 3) if first is not None else None,
            "completion_s": round(time.perf_counter() - start, 3), "data": visible,
            "transport_status": "completed", "review_status": "NOT_REVIEWED"}


async def replay(backend, selection, output, timeout):
    base = backend.initialize_acot()
    client = base["conversation_memory"].llm_client
    sessions = {}
    failed_threads = set()
    with output.open("x", encoding="utf-8") as f:
        for case, scored in selection:
            thread = case["thread"]
            row = {**case, "selected_for_review": scored}
            if thread in failed_threads:
                row.update(transport_status="blocked_by_prior_error", review_status="NOT_REVIEWED")
            else:
                if thread not in sessions:
                    sessions[thread] = backend.ConversationMemory(llm_client=client)
                components = {**base, "conversation_memory": sessions[thread]}
                try:
                    row.update(await asyncio.wait_for(one_turn(backend, case["question"], components), timeout=timeout))
                except Exception as exc:
                    failed_threads.add(thread)
                    row.update(transport_status="error", error_type=type(exc).__name__, review_status="NOT_REVIEWED")
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            f.flush()
            print(f"{case['id']}: {row['transport_status']} ({row.get('completion_s', '-')}s)", flush=True)
    print(f"Saved {output}. Completed transport is not an accuracy pass.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="All 100 scored prompts and 7 diagnostics")
    g.add_argument("--quick", action="store_true", help="Priority acceptance cases, including memory sequence")
    g.add_argument("--priority", choices=["P1", "P2"])
    g.add_argument("--ids", nargs="+")
    p.add_argument("--cases", type=Path, default=Path(__file__).with_name("client_acceptance_cases.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.timeout <= 0:
        p.error("--timeout must be positive")
    cases = json.loads(a.cases.read_text(encoding="utf-8"))["cases"]
    ids = [c["id"] for c in cases] if a.all else QUICK if a.quick else a.ids if a.ids else [c["id"] for c in cases if c.get("severity") == a.priority]
    try:
        selection = select_cases(cases, ids)
    except ValueError as exc:
        p.error(str(exc))
    print(f"{sum(scored for _, scored in selection)} selected; {len(selection)} total submissions with prerequisite turns.")
    if a.dry_run:
        for c, scored in selection:
            print(c['id'], c['thread'], 'review' if scored else 'context')
        return
    if a.out.exists():
        p.error("Output already exists; choose a new filename to preserve previous results.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path.cwd()))
    import run as backend
    asyncio.run(replay(backend, selection, a.out, a.timeout))


if __name__ == "__main__":
    main()
