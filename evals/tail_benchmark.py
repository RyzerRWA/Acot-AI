"""Run the same workbook cases against one local server at controlled concurrency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from replay_semantic import OUTPUTS, answer, labelled_request, replay, start_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 3), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cold-model", action="store_true")
    options = parser.parse_args()
    cases = json.loads((OUTPUTS / "acot-workbook-retest-2026-12-02/cases.json").read_text(encoding="utf-8"))
    wanted = ("AI-005", "AI-019", "AI-049")
    selected = {case["id"]: case for group in cases for case in group if case["id"] in wanted}
    assert len(selected) == len(wanted)
    options.output.mkdir(parents=True, exist_ok=True)
    replay.ROOT = options.output.resolve()
    replay.review.Request = labelled_request
    if options.cold_model:
        os.environ["ACOT_QA_DISABLE_RESPONSE_CACHE"] = "1"
    service = start_server()
    run_id = uuid4().hex
    try:
        replay.wait_for_server(service)
        with (replay.ROOT / "responses.jsonl").open("x", encoding="utf-8") as output:
            for iteration in range(options.repeats):
                barrier = Barrier(options.workers)
                def submit(case):
                    key = f"{case['id']}-r{iteration + 1}"
                    barrier.wait(timeout=15)
                    return {"id": key, "case": case["id"], "workers": options.workers,
                            **answer({**case, "id": key}, f"tail-{run_id}-{key}")}
                # Rotate order so the same case isn't always the coldest serial request.
                order = wanted[iteration % 3:] + wanted[:iteration % 3]
                with ThreadPoolExecutor(max_workers=options.workers) as executor:
                    for row in executor.map(submit, [selected[key] for key in order]):
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        output.flush()
                        print(row["id"], row["elapsed_seconds"], row["error"], flush=True)
    finally:
        service.terminate()
        service.wait(timeout=10)


if __name__ == "__main__":
    main()
