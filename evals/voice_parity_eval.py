"""Voice ↔ chat parity evaluation.

Runs 20 real questions (search, single fact, comparison, follow-up, Hindi)
through `run.stream_acot(..., mode="voice")` and asserts that every project name
and every number spoken in `speech` events also appears in the `delta` chat answer.

Usage:
  .venv/bin/python evals/voice_parity_eval.py          # deterministic offline harness
  .venv/bin/python evals/voice_parity_eval.py --live   # against initialized live components
"""

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from app.answers.spoken import deterministic_spoken_reply  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "voice_parity_cases.json"
NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|m|k|%))?\b", re.IGNORECASE)


def _normalize_number(token: str) -> float | None:
    cleaned = token.lower().replace(",", "").strip()
    scale = 1.0
    if cleaned.endswith("million") or cleaned.endswith("m"):
        cleaned = re.sub(r"\s*(?:million|m)$", "", cleaned)
        scale = 1_000_000.0
    elif cleaned.endswith("thousand") or cleaned.endswith("k"):
        cleaned = re.sub(r"\s*(?:thousand|k)$", "", cleaned)
        scale = 1_000.0
    elif cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned) * scale
    except ValueError:
        return None


def extract_numbers(text: str) -> set[float]:
    values = set()
    for match in NUMBER_RE.finditer(text or ""):
        num = _normalize_number(match.group(0))
        if num is not None:
            values.add(round(num, 4))
    return values


def check_parity(case: dict, delta_text: str, speech_text: str, known_projects: set[str]) -> list[str]:
    problems = []
    if not delta_text.strip():
        problems.append("empty delta answer")
    if not speech_text.strip():
        problems.append("empty speech output")

    delta_lower = delta_text.lower()
    speech_lower = speech_text.lower()
    for project in known_projects:
        if project.lower() in speech_lower and project.lower() not in delta_lower:
            problems.append(f"project {project!r} spoken but missing from chat answer")

    delta_numbers = extract_numbers(delta_text)
    for token in NUMBER_RE.findall(speech_text):
        num = _normalize_number(token)
        if num is None:
            continue
        num = round(num, 4)
        if num not in delta_numbers and not any(abs(num - d) <= 1e-3 for d in delta_numbers):
            problems.append(f"number {token!r} ({num}) spoken but missing from chat answer")
    return problems


class _ParitySummaryLLM:
    """Stub LLM that summarizes strictly from the Facts section in the prompt."""

    async def stream(self, prompt: str, max_output_tokens=None):
        facts = prompt.split("Facts:\n", 1)[1].split("\n\nWhat you say", 1)[0]
        # Strip the "- The answer on the user's screen..." header line.
        body = "\n".join(line for line in facts.splitlines() if not line.startswith("- The answer on the user's screen"))
        yield deterministic_spoken_reply(body)


async def _run_offline_case(case: dict) -> tuple[str, str, bool]:
    llm = _ParitySummaryLLM()
    projects = [{"name": name, **({"price": case["extra_summary_price"]} if case.get("extra_summary_price") else {})} for name in case.get("projects", [])]
    prepared = {
        "question": case["question"],
        "standalone_question": case.get("standalone_question") or case["question"],
        "question_type": "browse",
        "structured_summary": {"projects": projects, "listings": []},
        "use_fast": case.get("use_fast", True),
        "fast_answer": case["answer"] if case.get("use_fast", True) else None,
        "context": "Raw retrieval context with extra unverified numbers 999999.",
        "rag_chain": type("Rag", (), {
            "llm": llm,
            "stream_answer": lambda self, **kw: _yield_once(case["answer"]),
        })(),
    }

    async def _yield_once(text: str):
        yield text

    original_prepare = run._prepare_chat_turn
    original_sources = run._stream_sources
    original_followups = run._followup_questions
    original_finalize = run._finalize_acot_turn

    async def fake_prepare(question, components, language, **kwargs):
        return prepared

    run._prepare_chat_turn = fake_prepare
    run._stream_sources = lambda p: []
    run._followup_questions = lambda p: []
    run._finalize_acot_turn = lambda p, a, s: {"answer": a}
    try:
        events = [e async for e in run.stream_acot(case["question"], {}, mode="voice", language=case.get("language"))]
    finally:
        run._prepare_chat_turn = original_prepare
        run._stream_sources = original_sources
        run._followup_questions = original_followups
        run._finalize_acot_turn = original_finalize

    delta = "".join(d["text"] for kind, d in events if kind == "delta")
    speech = "".join(d["text"] for kind, d in events if kind == "speech")
    ok = dict(events).get("speech_done", {}).get("ok", False)
    return delta, speech, bool(ok)


async def run_eval(live: bool = False) -> tuple[int, list[dict]]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    known_projects = {name for case in cases for name in case.get("projects", [])}
    components = run.initialize_acot() if live else None
    results = []
    failures = 0

    for case in cases:
        if live:
            events = [
                e async for e in run.stream_acot(
                    case["question"],
                    components,
                    mode="voice",
                    language=case.get("language"),
                )
            ]
            delta = "".join(d["text"] for kind, d in events if kind == "delta")
            speech = "".join(d["text"] for kind, d in events if kind == "speech")
            ok = dict(events).get("speech_done", {}).get("ok", False)
        else:
            delta, speech, ok = await _run_offline_case(case)

        problems = check_parity(case, delta, speech, known_projects)
        if not ok:
            problems.append("speech_done.ok was false")
        if problems:
            failures += 1
        results.append({"id": case["id"], "category": case["category"], "passed": not problems, "problems": problems})
    return failures, results


if __name__ == "__main__":
    use_live = "--live" in sys.argv
    failures, results = asyncio.run(run_eval(live=use_live))
    for item in results:
        status = "PASS" if item["passed"] else f"FAIL: {'; '.join(item['problems'])}"
        print(f"[{item['id']}] ({item['category']}) {status}")
    print(f"\nVoice parity eval: {len(results) - failures}/{len(results)} passed")
    sys.exit(1 if failures else 0)
