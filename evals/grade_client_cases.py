"""Grade a replay_client_acceptance.py output against the client's expected answers.

Usage: python evals/grade_client_cases.py run.jsonl graded.jsonl
Prints PASS / PARTIAL / FAIL counts and writes one graded row per scored question.
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm.client import OpenAIClient

PROMPT = """You grade a Dubai property assistant against a client's acceptance test.

Earlier questions in this conversation (context only):
{history}

Question: {question}

Client's expected behaviour: {expected}
Acceptance rule: {acceptance}
Numeric reference (if any): {numeric}

Assistant's answer:
<<<
{answer}
>>>

Grade only against the expected behaviour and acceptance rule.
PASS = meets the rule fully. PARTIAL = meets part of it. FAIL = misses it, contradicts it, answers a different question, or repeats an earlier answer.
Reply as JSON: {{"verdict": "PASS" | "PARTIAL" | "FAIL", "reason": "<one sentence naming what is missing or wrong>"}}"""


async def grade(rows):
    client = OpenAIClient()
    history = {}
    out = []
    for r in rows:
        prev = history.setdefault(r["thread"], [])
        if r.get("selected_for_review"):
            if r.get("transport_status") != "completed":
                g = {"verdict": "FAIL", "reason": f"No answer ({r.get('transport_status')})."}
            else:
                raw = await client.generate(PROMPT.format(
                    history="\n".join(f"- {q}" for q in prev[-6:]) or "(none)",
                    question=r["question"], expected=r.get("expected"), acceptance=r.get("acceptance"),
                    numeric=r.get("numeric_reference"), answer=r["answer"][:6000]),
                    max_output_tokens=300, response_format={"type": "json_object"})
                g = json.loads(raw)
            out.append({"id": r["id"], "severity": r.get("severity"), "workbook_status": r.get("baseline_status"),
                        "question": r["question"], **g})
            print(f"{r['id']}: {g['verdict']}", flush=True)
        prev.append(r["question"])
    return out


def main(src, dst):
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    graded = asyncio.run(grade(rows))
    Path(dst).write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded), encoding="utf-8")
    c = Counter(g["verdict"] for g in graded)
    print(f"\n{len(graded)} graded: PASS {c['PASS']}  PARTIAL {c['PARTIAL']}  FAIL {c['FAIL']}  -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
