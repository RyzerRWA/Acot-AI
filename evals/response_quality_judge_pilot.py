"""Compare judge models on fixed, independently labeled candidates."""
import asyncio
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.answers import response_validation as validation
from app.llm.client import OpenAIClient


async def compare(previous, alternative):
    prior = {}
    for line in previous.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        prior.setdefault(row["case"], row["payload"])
    gold = {"H01": True, "H04": False, "H05": False, "H08": True,
            "H11": True, "H12": False, "H14": False, "H16": False}
    client = OpenAIClient()
    models = (client.model, alternative)
    results = {model: [] for model in models}
    for index, (case, expected) in enumerate(gold.items()):
        payload = prior[case]
        payload["candidate"] = payload["candidate"].split("\n\n**Still to verify**", 1)[0]
        for model in (models if index % 2 == 0 else reversed(models)):
            started = time.perf_counter()
            verdict = await validation.review(payload, partial(client.generate_structured, model_override=model))
            grade = verdict["verdict"] if verdict else None
            results[model].append({"case": case, "expected_accept": expected, "verdict": grade,
                                   "agrees": grade is not None and (grade in validation.ACCEPTED) == expected,
                                   "seconds": round(time.perf_counter() - started, 3)})
    return {model: {"agreements": sum(row["agrees"] for row in rows),
                    "median_seconds": median(row["seconds"] for row in rows),
                    "cases": rows} for model, rows in results.items()}


if __name__ == "__main__":
    prior_file, output = map(Path, sys.argv[1:3])
    output.write_text(json.dumps(asyncio.run(compare(prior_file, sys.argv[3])), indent=2) + "\n",
                      encoding="utf-8")
