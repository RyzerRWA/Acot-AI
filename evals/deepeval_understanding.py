"""Use DeepEval's local metric interface to score saved router decisions."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from router_understanding import compare, load_cases


class StructuredUnderstandingMetric(BaseMetric):
    threshold = 1.0
    async_mode = False
    strict_mode = False
    include_reason = True
    verbose_mode = False
    evaluation_model = None

    def measure(self, test_case, *args, **kwargs):
        checks = compare(json.loads(test_case.expected_output), json.loads(test_case.actual_output))
        self.score = sum(checks.values()) / len(checks)
        self.success = self.score >= self.threshold
        self.reason = ", ".join(field for field, passed in checks.items() if not passed) or "All applicable checks passed."
        self.error = None
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self):
        return self.success


if __name__ == "__main__":
    cases = {case["id"]: case for case in load_cases(Path(sys.argv[1]))}
    output = Path(sys.argv[2])
    metric = StructuredUnderstandingMetric()
    scores = []
    for line in (output / "understanding.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        case = cases[row["id"]]
        score = metric.measure(LLMTestCase(input=case["question"],
                                         expected_output=json.dumps(case, ensure_ascii=False),
                                         actual_output=json.dumps(row["decision"], ensure_ascii=False)))
        scores.append({"id": row["id"], "score": score, "passed": metric.is_successful(), "reason": metric.reason})
    result = {"cases": len(scores), "fully_correct": sum(item["passed"] for item in scores), "model_judge_calls": 0,
              "scores": scores}
    (output / "deepeval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({key: result[key] for key in ("cases", "fully_correct", "model_judge_calls")})
