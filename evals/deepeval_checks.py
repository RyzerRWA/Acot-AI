"""Grade the exact transcripts already captured by Promptfoo, using no judge model."""

from deepeval import assert_test
from deepeval.metrics import BaseConversationalMetric
from deepeval.test_case import ConversationalTestCase, Turn


class AcotEvidenceMetric(BaseConversationalMetric):
    threshold = 1.0
    evaluation_model = None
    async_mode = False
    strict_mode = True
    verbose_mode = False
    include_reason = True

    def __init__(self, expectations):
        self.expectations = expectations
        self.score = None
        self.reason = None
        self.error = None
        self.success = None

    def measure(self, test_case, *args, **kwargs):
        actual = [turn.content.casefold() for turn in test_case.turns if turn.role == "assistant"]
        if len(actual) != len(self.expectations):
            self.score, self.reason, self.success = 0.0, "Transcript is incomplete", False
            return self.score
        failures = []
        for index, (text, spec) in enumerate(zip(actual, self.expectations), 1):
            for value in spec.get("contains", []):
                if value.casefold() not in text:
                    failures.append(f"Turn {index} missed {value!r}")
            for value in spec.get("forbids", []):
                if value.casefold() in text:
                    failures.append(f"Turn {index} reused {value!r}")
            for values in spec.get("sameLine", []):
                if not any(all(value.casefold() in line for value in values) for line in text.splitlines()):
                    failures.append(f"Turn {index} paired the wrong evidence: {values}")
        self.score = float(not failures)
        self.reason = " | ".join(failures) or "Expected requirements and evidence were present on the correct turns"
        self.success = not failures
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self):
        return bool(self.success)

    @property
    def __name__(self):
        return "ACOT conversation requirements and evidence"


def grade(scenarios, outputs):
    scores = []
    for scenario in scenarios:
        identifier = scenario["id"]
        observed = outputs.get(identifier, {}).get("turns", [])
        if len(observed) != len(scenario["turns"]):
            scores.append({"scenario": identifier, "passed": False, "reason": "Promptfoo did not capture a complete transcript"})
            continue
        threads = {}
        for step, reply in zip(scenario["turns"], observed):
            threads.setdefault(step.get("thread", "main"), []).append((step, reply))
        passed = True
        reasons = []
        for thread, pairs in threads.items():
            turns = [turn for step, reply in pairs for turn in (
                Turn(role="user", content=step["ask"]),
                Turn(role="assistant", content=reply["answer"]),
            )]
            metric = AcotEvidenceMetric([step for step, _ in pairs])
            test_case = ConversationalTestCase(name=f"{identifier}/{thread}", turns=turns)
            try:
                assert_test(test_case, [metric], run_async=False)
            except AssertionError as exc:
                passed = False
                reasons.append(f"{thread}: {exc}")
        scores.append({"scenario": identifier, "passed": passed,
                       "reason": " | ".join(reasons) or "Conversation checks passed"})
    return scores
