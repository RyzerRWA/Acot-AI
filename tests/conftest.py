import json
import os

import pytest

# The live service always uses the agent. Tests that predate it check the old pipeline, so the suite runs with the
# agent off unless the shell sets ACOT_AGENT (set here, before the app loads .env); agent tests set it themselves.
os.environ.setdefault("ACOT_AGENT", "0")


@pytest.fixture(autouse=True)
def fresh_name_matches():
    """Each test matches names against its own data, never a match remembered from another test."""
    from app.retrieval.name_resolver import clear_cache

    clear_cache()
    yield
    clear_cache()


@pytest.fixture(autouse=True)
def no_public_web_search(monkeypatch):
    """Tests never search the web; test_public_search covers the fallback's gate."""
    monkeypatch.setenv("ACOT_PUBLIC_SEARCH", "0")


@pytest.fixture
def chat_judge(monkeypatch, request):
    """Opt in to a scripted review or explicitly test the unjudged path."""
    from app.answers import response_validation as validation

    verdict = request.param
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0" if verdict is None else "1")
    candidates = []

    async def generate_structured(prompt, schema):
        if verdict is None:
            pytest.fail("The disabled judge received a review request")
        assert schema == validation.judge_schema()
        payload = json.loads(prompt.removeprefix(validation._REVIEW))
        candidates.append(payload["candidate"])
        return json.dumps({
            "verdict": verdict, "stage": None, "missing": [], "reason": "Scripted test review",
            "checks": {key: "pass" for key in (*validation.CHECKS, *validation.QUALITY_CHECKS)},
        })

    # Keep the planner double independent and run the real review and state-commit logic.
    monkeypatch.setattr(validation, "judge_generator", lambda client: generate_structured)
    return candidates if verdict is not None else None
