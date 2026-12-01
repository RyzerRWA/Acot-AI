"""How interested an investor looks in one project, from their questions to ACOT about it.

Used by admin review of project chats. Reuses the account-summary LLM client.
"""

import logging
import os

from openai import OpenAI

from app.intelligence.account_summary_llm import _complete, _first_json_object

log = logging.getLogger(__name__)


class ProjectInterestUnavailable(RuntimeError):
    """Neither model answered; the message says why (e.g. out of credit)."""


def _complete_any(prompt: str, max_tokens: int = 600) -> str | None:
    """The summary model first; if it fails (out of credit, bad key), the main chat model."""
    errors = []
    try:
        return _complete(prompt, max_tokens) if max_tokens != 600 else _complete(prompt)
    except Exception as exc:  # provider errors: 401/402/429/timeouts
        errors.append(f"summary model: {exc}")
        log.warning("Project interest: summary model failed, trying the chat model: %s", exc)
    key, base, model = os.getenv("AICREDITS_API_KEY"), os.getenv("AICREDITS_BASE_URL"), os.getenv("AICREDITS_MODEL")
    if key and base and model:
        try:
            client = OpenAI(api_key=key, base_url=base, timeout=45, max_retries=1)
            response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens)
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception as exc:
            errors.append(f"chat model: {exc}")
    raise ProjectInterestUnavailable("; ".join(e[:200] for e in errors))

PROMPT = """You review a property investor's questions to ACOT about ONE Dubai project: {project}.
Judge how ready they are to buy it. Use only what the questions say; never invent facts.

Questions, oldest first:
{questions}

Reply with ONE JSON object and nothing else:
{{"score": number 0-10 (0 idle curiosity, 5 comparing, 8+ asking to book, view, hold or negotiate),
 "budget": short text like "AED 1.1-1.3M" or null,
 "unit": short text like "1 bed, park view" or null,
 "timeline": short text like "this week" or null,
 "purpose": "investment", "own use" or null,
 "intents": up to 5 short labels of what they want (e.g. "Booking", "Payment plan"),
 "summary": one sentence for a sales agent, starting with "Asked about"}}"""

TEXT_FIELDS = ("budget", "unit", "timeline", "purpose", "summary")


def tier_for(score: float) -> str:
    return "hot" if score >= 7 else "warm" if score >= 4 else "plain"


def clean(payload: dict | None) -> dict | None:
    """Keeps only well-formed fields; None when the model gave no usable score."""
    if not payload:
        return None
    try:
        score = round(max(0.0, min(10.0, float(payload.get("score")))), 1)
    except (TypeError, ValueError):
        return None
    out = {"score": score, "tier": tier_for(score), "source": "ai"}
    for key in TEXT_FIELDS:
        value = payload.get(key)
        out[key] = value.strip()[:160] if isinstance(value, str) and value.strip() else None
    intents = payload.get("intents")
    out["intents"] = [i.strip()[:40] for i in intents if isinstance(i, str) and i.strip()][:5] if isinstance(intents, list) else []
    return out


def project_interest(project: str, questions: list[str]) -> dict | None:
    asked = [q.strip()[:500] for q in questions if isinstance(q, str) and q.strip()][-30:]
    if not asked:
        return None
    raw = _complete_any(PROMPT.format(project=project[:120], questions="\n".join(f"- {q}" for q in asked)))
    return clean(_first_json_object(raw or ""))
