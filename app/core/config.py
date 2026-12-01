import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
OPENAI_BASE_URL = ((os.getenv("OPENAI_BASE_URL") or "").strip() or "https://api.openai.com/v1").rstrip("/")


def chat_model() -> str:
    return (os.getenv("OPENAI_MODEL") or "").strip() or "gpt-6-luna"


def llm_chat_extras(model: str) -> dict:
    """GPT-6 Luna reasons by default. Chat Completions tools only work with reasoning off."""
    name = (model or "").lower()
    if any(tag in name for tag in ("gpt-6", "luna", "gpt-5", "o3", "o4")):
        return {"reasoning_effort": "none"}
    return {}
