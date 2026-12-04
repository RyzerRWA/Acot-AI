import asyncio
from types import SimpleNamespace as NS

from app.llm.client import OpenAIClient


def _resp(finish, text):
    return NS(usage=None, choices=[NS(finish_reason=finish, message=NS(content=text))])


def test_cut_off_reply_retries_once_with_double_cap():
    caps, replies = [], [_resp("length", "half"), _resp("stop", "full answer")]

    async def create(**kw):
        caps.append(kw["max_completion_tokens"])
        return replies.pop(0)

    c = OpenAIClient.__new__(OpenAIClient)
    c.max_output_tokens = 2000
    c.client = NS(chat=NS(completions=NS(create=create)))
    assert asyncio.run(c._generate_with_model("gpt-6-luna", "q")) == "full answer"
    assert caps == [2000, 4000]


def test_second_cut_off_is_returned_not_looped():
    caps = []

    async def create(**kw):
        caps.append(kw["max_completion_tokens"])
        return _resp("length", "still cut")

    c = OpenAIClient.__new__(OpenAIClient)
    c.max_output_tokens = 100
    c.client = NS(chat=NS(completions=NS(create=create)))
    assert asyncio.run(c._generate_with_model("gpt-6-luna", "q")) == "still cut"
    assert caps == [100, 200]
