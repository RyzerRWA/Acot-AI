import asyncio

from app.llm.client import OpenAIClient


llm = OpenAIClient()


response = asyncio.run(llm.generate(
    "Explain Dubai real estate in one sentence."
))


print(f"\n{llm.model} RESPONSE:\n")

print(response)