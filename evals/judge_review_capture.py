import asyncio, json, sys
sys.path.insert(0, ".")
import replay_client_acceptance as r
import app.answers.response_validation as rv
backend = __import__("run")
cases = json.load(open(sys.argv[1]))["cases"]; out = open(sys.argv[2], "w")
cur = {}
orig = rv.review
async def spy(payload, structured):
    res = await orig(payload, structured)
    out.write(json.dumps({"id": cur["id"], "q": cur["q"], "answer": str(payload.get("candidate") or "")[:1200],
                          "verdict": res and res.get("verdict"), "stage": res and res.get("stage"), "reason": res and res.get("reason"),
                          "missing": res and res.get("missing"), "fails": [k for k, v in ((res or {}).get("checks") or {}).items() if v == "fail"]}, default=str) + "\n"); out.flush()
    return res
rv.review = spy
async def go():
    base = backend.initialize_acot(); client = base["conversation_memory"].llm_client; sessions = {}
    for c in cases:
        mem = sessions.setdefault(c["thread"], backend.ConversationMemory(llm_client=client))
        cur.update(id=c["id"], q=c["question"])
        try: await r.one_turn(backend, c["question"], {**base, "conversation_memory": mem})
        except Exception as e: print("ERR", c["id"], e)
asyncio.run(go())
