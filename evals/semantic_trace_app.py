"""Live ACOT ASGI app with metadata-only Langfuse QA traces sent to loopback."""
import asyncio
from contextvars import ContextVar
import gzip
import json
import os
import sys
import threading
import time
from collections.abc import Mapping
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inspect import isasyncgenfunction, iscoroutinefunction
from pathlib import Path

os.environ["ACOT_PERSIST_SESSIONS"] = "0"
os.environ["MARKET_REFRESH_ENABLED"] = "false"
sys.path.append(os.environ["ACOT_EVAL_PACKAGES"])

from langfuse import Langfuse
from dotenv import load_dotenv
from openai.resources.chat.completions import AsyncCompletions, Completions
from psycopg import Connection
from psycopg_pool import ConnectionPool
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider

if source := os.environ.get("ACOT_TRACE_APP_ROOT"):
    load_dotenv(Path.cwd() / ".env")
    sys.path.insert(0, source)

import api
import run
from app.answers import advice_turn, followup_resolve, response_validation, turn_resolve
from app.llm.client import OpenAIClient
from app.memory.conversation_memory import ConversationMemory
from app.retrieval import propai_catalog
from app.rag.chains import hybrid_rag_chain

case_id = ContextVar("acot_qa_case", default="unlabelled")

class TraceReceiver(BaseHTTPRequestHandler):
    lock = threading.Lock()

    def log_message(self, *_args):
        pass

    def do_POST(self):
        payload = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers.get("Content-Encoding") == "gzip":
            payload = gzip.decompress(payload)
        request = ExportTraceServiceRequest.FromString(payload)
        with self.lock, Path(os.environ["ACOT_EVAL_TRACE_FILE"]).open("a", encoding="utf-8") as output:
            for resource in request.resource_spans:
                for scope in resource.scope_spans:
                    for span in scope.spans:
                        metadata = {kv.key: kv.value.string_value for kv in span.attributes
                                    if kv.key.startswith("langfuse.") and kv.value.HasField("string_value")}
                        output.write(json.dumps({
                            "trace": span.trace_id.hex(), "id": span.span_id.hex(), "parent": span.parent_span_id.hex(),
                            "name": span.name, "elapsed_ms": (span.end_time_unix_nano - span.start_time_unix_nano) / 1e6,
                            "attributes": metadata,
                        }) + "\n")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()


receiver = ThreadingHTTPServer(("127.0.0.1", 0), TraceReceiver)
threading.Thread(target=receiver.serve_forever, daemon=True).start()
langfuse = Langfuse(
    public_key="pk-lf-local-acot-qa", secret_key="sk-lf-local-acot-qa",
    base_url=f"http://127.0.0.1:{receiver.server_port}", tracer_provider=TracerProvider(),
    environment="local-qa", flush_interval=0.2, timeout=5,
)


def result_metadata(result):
    if isinstance(result, tuple) and result and isinstance(result[0], Mapping):
        return result[0].get("response_judge_status", {"returned": True})
    if not isinstance(result, Mapping):
        return {"returned": result is not None}
    fields = ("route", "metric", "requested_metric", "scope", "question_type", "advice_kind", "action",
              "requested_action", "subject", "information_source", "task_relation", "stage", "verdict", "home_type",
              "months", "record_limit", "calculation", "attribute")
    metadata = {key: result[key] for key in fields if isinstance(result.get(key), (str, int))}
    if result.get("actions"):
        metadata["actions"] = json.dumps([{key: item[key] for key in fields if item.get(key) is not None}
                                          for item in result["actions"]])
    if result.get("constraints"):
        metadata["constraint_fields"] = ",".join(item["field"] for item in result["constraints"])
        metadata["constraint_operations"] = ",".join(
            f"{item['field']}:{item.get('operation')}" for item in result["constraints"]
        )
    if result.get("entities"):
        metadata["entity_roles"] = ",".join(f"{item.get('kind')}:{item.get('role')}" for item in result["entities"])
    if chart := (result.get("structured_summary") or {}).get("chart"):
        metadata["chart_values"] = json.dumps([bar["value"] for bar in chart["bars"]])
    return metadata


def instrument(module, name, span_name=None):
    target = getattr(module, name)
    span_name = span_name or name
    if isasyncgenfunction(target):
        @wraps(target)
        async def wrapper(*args, **kwargs):
            with langfuse.start_as_current_observation(name=span_name, as_type="span"):
                async for item in target(*args, **kwargs):
                    yield item
    elif iscoroutinefunction(target):
        @wraps(target)
        async def wrapper(*args, **kwargs):
            with langfuse.start_as_current_observation(name=span_name, as_type="span") as observation:
                result = await target(*args, **kwargs)
                observation.update(metadata=result_metadata(result))
                return result
    else:
        @wraps(target)
        def wrapper(*args, **kwargs):
            with langfuse.start_as_current_observation(name=span_name, as_type="span") as observation:
                result = target(*args, **kwargs)
                metadata = result_metadata(result)
                if name == "browse_projects_near_budget" and args:
                    metadata.update({key: args[0][key] for key in ("bedrooms", "max_price", "ready_only", "strict_budget")
                                     if key in args[0]})
                observation.update(metadata=metadata)
                return result
    setattr(module, name, wrapper)


def record_usage(observation, result):
    usage = getattr(result, "usage", None)
    if usage:
        details = getattr(usage, "prompt_tokens_details", None)
        counts = {"input": usage.prompt_tokens or 0, "output": usage.completion_tokens or 0,
                  "total": usage.total_tokens or 0, "cached_input": getattr(details, "cached_tokens", 0) or 0}
        observation.update(metadata={"usage": counts}, usage_details=counts)


def instrument_chat():
    async_create, sync_create = AsyncCompletions.create, Completions.create

    @wraps(async_create)
    async def async_wrapper(self, *args, **kwargs):
        observation = langfuse.start_observation(name="model_call", as_type="generation", model=kwargs.get("model"))
        try:
            result = await async_create(self, *args, **kwargs)
        except BaseException:
            observation.update(level="ERROR").end()
            raise
        if kwargs.get("stream"):
            async def chunks():
                try:
                    async with result:
                        async for chunk in result:
                            record_usage(observation, chunk)
                            yield chunk
                finally:
                    observation.end()
            return chunks()
        record_usage(observation, result)
        observation.end()
        return result

    @wraps(sync_create)
    def sync_wrapper(self, *args, **kwargs):
        with langfuse.start_as_current_observation(name="model_call", as_type="generation", model=kwargs.get("model")) as observation:
            result = sync_create(self, *args, **kwargs)
            record_usage(observation, result)
            return result

    AsyncCompletions.create, Completions.create = async_wrapper, sync_wrapper


instrument_chat()
if os.environ.get("ACOT_QA_DISABLE_RESPONSE_CACHE") == "1":
    OpenAIClient._get_cached = lambda *_args, **_kwargs: None
    OpenAIClient._set_cached = lambda *_args, **_kwargs: None
instrument(ConnectionPool, "getconn", "db_checkout")
instrument(Connection, "execute", "db_execute")
instrument(OpenAIClient, "_acquire_slot", "llm_local_queue")
for owner, function in (
    (turn_resolve, "resolve_contextual_turn"), (run, "_evidence_metric_turn"),
    (turn_resolve, "resolve_turn"), (followup_resolve, "resolve_followup"),
    (advice_turn, "advice_answer"), (run, "_route_market_turn"), (run, "_named_project_turn"),
    (run, "_try_agent_turn"), (run, "_prepare_chat_turn"), (run, "_render_chat_answer"),
    (run, "_understood_turn"), (run, "_dialogue_followup_turn"),
    (run, "english_search_question"), (run, "hindi_answer"), (ConversationMemory, "rewrite_question"),
    (hybrid_rag_chain.HybridRAGChain, "generate_answer"), (hybrid_rag_chain.HybridRAGChain, "stream_answer"),
    (run, "_all_in_budget_turn"), (run, "_cohort_turn"),
    (propai_catalog, "list_rents"), (propai_catalog, "latest_sales"),
    (propai_catalog, "browse_projects_near_budget"),
    (run, "_validated_chat_turn"), (run, "_judged_candidate"),
    (response_validation, "review"), (response_validation, "regenerate"),
    (api, "build_ai_summary"),
):
    instrument(owner, function)

if candidate_file := os.environ.get("ACOT_EVAL_JUDGE_CANDIDATES"):
    traced_review = response_validation.review

    async def review_with_local_capture(payload, generate):
        verdict = await traced_review(payload, generate)
        with Path(candidate_file).open("a", encoding="utf-8") as output:
            output.write(json.dumps({"case": case_id.get(), "payload": payload, "verdict": verdict},
                                    ensure_ascii=False, default=str) + "\n")
        return verdict

    response_validation.review = review_with_local_capture


async def app(scope, receive, send):
    if scope["type"] != "http" or scope["path"] != "/api/ask/stream":
        await api.app(scope, receive, send)
        return
    case = dict(scope["headers"]).get(b"x-acot-qa-case", b"unlabelled").decode("ascii", errors="replace")
    token = case_id.set(case)
    started = time.perf_counter()
    first_delta_ms = None
    with langfuse.start_as_current_observation(name="ACOT streaming question", as_type="span",
                                               metadata={"case": case}) as observation:
        async def send_and_flush(message):
            nonlocal first_delta_ms
            body = message.get("body", b"")
            if first_delta_ms is None and b'"delta"' in body:
                for line in body.splitlines():
                    if line.startswith(b"data:") and json.loads(line[5:]).get("type") == "delta":
                        first_delta_ms = round((time.perf_counter() - started) * 1000, 2)
                        break
            if message["type"] == "http.response.body" and not message.get("more_body"):
                observation.update(metadata={"case": case, "first_delta_ms": first_delta_ms,
                                             "completion_ms": round((time.perf_counter() - started) * 1000, 2)})
                observation.end()
                await asyncio.to_thread(langfuse.flush)
            await send(message)

        try:
            await api.app(scope, receive, send_and_flush)
        finally:
            case_id.reset(token)
