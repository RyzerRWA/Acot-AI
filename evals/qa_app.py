"""Run the real ACOT streaming endpoint with the model and write jobs disabled."""

import os
import sys
from functools import wraps
from inspect import iscoroutinefunction
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["ACOT_PERSIST_SESSIONS"] = "0"

import api
import run
from fastapi.responses import JSONResponse
from app.answers import advice_turn, buyer_brief, finance_calc, project_facts
from app.retrieval import propai_catalog

sys.path.append(os.environ["ACOT_EVAL_OTEL_PACKAGES"])

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor


provider = TracerProvider(resource=Resource.create({
    "service.name": "acot-local-qa",
    "openinference.project.name": os.environ["ACOT_EVAL_PROJECT"],
}))
provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(
    endpoint=f"http://127.0.0.1:{int(os.environ['ACOT_EVAL_PHOENIX_PORT'])}/v1/traces", timeout=5,
)))
tracer = provider.get_tracer("acot.local-eval")

api._api_components = {
    "conversation_memory": None,
    "hybrid_retriever": None,
    "context_builder": None,
    "investment_analyzer": None,
    "rag_chain": None,
    "query_planner": SimpleNamespace(_llm_client=None),
}
api.market_refresh.start_schedule = lambda: None


def record_result(span, result):
    span.set_attribute("acot.returned_result", bool(result))
    if isinstance(result, tuple) and result and isinstance(result[0], list):
        span.set_attribute("acot.project_count", len(result[0]))
    if not isinstance(result, dict):
        return
    if isinstance(result.get("sales"), list):
        span.set_attribute("acot.sale_count", len(result["sales"]))
    if result.get("question_type"):
        span.set_attribute("acot.question_type", result["question_type"])
    if result.get("advice_kind"):
        span.set_attribute("acot.advice_kind", result["advice_kind"])
    for key, value in (result.get("meta") or {}).get("timing_ms", {}).items():
        if isinstance(value, (int, float, str)):
            span.set_attribute(f"acot.timing.{key}", value)


def record_filters(span, name, args, kwargs):
    if name == "latest_sales":
        fields = {key: kwargs.get(key) for key in ("place", "bedrooms", "months", "catalog_place_level")}
    elif name == "browse_projects_near_budget" and args:
        fields = {key: args[0].get(key) for key in ("communities", "bedrooms", "developers", "max_price")}
    else:
        return
    for key, value in fields.items():
        if value is not None:
            span.set_attribute(f"acot.filter.{key}", value)


def instrument(module, name, kind):
    original = getattr(module, name)
    attributes = {"openinference.span.kind": kind}
    label = name.lstrip("_")
    if iscoroutinefunction(original):
        @wraps(original)
        async def wrapped(*args, **kwargs):
            with tracer.start_as_current_span(label, attributes=attributes) as span:
                result = await original(*args, **kwargs)
                record_result(span, result)
                return result
    else:
        @wraps(original)
        def wrapped(*args, **kwargs):
            with tracer.start_as_current_span(label, attributes=attributes) as span:
                record_filters(span, name, args, kwargs)
                result = original(*args, **kwargs)
                record_result(span, result)
                return result
    setattr(module, name, wrapped)


for module, name, kind in (
    (run, "_prepare_acot_turn_inner", "CHAIN"),
    (run, "_route_market_turn", "CHAIN"),
    (run, "_dialogue_followup_turn", "CHAIN"),
    (run, "_finalize_acot_turn", "CHAIN"),
    (buyer_brief, "answer_buyer_brief", "TOOL"),
    (finance_calc, "verified_finance_answer", "TOOL"),
    (advice_turn, "live_vacancy_answer", "TOOL"),
    (project_facts, "reconcile_project_card", "TOOL"),
    (propai_catalog, "latest_sales", "RETRIEVER"),
    (propai_catalog, "browse_projects_near_budget", "RETRIEVER"),
    (propai_catalog, "project_documents_for_question", "RETRIEVER"),
    (propai_catalog, "sales_on_project_dates", "RETRIEVER"),
):
    instrument(module, name, kind)


async def app(scope, receive, send):
    if scope["type"] == "http" and scope["path"] == "/qa-health":
        response = JSONResponse({"project": os.environ["ACOT_EVAL_PROJECT"], "model_enabled": False})
        await response(scope, receive, send)
        return
    if scope["type"] != "http" or scope["path"] != "/api/ask/stream":
        await api.app(scope, receive, send)
        return
    case = dict(scope["headers"]).get(b"x-acot-qa-case", b"unlabeled").decode("ascii", errors="replace")
    with tracer.start_as_current_span("ACOT stream", attributes={
        "openinference.span.kind": "CHAIN",
        "acot.qa.case": case,
    }) as span:
        async def traced_send(message):
            if message["type"] == "http.response.start":
                span.set_attribute("http.status_code", message["status"])
            if message.get("body", b"").startswith(b"data: "):
                body = message["body"]
                if body.startswith(b'data: {"type": "error"'):
                    span.set_status(trace.StatusCode.ERROR, "SSE error")
            await send(message)

        await api.app(scope, receive, traced_send)
