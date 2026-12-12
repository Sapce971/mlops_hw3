"""Measure ASGI delivery and export only the sanitised per-request record."""

import asyncio
import json
import logging
import os
import re
from secrets import token_bytes

import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.trace.v1.trace_pb2 import Status
from psycopg.types.json import Jsonb
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import runtime
from .auth import bearer, token_user
from .storage import async_session

logger = logging.getLogger(__name__)


def attribute(span, key, value):
    field = span.attributes.add(key=key).value
    if type(value) is int:
        field.int_value = value
    elif type(value) is float:
        field.double_value = value
    elif type(value) is bool:
        field.bool_value = value
    else:
        field.string_value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def otlp(run, record, project):
    batch = ExportTraceServiceRequest()
    resource = batch.resource_spans.add()
    attribute(resource.resource, "service.name", "nimbusdesk-agent")
    attribute(resource.resource, "openinference.project.name", project)
    scope = resource.scope_spans.add()
    scope.scope.name = "nimbusdesk"

    def create(name, kind, start, duration, parent, failed, fields):
        begin = run.started_ns + int(start * 1e6)
        span = scope.spans.add(trace_id=run.id.bytes, span_id=token_bytes(8), name=name,
                               start_time_unix_nano=begin, end_time_unix_nano=begin + int(duration * 1e6))
        if parent:
            span.parent_span_id = parent
        span.status.code = Status.STATUS_CODE_ERROR if failed else Status.STATUS_CODE_OK
        attribute(span, "openinference.span.kind", kind)
        for key, value in fields.items():
            if value is not None:
                attribute(span, "nimbus." + key, value)
        return span

    root = create(run.operation, "AGENT", 0, record["duration_ms"], None, record["state"] != "completed",
                  {k: v for k, v in record.items() if k not in ("spans", "context")})
    attribute(root, "input.value", record["context"])
    attribute(root, "input.mime_type", "application/json")
    attribute(root, "output.value", record["outcome"] or record["state"])
    ids = []
    for row in record["spans"]:
        parent = row["parent"]
        child = create(row["name"], row["kind"], row["start_ms"], row["duration_ms"],
                       root.span_id if parent is None else ids[parent], row["status"] == "error", row)
        ids.append(child.span_id)
        if row["kind"] == "LLM":
            attribute(child, "llm.model_name", row["model"])
            attribute(child, "llm.token_count.prompt", row["input_tokens"])
            attribute(child, "llm.token_count.completion", row["output_tokens"])
        elif row["kind"] == "TOOL":
            attribute(child, "tool.name", row["name"])
    return batch.SerializeToString()


async def export(run, record, project):
    async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
        response = await client.post(os.environ["PHOENIX_URL"].rstrip("/") + "/v1/traces",
                                     content=otlp(run, record, project),
                                     headers={"Content-Type": "application/x-protobuf"})
        response.raise_for_status()


async def publish(run, scenario, status):
    if not run.user:
        return
    record = run.result(status)
    # Neither sink can change a response already delivered. A local copy survives
    # a collector outage. Disposable scenarios export only when explicitly enabled.
    try:
        async with asyncio.timeout(3), async_session(scenario) as db:
            await db.execute("INSERT INTO request_metrics (trace_id, user_id, details) VALUES (%s, %s, %s)",
                             (run.id, run.user, Jsonb(record)))
    except Exception as exc:
        logger.warning("Metrics unavailable (%s)", type(exc).__name__)
    project = "nimbusdesk" if scenario is None else os.getenv("TRACE_TEST_PROJECT")
    if project:
        try:
            async with asyncio.timeout(3):
                await export(run, record, project)
        except Exception as exc:
            logger.warning("Phoenix unavailable (%s)", type(exc).__name__)


def operation(scope):
    if scope["type"] != "http" or scope["method"] not in ("POST", "PUT"):
        return None
    path = scope["path"]
    match = re.fullmatch(r"/dialogs/[^/]+/(messages|messages/stream|confirm)", path)
    if match:
        return "agent." + match[1].replace("/", ".")
    if path == "/knowledge/ask":
        return "knowledge.ask"
    if path == "/memory/search":
        return "memory.search"
    if path == "/memory" or path.startswith("/memory/"):
        return "memory.write"


class Monitor:
    """Bound work from ASGI entry, including model calls, backoff and streaming."""

    def __init__(self, app, scenario):
        self.app = app
        self.scenario = scenario
        self.slots = asyncio.Semaphore(runtime.LIMITS["parallel"])

    async def __call__(self, scope, receive, send):
        name = operation(scope)
        if not name:
            return await self.app(scope, receive, send)
        run = runtime.Run(name)
        token = runtime.CURRENT.set(run)
        status = None
        ended = False
        transfer = None

        async def measured(message):
            nonlocal status, ended, transfer
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"].append((b"x-trace-id", str(run.id).encode()))
            if message["type"] == "http.response.body":
                if transfer is None:
                    transfer = dict(name="response", kind="CHAIN", parent=None, status="ok",
                                    start_ms=runtime.elapsed(run.start), bytes=0, send_ms=0)
                    run.spans.append(transfer)
                transfer["bytes"] += len(message.get("body", b""))
                before = runtime.elapsed(run.start)
                await send(message)
                sent = runtime.elapsed(run.start)
                transfer["send_ms"] = round(transfer["send_ms"] + sent - before, 3)
                ended = not message.get("more_body")
                if run.events is None and run.completed and message.get("body") and status == 200:
                    run.first_text_ms = sent
            else:
                await send(message)

        try:
            if self.slots.locked():
                # Authenticate before attributing a rejected request to a user.
                request = Request(scope)
                try:
                    token_user(request, await bearer(request))
                except HTTPException as exc:
                    return await JSONResponse({"detail": exc.detail}, exc.status_code,
                                              headers=exc.headers)(scope, receive, measured)
                runtime.outcome("limit_reached", "parallel")
                return await JSONResponse({"detail": "Agent busy"}, 429)(scope, receive, measured)
            async with self.slots, asyncio.timeout(runtime.LIMITS["deadline_seconds"]):
                await self.app(scope, receive, measured)
        except TimeoutError:
            runtime.outcome("limit_reached", "deadline")
            if status is None:
                await JSONResponse({"detail": "Request deadline exceeded"}, 504)(scope, receive, measured)
            elif not ended and run.events:
                try:
                    async with asyncio.timeout(1):
                        await run.events.emit("error", state="failed", code="deadline", trace_id=run.id)
                        await measured({"type": "http.response.body", "body": b""})
                except (TimeoutError, OSError):
                    pass
        except asyncio.CancelledError:
            runtime.outcome("cancelled")
            raise
        finally:
            runtime.CURRENT.reset(token)
            run.events = None
            if transfer:
                transfer["duration_ms"] = round(runtime.elapsed(run.start) - transfer["start_ms"], 3)
                if not ended:
                    transfer["status"] = "error"
            await publish(run, self.scenario, status or 500)
