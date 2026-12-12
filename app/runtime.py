"""Per-request budgets and allowlisted measurements, shared by nested agent calls."""

import asyncio
import hashlib
import json
import os
import re
import time
import tomllib
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

LIMITS = tomllib.loads(Path(__file__).with_name("runtime.toml").read_text(encoding="utf-8"))
CURRENT = ContextVar("current_run", default=None)


class Limit(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def reason(exc):
    if isinstance(exc, Limit):
        return exc.code
    if isinstance(exc, asyncio.CancelledError):
        run = CURRENT.get()
        return "deadline" if run and run.expired() else "cancelled"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "provider_timeout"
    # No exception strings, request bodies, URLs, headers or provider messages.
    return type(exc).__name__


def trace_id():
    run = CURRENT.get()
    return run.id if run else uuid4()


def elapsed(start):
    return round((time.monotonic_ns() - start) / 1_000_000, 3)


def topics(text):
    # Return vocabulary labels only, never substrings from arbitrary input.
    lower = text.casefold()
    return [label for label, stems in {
        "upload": ("загруз", "файл"), "quota": ("размер", "лимит", "места", "миб", "гиб"),
        "account": ("тариф", "аккаунт"), "status": ("сбо", "статус", "проблем"),
        "ticket": ("обращен", "заявк"), "memory": ("запом", "памят", "просил"),
        "billing": ("плат", "счёт"), "auth": ("вход", "авторизац"),
        "greeting": ("здравств", "привет"),
    }.items() if any(s in lower for s in stems)]


def question(text):
    """Project a question onto a fixed vocabulary and typed file-size arguments."""
    amounts = re.findall(r"(?<![\w.-])(\d{1,6})\s*(миб|гиб)\b", text.casefold())
    snapshot(topics=topics(text), sizes=[{"value": int(n), "unit": unit} for n, unit in amounts[:4]],
             plans=[p for p in ("Starter", "Team", "Business") if p.casefold() in text.casefold()])


def snapshot(**fields):
    run = CURRENT.get()
    if run:
        run.context.update(fields)


def outcome(value, stop_reason=None):
    run = CURRENT.get()
    if run:
        run.outcome = value
        run.stop = stop_reason


class Run:
    def __init__(self, operation):
        self.id = uuid4()
        self.operation = operation
        self.user = None
        self.started_ns = time.time_ns()
        self.start = time.monotonic_ns()
        self.deadline = self.start + int(LIMITS["deadline_seconds"] * 1e9)
        self.spans = []
        self.parent = None
        self.context = {"limits": dict(LIMITS)}
        self.retries = self.llm_calls = self.embedding_calls = 0
        self.input_bytes = self.reserved_tokens = 0
        self.first_text_ms = self.events = self.outcome = self.stop = None
        self.completed = False

    def expired(self):
        return time.monotonic_ns() >= self.deadline

    def reserve(self, embedding, size, tokens):
        if self.expired():
            raise Limit("deadline")
        field = "embedding_calls" if embedding else "llm_calls"
        if getattr(self, field) >= LIMITS[field]:
            raise Limit(field)
        if self.input_bytes + size > LIMITS["input_bytes"]:
            raise Limit("input_bytes")
        if self.reserved_tokens + tokens > LIMITS["output_tokens"]:
            raise Limit("output_tokens")
        setattr(self, field, getattr(self, field) + 1)
        self.input_bytes += size
        self.reserved_tokens += tokens

    def result(self, status):
        duration = elapsed(self.start)
        limited = self.outcome == "limit_reached"
        failed = status >= 400 or self.outcome in {"failed", "tool_error", "invalid_format",
                                                  "invalid_evidence", "invalid_memory"}
        if self.outcome == "cancelled":
            state = "cancelled"
        elif limited:
            state = "limited"
        elif failed:
            state = "failed"
        else:
            state = "completed"
        models = [s for s in self.spans if s["kind"] in ("LLM", "EMBEDDING")]
        llms = [s for s in models if s["kind"] == "LLM"]
        known = all("usd" in s for s in models)
        cost = round(sum(s["usd"] for s in models), 10) if known else None
        provider = round(sum(s["provider_ms"] for s in models), 3)
        return {
            "operation": self.operation, "state": state, "outcome": self.outcome, "reason": self.stop,
            "http_status": status, "duration_ms": duration, "first_text_ms": self.first_text_ms,
            "model_provider_ms": provider, "other_ms": round(duration - provider, 3),
            "llm_calls": self.llm_calls, "embedding_calls": self.embedding_calls, "retries": self.retries,
            "input_bytes": self.input_bytes, "reserved_output_tokens": self.reserved_tokens,
            "llm_input_tokens": sum(s["input_tokens"] for s in llms),
            "llm_output_tokens": sum(s["output_tokens"] for s in llms),
            "usage_complete": all(s["usage_source"] == "provider" for s in models),
            "cost_usd": cost, "context": self.context, "spans": self.spans,
        }


@contextmanager
def span(name, kind="CHAIN", **fields):
    run = CURRENT.get()
    if run is None:
        yield fields
        return
    start = time.monotonic_ns()
    record = dict(name=name, kind=kind, parent=run.parent, start_ms=elapsed(run.start),
                  status="ok", **fields)
    run.parent = len(run.spans)
    run.spans.append(record)
    try:
        yield record
    except (Exception, asyncio.CancelledError, GeneratorExit) as exc:
        record.update(status="error", error=reason(exc))
        raise
    finally:
        record["duration_ms"] = elapsed(start)
        run.parent = record["parent"]


async def retry(exc, attempt):
    """At most one retry per operation and a shared cap across the entire turn."""
    run = CURRENT.get()
    if not run or attempt or run.retries >= LIMITS["retries"]:
        return False
    delay = LIMITS["retry_delay_seconds"]
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code != 429 and not 500 <= code < 600:
            return False
        after = exc.response.headers.get("retry-after", "0")
        if not after.isdecimal() or len(after) > 8:
            return False
        delay = max(delay, int(after))
    elif not isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)):
        return False
    if time.monotonic_ns() + delay * 1e9 >= run.deadline:
        return False
    with span("retry.wait", delay_s=delay, cause=reason(exc)):
        await asyncio.sleep(delay)
    run.retries += 1
    return True


def pricing(endpoint, embedding):
    """Optional prices are USD per million tokens, supplied for an exact model."""
    if urlsplit(endpoint.base_url).hostname in {"localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal"}:
        return {"cost_reason": "local_model"}
    config = os.getenv("EMBED_PRICING" if embedding else "LLM_PRICING")
    if not config:
        return {"cost_reason": "price_unconfigured"}
    try:
        rates = json.loads(config)
        source = urlsplit(rates["source"])
        if (rates["model"] != endpoint.model or source.scheme != "https" or not source.hostname
                or source.username or source.password or source.query or source.fragment):
            raise ValueError
        tariff = {"source": rates["source"], "date": date.fromisoformat(rates["date"]).isoformat()}
        for name in ("input", "output"):
            price = float(rates[name])
            if not isfinite(price) or price < 0:
                raise ValueError
            tariff[name] = price
        return {"usd_per_million": tariff}
    except (ValueError, TypeError, KeyError, AttributeError):
        return {"cost_reason": "invalid_price"}


def tokens(record, usage, size, output, embedding):
    fields = ("prompt_tokens",) if embedding else ("prompt_tokens", "completion_tokens")
    measured = isinstance(usage, dict) and all(type(usage.get(f)) is int and usage[f] >= 0 for f in fields)
    record.update(
        usage_source="provider" if measured else "estimated_bytes_div_3",
        input_tokens=usage["prompt_tokens"] if measured else (size + 2) // 3,
        output_tokens=usage.get("completion_tokens", 0) if measured and not embedding else (output + 2) // 3,
    )
    rates = record.get("usd_per_million")
    if rates:
        if record["status"] == "error" and not measured:
            record["cost_reason"] = "unknown_failed_attempt"
        else:
            record["usd"] = (rates["input"] * record["input_tokens"]
                             + rates["output"] * record["output_tokens"]) / 1e6


@contextmanager
def model_attempt(endpoint, payload, attempt):
    run = CURRENT.get()
    if run is None:
        yield {}
        return
    embedding = "input" in payload
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    limit = payload.get("max_tokens", 0)
    run.reserve(embedding, size, limit)
    prompt = payload.get("messages", [{}])[0].get("content", "") or ""
    name = "embedding" if embedding else "llm.plan" if payload.get("tools") else "llm.answer"
    with span(name, "EMBEDDING" if embedding else "LLM", model=endpoint.model,
              prompt_version=hashlib.sha256(prompt.encode()).hexdigest()[:16] if prompt else "none",
              max_tokens=limit, temperature=payload.get("temperature"), stream=payload.get("stream", False),
              response_format=(payload.get("response_format") or {}).get("type"),
              first_fragment_ms=None, attempt=attempt + 1, input_bytes=size,
              **pricing(endpoint, embedding)) as record:
        try:
            yield record
        except (Exception, asyncio.CancelledError, GeneratorExit):
            record["status"] = "error"
            raise
        finally:
            tokens(record, record.pop("_usage", None), size, record.pop("_output_bytes", 0), embedding)
