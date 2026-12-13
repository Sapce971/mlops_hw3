"""OpenAI-compatible chat and embedding endpoints, configured independently."""

import json
import math
import os
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

import httpx

from . import runtime


class ModelResponseError(Exception):
    """An unusable response. Keep provider payloads out of the diagnostic."""


class ModelOutputLimit(ModelResponseError):
    """The provider exhausted its generation limit."""


class StreamTruncated(ModelResponseError):
    """The transport closed without the final SSE marker."""


class InvalidStreamChunk(ModelResponseError):
    """A stream event did not satisfy the provider contract."""


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, prefix: str):
        return cls(
            os.environ[f"{prefix}_BASE_URL"].rstrip("/"),
            os.environ[f"{prefix}_MODEL"],
            os.getenv(f"{prefix}_API_KEY", ""),
        )

    @property
    def headers(self):
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}


@dataclass
class ChatEvent:
    text: str = ""
    usage: dict | None = None


class ModelAPI:
    def __init__(self, client: httpx.AsyncClient, endpoint: Endpoint):
        self.client = client
        self.endpoint = endpoint

    async def _post(self, path: str, payload: dict) -> dict:
        response = await self.client.post(
            f"{self.endpoint.base_url}/{path}",
            headers=self.endpoint.headers,
            json=payload,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            raise ModelResponseError("Invalid provider JSON") from None
        if not isinstance(payload, dict):
            raise ModelResponseError("Expected a provider response object")
        return payload

    async def _complete(self, path, **params):
        payload = {"model": self.endpoint.model, **params}
        attempt = 0
        while True:
            try:
                with runtime.model_attempt(self.endpoint, payload, attempt) as info:
                    start = time.monotonic_ns()
                    try:
                        result = await self._post(path, payload)
                    finally:
                        info["provider_ms"] = runtime.elapsed(start)
                    info["_usage"] = result.get("usage")
                    if path == "embeddings":
                        return self._vectors(result, params["input"])
                    message = self._message(result)
                    info["_output_bytes"] = len(json.dumps(message, ensure_ascii=False).encode())
                    return message
            except httpx.HTTPError as exc:
                if not await runtime.retry(exc, attempt):
                    raise
                attempt += 1

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._complete("embeddings", input=texts) if texts else []

    @staticmethod
    def _vectors(result, texts):
        try:
            items = sorted(result["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError):
            raise ModelResponseError("Invalid embedding response") from None
        if [item["index"] for item in items] != list(range(len(texts))):
            raise ModelResponseError("Missing or duplicated embedding index")
        for vector in vectors:
            if not isinstance(vector, list) or not vector or len(vector) != len(vectors[0]):
                raise ModelResponseError("Inconsistent embedding dimensions")
            if not any(vector) or not all(type(v) in (int, float) and math.isfinite(v) for v in vector):
                raise ModelResponseError("Invalid or zero embedding")
        return vectors

    async def chat(
        self, messages: list[dict], *, max_tokens: int, tools: list[dict] | None = None,
        response_format: dict | None = None, temperature: float | None = None,
    ) -> dict:
        options = {"tools": tools, "response_format": response_format, "temperature": temperature}
        return await self._complete(
            "chat/completions", messages=messages, max_tokens=max_tokens,
            **{key: value for key, value in options.items() if value is not None},
        )

    @staticmethod
    def _message(result):
        try:
            choice = result["choices"][0]
            message = choice["message"]
        except (IndexError, KeyError, TypeError):
            raise ModelResponseError("Invalid chat response") from None
        if not isinstance(message, dict):
            raise ModelResponseError("Invalid chat message")
        if choice.get("finish_reason") == "length":
            raise ModelOutputLimit("Chat completion truncated")
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            raise ModelResponseError("Incomplete chat completion")
        return message

    async def stream(self, messages: list[dict], *, max_tokens: int,
                     response_format: dict | None = None, temperature: float | None = None
                     ) -> AsyncIterator[ChatEvent]:
        """Stream visible answer text and usage separately from reasoning and role events."""
        payload = {
            "model": self.endpoint.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if temperature is not None:
            payload["temperature"] = temperature
        attempt = 0
        while True:
            received = False
            try:
                with runtime.model_attempt(self.endpoint, payload, attempt) as info:
                    start = time.monotonic_ns()
                    # Time spent consuming a yielded chunk (validation, SSE backpressure)
                    # is not time waiting for the provider.
                    consume_ns = 0
                    try:
                        async with aclosing(self._events(payload)) as stream:
                            async for event in stream:
                                if event.text:
                                    received = True
                                    if info.get("first_fragment_ms") is None and event.text.strip():
                                        info["first_fragment_ms"] = runtime.elapsed(start)
                                    info["_output_bytes"] = info.get("_output_bytes", 0) + len(event.text.encode())
                                if event.usage:
                                    info["_usage"] = event.usage
                                before = time.monotonic_ns()
                                try:
                                    yield event
                                finally:
                                    consume_ns += time.monotonic_ns() - before
                    finally:
                        info["provider_ms"] = runtime.elapsed(start + consume_ns)
                return
            except httpx.HTTPError as exc:
                # Never restart a JSON object once its prefix reached the parser.
                if received or not await runtime.retry(exc, attempt):
                    raise
                attempt += 1

    async def _events(self, payload):
        async with self.client.stream(
            "POST", f"{self.endpoint.base_url}/chat/completions",
            headers=self.endpoint.headers, json=payload,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise ModelResponseError("Provider error in stream")
                    for choice in chunk["choices"]:
                        if choice.get("finish_reason") == "length":
                            raise ModelOutputLimit("Streamed completion truncated")
                        if choice.get("finish_reason") not in (None, "stop") or choice["delta"].get("tool_calls"):
                            raise InvalidStreamChunk("Incomplete streamed answer")
                        text = choice["delta"].get("content")
                        if text:
                            if not isinstance(text, str):
                                raise InvalidStreamChunk("Invalid streamed content")
                            yield ChatEvent(text=text)
                    if chunk.get("usage"):
                        yield ChatEvent(usage=chunk["usage"])
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    raise InvalidStreamChunk("Invalid stream chunk") from exc
        raise StreamTruncated("Stream ended before [DONE]")
