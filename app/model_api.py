"""OpenAI-compatible chat and embedding endpoints, configured independently."""

import json
import math
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx


class ModelResponseError(Exception):
    """An unusable response. Keep provider payloads out of the diagnostic."""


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

    async def _post(self, path: str, **params) -> dict:
        response = await self.client.post(
            f"{self.endpoint.base_url}/{path}",
            headers=self.endpoint.headers,
            json={"model": self.endpoint.model, **params},
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            raise ModelResponseError("Invalid provider JSON") from None
        if not isinstance(payload, dict):
            raise ModelResponseError("Expected a provider response object")
        return payload

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = await self._post("embeddings", input=texts)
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
        result = await self._post(
            "chat/completions", messages=messages, max_tokens=max_tokens,
            **{key: value for key, value in options.items() if value is not None},
        )
        try:
            choice = result["choices"][0]
            message = choice["message"]
        except (IndexError, KeyError, TypeError):
            raise ModelResponseError("Invalid chat response") from None
        if not isinstance(message, dict):
            raise ModelResponseError("Invalid chat message")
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
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ModelResponseError("Provider error in stream")
                for choice in chunk["choices"]:
                    if choice.get("finish_reason") not in (None, "stop") or choice["delta"].get("tool_calls"):
                        raise ModelResponseError("Incomplete streamed answer")
                    text = choice["delta"].get("content")
                    if text:
                        yield ChatEvent(text=text)
                if chunk.get("usage"):
                    yield ChatEvent(usage=chunk["usage"])
        raise ModelResponseError("Stream ended before [DONE]")
