"""Exercise the model contract with a read-only, synthetic tool."""

import asyncio
import json
import os
import re
import secrets
import sys
from time import perf_counter

import httpx

from .model_api import Endpoint, ModelAPI, ModelResponseError

STATUS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_service_status",
        "description": "Получить актуальное состояние указанного сервиса.",
        "parameters": {
            "type": "object",
            "properties": {"service_id": {"type": "string", "enum": ["upload", "auth", "search"]}},
            "required": ["service_id"],
            "additionalProperties": False,
        },
    },
}


def validate_call(message: dict) -> dict:
    calls = message.get("tool_calls") or []
    if message.get("role") != "assistant" or len(calls) != 1:
        raise ModelResponseError("Expected one tool call")
    call = calls[0]
    if call.get("type") != "function" or not isinstance(call.get("id"), str) or not call["id"]:
        raise ModelResponseError("Invalid tool call type or ID")
    function = call["function"]
    if function["name"] != STATUS_TOOL["function"]["name"]:
        raise ModelResponseError("Unexpected function")
    if json.loads(function["arguments"]) != {"service_id": "upload"}:
        raise ModelResponseError("Expected exactly service_id=upload")
    return call


async def show_resources(api: ModelAPI):
    """Read the current allocation from local Ollama, without sending API credentials."""
    url = httpx.URL(api.endpoint.base_url)
    local_hosts = {"ollama", "host.docker.internal", "localhost", "127.0.0.1", "::1"}
    if url.host not in local_hosts or url.port != 11434 or url.path != "/v1":
        return
    response = await api.client.get(url.join("/api/ps"))
    response.raise_for_status()
    for model in response.json()["models"]:
        if api.endpoint.model in (model.get("name"), model.get("model")):
            size = model["size"] / 1024**2
            vram = model["size_vram"] / 1024**2
            print(f"[Ollama] {api.endpoint.model} context={model['context_length']} "
                  f"size={size:.1f} MiB size_vram={vram:.1f} MiB")
            return
    raise ModelResponseError("Loaded model missing from Ollama /api/ps")


async def check_chat(api: ModelAPI, max_tokens: int):
    messages = [
        {"role": "system", "content": "Вызови инструмент для проверки. После получения результата "
         "ответь одним русским предложением. Укажи точный номер инцидента."},
        {"role": "user", "content": "Проверь сервис upload. Есть ли проблема и какой номер инцидента?"},
    ]
    start = perf_counter()
    message = await api.chat(messages, tools=[STATUS_TOOL], max_tokens=max_tokens)
    call = validate_call(message)
    print(f"[OK] {api.endpoint.model} get_service_status(upload) "
          f"tool_request_ms={(perf_counter() - start) * 1000:.1f}")

    # Create the value only after the first completion to test the return path.
    incident_id = f"INC-{100000 + secrets.randbelow(900000)}"
    result = {"service_id": "upload", "status": "degraded", "incident_id": incident_id}
    messages.extend([
        {"role": "assistant", "content": message.get("content"), "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
    ])
    parts = []
    usage = {}
    first_ms = None
    started = perf_counter()
    async for event in api.stream(messages, max_tokens=max_tokens):
        if event.usage:
            usage = event.usage
        if event.text:
            if first_ms is None and event.text.strip():
                first_ms = (perf_counter() - started) * 1000
            parts.append(event.text)
    total_ms = (perf_counter() - started) * 1000
    answer = "".join(parts)
    if first_ms is None or len(re.findall(r"[А-Яа-яЁё]{2,}", answer)) < 2:
        raise ModelResponseError("Expected an answer in Russian")
    if not re.search(rf"\b{incident_id}\b", answer):
        raise ModelResponseError("Missing incident ID from the tool result")
    print("[answer]", answer.replace(incident_id, "[ID]"))
    print(f"[OK] Russian text with tool result, chunks={len(parts)} "
          f"first_text_ms={first_ms:.1f} final_request_ms={total_ms:.1f}")
    if usage:
        print(f"[usage] final prompt_tokens={usage.get('prompt_tokens')} "
              f"completion_tokens={usage.get('completion_tokens')}")


async def run():
    async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"])) as client:
        embeddings = ModelAPI(client, Endpoint.from_env("EMBED"))
        started = perf_counter()
        vectors = await embeddings.embed(["Как проверить статус загрузки файлов?"])
        print(f"[OK] {embeddings.endpoint.model} dimensions={len(vectors[0])} "
              f"embedding_ms={(perf_counter() - started) * 1000:.1f}")
        await show_resources(embeddings)
        chat = ModelAPI(client, Endpoint.from_env("LLM"))
        await check_chat(chat, int(os.environ["SMOKE_MAX_TOKENS"]))
        await show_resources(chat)


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except ModelResponseError as exc:
        sys.exit(f"[FAIL] {exc}")
    except httpx.HTTPStatusError as exc:
        sys.exit(f"[FAIL] HTTP {exc.response.status_code}")
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, IndexError, TypeError, ValueError) as exc:
        sys.exit(f"[FAIL] {type(exc).__name__}")
