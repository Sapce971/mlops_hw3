"""Offline contract tests for a change of provider and incomplete responses."""

import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import httpx

from app.model_api import Endpoint, InvalidStreamChunk, ModelAPI, ModelOutputLimit, ModelResponseError, StreamTruncated
from app.smoke import check_chat, validate_call


def tool_message(arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "get_service_status", "arguments": json.dumps(arguments)},
        }],
    }


class ModelContract(unittest.IsolatedAsyncioTestCase):
    async def test_stream_failure_reasons_are_distinct_and_safe(self):
        from app import runtime
        for body, error in (('data: {"choices":[{"finish_reason":"length","delta":{}}]}', ModelOutputLimit),
                            ("data: private-invalid-json", InvalidStreamChunk),
                            ('data: {"choices":[]}', StreamTruncated)):
            with self.subTest(error=error):
                transport = httpx.MockTransport(lambda req: httpx.Response(200, text=body))
                async with httpx.AsyncClient(transport=transport) as client:
                    api = ModelAPI(client, Endpoint("http://localhost", "mock"))
                    with self.assertRaises(error) as raised:
                        [event async for event in api.stream([], max_tokens=4)]
                    self.assertEqual(runtime.reason(raised.exception), error.__name__)

    async def test_rag_json_mode_without_tools_and_malformed_responses(self):
        def respond(request):
            body = json.loads(request.content)
            if request.url.path.endswith("/embeddings"):
                return httpx.Response(200, json={"data": [{"index": 0, "embedding": ["invalid"]}]})
            self.assertNotIn("tools", body)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(body["temperature"], 0)
            return httpx.Response(200, json={"choices": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            api = ModelAPI(client, Endpoint("https://example.invalid/v1", "mock-model"))
            with self.assertRaises(ModelResponseError):
                await api.chat([{"role": "user", "content": "Вопрос"}], max_tokens=128,
                               response_format={"type": "json_object"}, temperature=0)
            with self.assertRaises(ModelResponseError):
                await api.embed(["Вопрос"])

    async def test_independent_providers_and_tool_round_trip(self):
        settings = {
            "LLM_BASE_URL": "https://chat.example.invalid/openai/v1/",
            "LLM_MODEL": "mock-chat",
            "LLM_API_KEY": "chat-test-key",
            "EMBED_BASE_URL": "https://vectors.example.invalid/v1",
            "EMBED_MODEL": "mock-embed",
            "EMBED_API_KEY": "embed-test-key",
        }

        def respond(request):
            self.assertEqual(request.method, "POST")
            body = json.loads(request.content)
            if request.url.host == "vectors.example.invalid":
                self.assertEqual(request.url.path, "/v1/embeddings")
                self.assertEqual(request.headers["Authorization"], "Bearer embed-test-key")
                self.assertEqual(body, {"model": "mock-embed", "input": ["запрос", "ответ"]})
                return httpx.Response(200, json={"data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]})

            self.assertEqual(str(request.url), "https://chat.example.invalid/openai/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer chat-test-key")
            self.assertEqual(body["model"], "mock-chat")
            if not body.get("stream"):
                self.assertEqual(body["tools"][0]["function"]["name"], "get_service_status")
                message = tool_message({"service_id": "upload"})
                return httpx.Response(200, json={"choices": [
                    {"message": message, "finish_reason": "tool_calls"},
                ]})

            assistant, result = body["messages"][-2:]
            self.assertEqual(assistant["tool_calls"][0]["id"], "call-1")
            self.assertEqual(result["role"], "tool")
            self.assertEqual(result["tool_call_id"], "call-1")
            incident_id = json.loads(result["content"])["incident_id"]
            deltas = [{"role": "assistant"}, {"content": "Ошибка загрузки "}, {"content": incident_id}]
            stream = "".join(
                "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"
                for delta in deltas
            )
            return httpx.Response(200, text=stream + "data: [DONE]\n\n")

        with patch.dict(os.environ, settings):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                api = ModelAPI(client, Endpoint.from_env("EMBED"))
                vectors = await api.embed(["запрос", "ответ"])
                self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
                output = StringIO()
                with redirect_stdout(output):
                    await check_chat(ModelAPI(client, Endpoint.from_env("LLM")), max_tokens=256)
                self.assertIn("Ошибка загрузки [ID]", output.getvalue())

    def test_reject_unexpected_arguments(self):
        with self.assertRaises(ModelResponseError):
            validate_call(tool_message({"service_id": "upload", "tenant_id": "other"}))

    async def test_stream_separates_text_and_usage(self):
        def respond(request):
            return httpx.Response(200, text=(
                'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                'data: {"choices":[{"delta":{"reasoning":"internal"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Ответ"}}]}\n\n'
                'data: {"choices":[],"usage":{"completion_tokens":5}}\n\n'
                'data: [DONE]\n\n'
            ))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            api = ModelAPI(client, Endpoint("http://localhost/v1", "mock-chat"))
            messages = [{"role": "user", "content": "Привет"}]
            events = [event async for event in api.stream(messages, max_tokens=32)]
            self.assertEqual([event.text for event in events], ["Ответ", ""])
            self.assertEqual(events[-1].usage, {"completion_tokens": 5})

    async def test_truncated_stream_and_no_key(self):
        def respond(request):
            self.assertNotIn("Authorization", request.headers)
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"часть"}}]}\n\n')

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            api = ModelAPI(client, Endpoint("http://localhost/v1", "mock-chat"))
            stream = api.stream([{"role": "user", "content": "Привет"}], max_tokens=32)
            self.assertEqual((await anext(stream)).text, "часть")
            with self.assertRaisesRegex(ModelResponseError, "DONE"):
                await anext(stream)
