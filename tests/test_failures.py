"""Inject failures at HTTP boundaries while keeping real authentication and SQL."""

import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from app import domain, runtime, telemetry
from app.agent import create_app, domain_client
from app.metrics import summarize
from app.model_api import ModelAPI
from app.seed import isolated_scenario, seed
from app.storage import connect
from test_agent import DRAFT, auth, call, invoke
from test_streaming import PREFIX, SEARCH, frames

PRIVATE = "private-marker-453"
HELLO = {"content": "GREETING"}


def completion(message):
    return httpx.Response(200, json={
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 21, "completion_tokens": 3},
    })


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(runtime.LIMITS, retry_delay_seconds=0))
        self.scenario = self.enterContext(isolated_scenario())
        with patch.object(ModelAPI, "embed", side_effect=lambda texts: [
                [1., 0.] if "Размер загружаемого файла" in t else [0., 1.] for t in texts]):
            seed(self.scenario, index=True)
        self.app = create_app(self.scenario)
        self.client = self.enterContext(TestClient(self.app, headers=auth("alice")))
        self.path = "/dialogs/" + self.client.post("/dialogs").raise_for_status().json()["dialog_id"]
        self.calls = []
        self.responses = []

        async def provider(request):
            self.calls.append(request.url.path)
            if request.url.path.endswith("/embeddings"):
                return httpx.Response(200, json={"data": [{"embedding": [1., 0.], "index": 0}],
                                                 "usage": {"prompt_tokens": 8}})
            result = self.responses.pop(0)
            if isinstance(result, Exception):
                raise result
            if callable(result):
                return await result()
            return result

        # Both SSE and JSON use the default HTTP transport for inference only.
        # Domain calls still reach the isolated ASGI app and its database.
        self.enterContext(patch.object(httpx.AsyncHTTPTransport, "handle_async_request",
                                       httpx.MockTransport(provider).handle_async_request))

    def post(self, key="request", stream=False):
        return self.client.post(self.path + ("/messages/stream" if stream else "/messages"),
                                json={"query": "Привет " + PRIVATE}, headers={"Idempotency-Key": key})

    def record(self, response):
        trace_id = response.headers["x-trace-id"]
        result = self.client.get("/traces/" + trace_id).raise_for_status().json()
        self.assertEqual(result["trace_id"], trace_id)
        self.assertNotIn(PRIVATE, str(result))
        self.assertNotIn(auth("alice")["Authorization"].split()[-1], str(result))
        return result["details"]

    def test_transient_model_errors_and_replay(self):
        for n, error in enumerate((httpx.Response(429), httpx.Response(503), httpx.ReadTimeout(PRIVATE))):
            with self.subTest(n=n):
                self.responses.extend([error, completion(HELLO)])
                response = self.post(str(n)).raise_for_status()
                row = self.record(response)
                self.assertEqual(response.json()["trace_id"], response.headers["x-trace-id"])
                self.assertEqual(row["state"], "completed")
                self.assertEqual((row["retries"], row["llm_calls"]), (1, 2))
                steps = [s for s in row["spans"] if s["kind"] == "LLM"]
                self.assertEqual([s["attempt"] for s in steps], [1, 2])
                self.assertEqual([s["status"] for s in steps], ["error", "ok"])
                self.assertIsNone(steps[1]["first_fragment_ms"])
                self.assertEqual(steps[1]["input_tokens"], 21)
                self.assertEqual(steps[1]["output_tokens"], 3)
                self.assertGreater(row["first_text_ms"], 0)
                again = self.post(str(n))
                self.assertEqual(again.json(), response.json())
                replay = self.record(again)
                self.assertEqual(replay["llm_calls"], 0)
                self.assertEqual(replay["context"]["original_trace_id"], response.json()["trace_id"])

    def test_finite_retry_and_deadline_aware_backoff(self):
        self.responses = [httpx.Response(500), httpx.Response(502),
                          httpx.Response(429, headers={"Retry-After": "3600"}), httpx.Response(400)]
        for key, count in [("first", 2), ("long", 1), ("bad", 1)]:
            response = self.post(key)
            self.assertEqual(response.status_code, 502)
            row = self.record(response)
            self.assertEqual((row["state"], row["llm_calls"]), ("failed", count))
            self.assertIsNone(row["first_text_ms"])
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.client.get(self.path + "/messages").json(), [])

    def test_deadline_interrupts_running_llm_and_stream(self):
        async def hang():
            await asyncio.Event().wait()

        self.responses = [hang, hang]
        with patch.dict(runtime.LIMITS, deadline_seconds=0.45):
            response = self.post()
            self.assertEqual(response.status_code, 504)
            self.assertEqual(self.record(response)["reason"], "deadline")
            response = self.post("stream", stream=True)
            events = list(frames(response.text))
            self.assertEqual(events[-1][1], "error")
            self.assertEqual(events[-1][2]["code"], "deadline")
            row = self.record(response)
            self.assertEqual(row["state"], "limited")
            self.assertIsNone(row["first_text_ms"])
        states = self.client.get(self.path + "/requests").json()
        self.assertEqual([r["state"] for r in states], ["failed", "failed"])
        self.assertEqual(states[-1]["trace_id"], response.headers["x-trace-id"])
        self.assertEqual(self.client.get(self.path + "/messages").json(), [])

    def test_budgets_reject_before_inference(self):
        for key in ("llm_calls", "input_bytes", "output_tokens"):
            with self.subTest(key=key), patch.dict(runtime.LIMITS, {key: 0}):
                response = self.post(key)
                self.assertEqual(response.status_code, 422)
                row = self.record(response)
                self.assertEqual((row["state"], row["reason"]), ("limited", key))
        self.assertFalse(self.calls)
        with patch.dict(runtime.LIMITS, llm_calls=1):
            self.responses = [httpx.Response(503)]
            self.assertEqual(self.record(self.post("limit"))["state"], "limited")
            self.assertEqual(len(self.calls), 1)

    def test_shared_retry_cap_includes_generation(self):
        with patch.dict(runtime.LIMITS, retries=1):
            self.responses = [httpx.Response(503), completion(SEARCH), httpx.Response(429)]
            row = self.record(self.post(stream=True))
        self.assertEqual((row["state"], row["retries"], row["llm_calls"]), ("failed", 1, 3))
        self.assertEqual(row["embedding_calls"], 1)
        self.assertIsNone(row["first_text_ms"])
        self.assertFalse(self.responses)

    def test_retry_before_first_fragment_and_estimated_usage(self):
        answer = PREFIX + ' предел 1024 МиБ."}'
        chunk = json.dumps({"choices": [{"delta": {"content": answer}}]})
        self.responses = [completion(SEARCH), httpx.ReadTimeout(PRIVATE),
                          httpx.Response(200, text="data: " + chunk + "\n\ndata: [DONE]\n\n")]
        response = self.post(stream=True)
        events = list(frames(response.text))
        self.assertEqual(events[-1][1], "done")
        row = self.record(response)
        self.assertEqual(row["state"], "completed")
        self.assertEqual(row["retries"], 1)
        self.assertFalse(row["usage_complete"])
        last = [step for step in row["spans"] if step["kind"] == "LLM"][-1]
        self.assertEqual(last["usage_source"], "estimated_bytes_div_3")
        self.assertGreater(last["output_tokens"], 0)

    def test_parallel_limit_releases_slot(self):
        started, release = Event(), Event()

        async def pause():
            started.set()
            await asyncio.to_thread(release.wait, 5)
            return completion(HELLO)

        self.responses = [pause, completion(HELLO)]
        with patch.dict(runtime.LIMITS, parallel=1):
            app = create_app(self.scenario)
            original = self.client
            with TestClient(app, headers=auth("alice")) as self.client, ThreadPoolExecutor(1) as pool:
                work = pool.submit(self.post)
                try:
                    self.assertTrue(started.wait(3))
                    busy = self.post("busy")
                    self.assertEqual(busy.status_code, 429)
                    self.assertEqual(self.record(busy)["reason"], "parallel")
                finally:
                    release.set()
                self.assertEqual(work.result().status_code, 200)
                self.assertEqual(self.post("after").status_code, 200)
            self.client = original

    def test_index_outage_and_invalid_tool(self):
        self.responses = [completion(SEARCH), completion(invoke(call("get_account", user_id=PRIVATE)))]
        with connect(self.scenario) as db:
            db.execute("DELETE FROM knowledge_index")
        response = self.post()
        self.assertEqual(response.status_code, 503)
        row = self.record(response)
        self.assertEqual(row["state"], "failed")
        self.assertEqual(row["llm_calls"], 1)
        self.assertTrue(any(s["name"] == "knowledge.search" and s["status"] == "error"
                            for s in row["spans"]))
        invalid = self.record(self.post("invalid"))
        self.assertEqual(invalid["reason"], "invalid_arguments")
        self.assertFalse(any(s["kind"] == "TOOL" for s in invalid["spans"]))

    def test_http_errors_do_not_retry_drafts(self):
        calls = []

        def unavailable(request):
            calls.append(request.method)
            return httpx.Response(503, text=PRIVATE)

        async def stub():
            async with httpx.AsyncClient(transport=httpx.MockTransport(unavailable),
                                         base_url="http://test") as client:
                yield client

        self.app.dependency_overrides[domain_client] = stub
        self.responses = [completion(invoke(call("get_account"))),
                          completion(invoke(call("create_ticket", **DRAFT)))]
        failed = self.record(self.post())
        self.assertEqual((failed["retries"], failed["reason"]), (1, "domain_unavailable"))
        draft = self.record(self.post("draft"))
        self.assertEqual(draft["retries"], 0)
        self.assertEqual(calls, ["GET", "GET", "POST"])

    def test_lost_response_after_domain_commit(self):
        self.responses = [completion(invoke(call("create_ticket", **DRAFT)))]
        draft = self.post().raise_for_status().json()["proposal"]
        calls = []
        transport = httpx.ASGITransport(app=domain.create_app(self.scenario))

        def count():
            with connect(self.scenario) as db:
                return db.execute("SELECT count(*) FROM tickets").fetchone()[0]

        before = count()

        async def lost(request):
            response = await transport.handle_async_request(request)
            await response.aread()
            calls.append((request.headers["Idempotency-Key"], response.json()["ticket_id"]))
            if len(calls) == 1:
                self.assertEqual(count(), before + 1)
                raise httpx.ReadError(PRIVATE)
            return response

        async def stub():
            async with httpx.AsyncClient(transport=httpx.MockTransport(lost), base_url="http://test",
                                         headers=auth("alice")) as client:
                yield client

        self.app.dependency_overrides[domain_client] = stub
        result = self.client.post(self.path + "/confirm", headers={"Idempotency-Key": "same-key"},
                                  json={"proposal_id": draft["proposal_id"]}).raise_for_status()
        self.assertEqual(calls, [("same-key", result.json()["ticket"]["ticket_id"])] * 2)
        self.assertEqual(count(), before + 1)
        self.assertEqual(self.record(result)["retries"], 1)

    def test_stream_error_after_prefix_has_no_retry(self):
        class Broken(httpx.AsyncByteStream):
            async def __aiter__(self):
                content = {"choices": [{"delta": {"content": PREFIX}}]}
                yield ("data: " + json.dumps(content) + "\n\n").encode()
                raise httpx.ReadError(PRIVATE)

        self.responses = [completion(SEARCH), httpx.Response(200, stream=Broken())]
        response = self.post(stream=True)
        events = list(frames(response.text))
        self.assertEqual(events[-1][1], "error")
        row = self.record(response)
        self.assertEqual((row["llm_calls"], row["retries"], row["state"]), (2, 0, "failed"))
        generation = next(s for s in row["spans"] if s["name"] == "llm.answer")
        self.assertLessEqual(generation["first_fragment_ms"] + generation["start_ms"], row["first_text_ms"])
        self.assertEqual(self.client.get(self.path + "/messages").json(), [])

    def test_safe_otlp_and_trace_ownership(self):
        batches = []

        async def receive(run, record, project):
            batches.append(telemetry.otlp(run, record, project))

        self.client.post("/memory", json={"memory_key": "note", "value": PRIVATE}).raise_for_status()
        self.responses = [completion(HELLO)]
        with patch.dict(os.environ, TRACE_TEST_PROJECT="offline"), patch.object(telemetry, "export", receive):
            response = self.post().raise_for_status()
        trace_id = response.json()["trace_id"]
        self.assertEqual(self.client.get("/traces/" + trace_id, headers=auth("boris")).status_code, 404)
        self.assertNotIn(PRIVATE.encode(), batches[0])
        self.assertNotIn(auth("alice")["Authorization"].split()[-1].encode(), batches[0])
        packet = ExportTraceServiceRequest.FromString(batches[0])
        spans = packet.resource_spans[0].scope_spans[0].spans
        self.assertEqual({s.trace_id.hex() for s in spans}, {trace_id.replace("-", "")})
        self.assertTrue({"history", "memory", "llm.plan", "persist", "response"} <= {s.name for s in spans})
        self.assertIn(b"greeting", batches[0])
        memory = next(s for s in spans if s.name == "memory")
        self.assertTrue(all(s.parent_span_id == (memory.span_id if s.name == "embedding" else spans[0].span_id)
                            for s in spans[1:]))

    def test_cloud_cost_and_collector_outage(self):
        prices = {"model": "external", "source": "https://example.invalid/price", "date": "2026-01-01",
                  "input": 1, "output": 3}
        self.responses = [completion(HELLO)]
        with patch.dict(os.environ, LLM_BASE_URL="https://example.invalid/v1", LLM_MODEL="external",
                        LLM_PRICING=json.dumps(prices), TRACE_TEST_PROJECT="offline"), \
                patch.object(telemetry, "export", side_effect=httpx.ConnectError(PRIVATE)):
            row = self.record(self.post().raise_for_status())
        self.assertEqual(row["cost_usd"], 0.00003)
        stats = summarize([row, row], successful_scenarios=1)
        self.assertEqual(stats["usd_per_successful_scenario"], 0.00006)
        self.assertEqual(stats["per_request"]["llm_input_tokens"], 21)
        self.assertIsNone(summarize([row])["usd_per_successful_scenario"])
