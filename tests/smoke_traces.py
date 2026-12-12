"""Check the records in PostgreSQL and their actual delivery to local Phoenix."""

import json
import os
import unittest
from time import monotonic, sleep
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import runtime
from app.agent import create_app, embeddings
from app.metrics import summarize
from app.model_api import Endpoint, ModelAPI
from app.seed import isolated_scenario, seed
from evaluation.workers import worker
from test_agent import auth
from test_streaming import frames

EXPORT = os.getenv("EXPORT_DEMO_TRACES") == "1"
PROJECT = "nimbusdesk-demo" if EXPORT else "nimbusdesk-step09"


def print_summary(label, row):
    print(label, {key: row[key] for key in (
        "state", "duration_ms", "first_text_ms", "model_provider_ms", "other_ms", "llm_calls", "llm_input_tokens",
        "llm_output_tokens", "retries", "usage_complete", "cost_usd",
    )}, flush=True)
    for step in row["spans"]:
        print(" ", step["name"], step["duration_ms"], step["status"],
              {k: step[k] for k in ("error", "start_ms", "input_tokens", "output_tokens", "usage_source",
                                    "first_fragment_ms", "cost_reason") if k in step}, flush=True)


class LiveTraces(unittest.TestCase):
    def test_traces(self):
        if EXPORT:
            from evaluation.release import release_inputs

            _, meta = release_inputs()
        self.enterContext(patch.dict(os.environ, TRACE_TEST_PROJECT=PROJECT))
        scenario = self.enterContext(isolated_scenario())
        seed(scenario, index=True)
        domain = self.enterContext(worker(scenario, "domain"))
        live = self.enterContext(worker(scenario, domain_url=str(domain.base_url)))
        records, examples = {}, {}

        def run(client, label, query, status=200):
            dialog = client.post("/dialogs").raise_for_status().json()["dialog_id"]
            response = client.post(f"/dialogs/{dialog}/messages/stream" if client is live
                                   else f"/dialogs/{dialog}/messages", json={"query": query},
                                   headers={"Idempotency-Key": label})
            self.assertEqual(response.status_code, status)
            trace_id = response.headers["x-trace-id"]
            if client is live:
                events = list(frames(response.text))
                self.assertEqual(events[-1][1], "done")
                self.assertEqual(trace_id, events[-1][2]["trace_id"])
            deadline = monotonic() + 6
            while True:
                metrics = client.get("/traces/" + trace_id)
                if metrics.is_success or monotonic() > deadline:
                    break
                sleep(0.1)
            row = metrics.raise_for_status().json()["details"]
            trace = trace_id.replace("-", "")
            records[trace] = row
            if EXPORT:
                # Only these fixed synthetic inputs and the sanitized diagnostic record.
                examples[trace] = {"case": label, "input": query, "trace_id": trace,
                                   "project": PROJECT, "live": client is live, "metrics": row}
                if client is live:
                    text = "".join(data["text"] for _, kind, data in events if kind == "delta")
                    examples[trace]["answer"] = text
                    print(query, text, flush=True)
            print_summary(label, row)
            return row

        plain = run(live, "greeting", "Здравствуйте!")
        self.assertEqual(plain["outcome"], "greeting")
        tools = run(live, "multi", "Разрешён ли файл 1200 МиБ по нашему текущему тарифу?")
        self.assertEqual(tools["outcome"], "answered")
        self.assertEqual([s["name"] for s in tools["spans"] if s["kind"] == "TOOL"],
                         ["tool.get_account", "tool.search_knowledge"])
        generator = next(s for s in tools["spans"] if s["name"] == "llm.answer")
        self.assertLessEqual(generator["start_ms"] + generator["first_fragment_ms"], tools["first_text_ms"])

        # Simulate failures only at a private HTTP transport, never at the real provider.
        attempts = 0

        def simulate(request):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(429)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "GREETING"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 2},
            })

        async def stub():
            async with httpx.AsyncClient(transport=httpx.MockTransport(simulate)) as client:
                yield ModelAPI(client, Endpoint("http://localhost", "fixture"))

        app = create_app(scenario)
        app.dependency_overrides[embeddings] = stub
        client = self.enterContext(TestClient(app, headers=auth("alice")))
        with patch.dict(os.environ, LLM_BASE_URL="http://localhost", LLM_MODEL="fixture", LLM_API_KEY=""):
            recovered = run(client, "recovered", "Привет")
            self.assertEqual(recovered["retries"], 1)
            with patch.dict(runtime.LIMITS, output_tokens=1):
                stopped = run(client, "stopped", "Привет", 422)
            self.assertEqual(stopped["state"], "limited")
            self.assertEqual(attempts, 2)
        print("summary", json.dumps(summarize(list(records.values()))), flush=True)

        deadline = monotonic() + 15
        url = os.environ["PHOENIX_URL"] + "/v1/projects/" + PROJECT + "/spans"
        with httpx.Client(timeout=5, trust_env=False) as viewer:
            while True:
                response = viewer.get(url, params={"limit": 200})
                spans = response.json()["data"] if response.is_success else []
                received = {}
                for entry in spans:
                    trace = entry["context"]["trace_id"].replace("-", "")
                    if trace in records:
                        received.setdefault(trace, []).append(entry["name"])
                if all(len(received.get(t, [])) == 1 + len(row["spans"]) for t, row in records.items()):
                    break
                if monotonic() > deadline:
                    self.fail(f"Phoenix HTTP {response.status_code}, verified {len(received)} traces")
                sleep(0.3)
        for trace, row in records.items():
            self.assertCountEqual(received[trace], [row["operation"], *(s["name"] for s in row["spans"])])
        print("Phoenix verified", len(received), "traces,", sum(map(len, received.values())), "spans")
        if EXPORT:
            from evaluation.quality import folder
            from evaluation.release import new_directory, write_json

            root = folder("step14")
            root.mkdir(exist_ok=True)
            target = new_directory(root, "traces")
            for trace, example in examples.items():
                if example["live"]:
                    self.assertEqual(example["metrics"]["context"]["config"], meta["config_version"])
                example["phoenix_span_count"] = len(received[trace])
                write_json(target / (example["case"] + ".json"), example)
                print(example["case"], trace, flush=True)
