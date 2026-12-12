"""Run two real Uvicorn workers in succession against one disposable workspace."""

import asyncio
import os
import socket
import unittest
from contextlib import contextmanager
from multiprocessing import get_context
from time import monotonic, sleep

import httpx
import uvicorn

from app.agent import create_app
from app.domain import create_app as create_domain
from app.memory import rebuild
from app.seed import isolated_scenario, seed
from app.storage import connect


def serve(scenario, sock, service, domain_url):
    app = create_domain(scenario) if service == "domain" else create_app(scenario, domain_url=domain_url)
    config = uvicorn.Config(app, log_level="warning", access_log=False)
    uvicorn.Server(config).run(sockets=[sock])


@contextmanager
def worker(scenario, service="agent", domain_url=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        process = get_context("spawn").Process(target=serve, args=(scenario, sock, service, domain_url))
        process.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}",
                              headers={"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]},
                              timeout=7 * float(os.environ["MODEL_TIMEOUT"]) + 10) as client:
                deadline = monotonic() + 15
                while process.is_alive() and monotonic() < deadline:
                    try:
                        if client.get("/health", timeout=1).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    sleep(0.1)
                else:
                    raise RuntimeError("Temporary worker did not start")
                yield client
        finally:
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()


def ask(client, dialog, key, text):
    response = client.post(f"/dialogs/{dialog}/messages", headers={"Idempotency-Key": key},
                           json={"query": text})
    response.raise_for_status()
    body = response.json()
    trace = body["trace"]
    print(trace["outcome"], [(h["version"], round(h["score"], 4), h["decision"])
                              for h in trace["memory"]["hits"]], flush=True)
    return body


class MemoryRestart(unittest.TestCase):
    def test_restart_change_and_forget(self):
        question = "Какой формат инструкций я просил использовать?"
        with isolated_scenario() as scenario:
            seed(scenario, index=True)
            with worker(scenario) as first:
                dialog = first.post("/dialogs").raise_for_status().json()["dialog_id"]
                fact = first.post("/memory", json={
                    "memory_key": "answer_style", "value": "инструкции для Linux",
                }).raise_for_status().json()
                self.assertTrue(fact["indexed"])
                original = ask(first, dialog, "first", question)
                self.assertIn("инструкции для Linux", original["answer"])
            with worker(scenario) as second:
                print("Restarted the agent process", flush=True)
                history = second.get(f"/dialogs/{dialog}/messages").raise_for_status().json()
                self.assertEqual([m["content"] for m in history], [question, original["answer"]])
                other = second.post("/dialogs").raise_for_status().json()["dialog_id"]
                self.assertNotEqual(other, dialog)
                result = ask(second, other, "after", question)
                self.assertIn("инструкции для Linux", result["answer"])
                self.assertEqual(result["trace"]["history"]["requests"], [])
                # Drop just this test's vector and reconstruct it from the source fact.
                with connect(scenario) as db:
                    db.execute("DELETE FROM memory_embeddings WHERE fact_id = %s", (fact["fact_id"],))
                self.assertFalse(second.get("/memory").json()[0]["indexed"])
                self.assertEqual(asyncio.run(rebuild(scenario))["indexed"], 1)
                self.assertTrue(second.get("/memory").json()[0]["indexed"])
                url = "/memory/" + fact["fact_id"]
                changed = second.put(url, headers={"X-Fact-Version": "1"},
                                     json={"value": "инструкции для macOS"}).raise_for_status().json()
                self.assertTrue(changed["indexed"])
                result = ask(second, other, "edited", "Для какой ОС я просил инструкции?")
                self.assertIn("macOS", result["answer"])
                self.assertNotIn("Linux", result["answer"])
                self.assertEqual(result["trace"]["history"]["requests"], [])
                second.delete(url, headers={"X-Fact-Version": "2"}).raise_for_status()
                self.assertEqual(asyncio.run(rebuild(scenario))["indexed"], 0)
                result = ask(second, other, "forgotten", question)
                self.assertEqual(result["trace"]["memory"]["hits"], [])
                self.assertEqual(result["trace"]["history"]["requests"], [])
                self.assertNotIn("macOS", result["answer"])
                self.assertNotIn("Linux", result["answer"])
                self.assertEqual(result["trace"]["outcome"], "insufficient_evidence")
                rule = ask(second, other, "rule", "Можно загрузить файл 800 МиБ на Team?")
                self.assertIn("[upload_limits@v2]", rule["answer"])
                self.assertIn("1024", rule["answer"])
