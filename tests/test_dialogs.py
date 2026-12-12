"""PostgreSQL concurrency and memory checks. No external model calls."""

import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import dialogs, memory
from app.agent import create_app
from app.model_api import Endpoint, ModelAPI, ModelResponseError
from app.seed import isolated_scenario, seed
from app.storage import async_session, connect


def auth(user):
    return {"Authorization": "Bearer " + os.environ["TOKEN_" + user.upper()]}


def vectors(texts):
    return [[0.0, 1.0] if "irrelevant" in text else [1.0, 0.0] for text in texts]


class DialogTests(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        self.embed = self.enterContext(patch.object(ModelAPI, "embed", side_effect=vectors))
        # Isolate the dialog and memory contracts from model tool selection.
        self.enterContext(patch("app.actions.choose", return_value={"content": "MEMORY"}))
        self.chat = self.enterContext(patch.object(ModelAPI, "chat"))
        self.chat.return_value = {"content": '{"recall":1,"answer":"","evidence":[]}'}
        seed(self.scenario, index=True)
        self.client = self.enterContext(TestClient(create_app(self.scenario), headers=auth("alice")))
        self.dialog = self.new_dialog()

    def new_dialog(self):
        return self.client.post("/dialogs").raise_for_status().json()["dialog_id"]

    def send(self, key="key", query="Какой формат инструкций я просил?", dialog=None, user="alice"):
        return self.client.post(f"/dialogs/{dialog or self.dialog}/messages",
                                headers={**auth(user), "Idempotency-Key": key}, json={"query": query})

    def create(self, value="инструкции для Linux", key="answer_style", user="alice"):
        return self.client.post("/memory", headers=auth(user), json={
            "memory_key": key, "value": value,
        }).raise_for_status().json()

    def edit(self, fact, value=None, user="alice"):
        headers = {**auth(user), "X-Fact-Version": str(fact["version"])}
        url = "/memory/" + fact["fact_id"]
        if value is None:
            return self.client.delete(url, headers=headers)
        return self.client.put(url, headers=headers, json={"value": value})

    def payload(self):
        return json.loads(self.chat.await_args.args[0][-1]["content"])

    def rebuild(self):
        return asyncio.run(memory.rebuild(self.scenario))

    def test_history_and_memory_across_instances_and_replay(self):
        fact = self.create()
        first = self.send().raise_for_status().json()
        self.assertIn(fact["value"], first["answer"])
        self.assertNotIn(fact["value"], str(first["trace"]))
        self.client = self.enterContext(TestClient(create_app(self.scenario), headers=auth("alice")))
        self.assertEqual(self.send().json(), first)
        self.assertEqual(self.send(query="Другое сообщение").status_code, 409)
        self.chat.assert_awaited_once()
        again = self.send("again").raise_for_status().json()
        self.assertEqual(again["trace"]["history"]["requests"], [first["request_id"]])
        self.assertEqual(self.payload()["history"][0]["assistant"], first["answer"])
        new = self.send(dialog=self.new_dialog()).raise_for_status().json()
        self.assertEqual(self.payload()["history"], [])
        self.assertIn(fact["value"], new["answer"])
        self.assertEqual(new["trace"]["memory"]["hits"][0]["fact_id"], fact["fact_id"])
        history = self.client.get(f"/dialogs/{self.dialog}/messages").json()
        self.assertEqual([m["role"] for m in history], ["user", "assistant"] * 2)
        self.assertEqual(len(self.client.get("/dialogs").json()), 2)

    def test_isolation_including_operator_and_spoofed_owner(self):
        fact = self.create("private-marker")
        for user in ["anton", "olga", "boris"]:
            with self.subTest(user=user):
                self.assertEqual(self.client.get("/dialogs", headers=auth(user)).json(), [])
                self.assertEqual(self.client.get("/memory", headers=auth(user)).json(), [])
                self.assertEqual(self.send(user=user).status_code, 404)
                for resource in ("messages", "requests"):
                    r = self.client.get(f"/dialogs/{self.dialog}/{resource}", headers=auth(user))
                    self.assertEqual(r.status_code, 404)
                self.assertEqual(self.edit(fact, "other", user).status_code, 404)
                self.assertEqual(self.edit(fact, user=user).status_code, 404)
                search = self.client.post("/memory/search", headers=auth(user), json={"query": "?"})
                self.assertEqual(search.json()["facts"], [])
        self.create("other-owner", user="anton")
        self.send().raise_for_status()
        self.assertNotIn("other-owner", str(self.payload()))
        self.assertEqual(self.client.post("/memory", json={
            "user_id": "other", "memory_key": "fake", "value": "x",
        }).status_code, 422)
        self.assertEqual(self.client.post("/memory", json={
            "memory_key": fact["memory_key"], "value": "x",
        }).status_code, 409)
        self.assertEqual(self.client.get("/memory", headers={"Authorization": "Bearer invalid"}).status_code, 401)

    def test_semantic_ranking_and_owner_before_limit(self):
        for i in range(4):
            self.create("irrelevant", f"noise{i}")
            self.create("other", f"noise{i}", "anton")
        best = self.create("preferred")
        body = self.client.post("/memory/search", json={"query": "предпочтение"}).json()
        self.assertEqual(len(body["facts"]), 3)
        self.assertEqual(body["facts"][0]["fact_id"], best["fact_id"])
        self.assertEqual([item["score"] for item in body["facts"]], [1.0, 0.0, 0.0])
        self.assertNotIn("other", str(body))

    def test_stale_after_edit_delete_and_rebuild_from_scratch(self):
        old = self.create("old-marker")
        self.send().raise_for_status()
        with patch.object(ModelAPI, "embed", side_effect=ModelResponseError):
            new = self.edit(old, "new-marker").raise_for_status().json()
        self.assertFalse(new["indexed"])
        self.assertEqual((new["fact_id"], new["version"]), (old["fact_id"], 2))
        self.assertEqual(self.edit(old, "outdated").status_code, 409)
        self.assertEqual(self.edit(old).status_code, 409)
        stale = self.send("stale").raise_for_status().json()
        self.assertEqual(stale["trace"]["memory"]["stale_discarded"], 1)
        self.assertEqual(self.payload()["memory"], [])
        self.assertEqual(self.payload()["history"], [])
        self.assertNotIn("old-marker", str(self.payload()))
        with connect(self.scenario) as db:
            db.execute("DELETE FROM memory_embeddings")
        self.assertEqual(self.rebuild()["indexed"], 1)
        self.assertIn("new-marker", self.send("fresh").json()["answer"])
        deleted = self.edit(new).raise_for_status().json()
        self.assertIsNone(deleted["value"])
        self.assertIsNotNone(deleted["deleted_at"])
        self.assertEqual(deleted["version"], 3)
        with connect(self.scenario) as db:
            # Simulate a delayed index still containing a deleted version.
            db.execute("""
                INSERT INTO memory_embeddings (fact_id, version, index_version, embedding)
                VALUES (%s, 2, %s, '[1,0]')
            """, (old["fact_id"], memory.index_version(Endpoint.from_env("EMBED"))))
        after = self.send("deleted").raise_for_status().json()
        self.assertEqual(after["trace"]["memory"]["stale_discarded"], 1)
        self.assertNotIn("new-marker", str(self.payload()) + str(after))
        self.assertEqual(self.client.get("/memory").json(), [])
        self.assertEqual(self.rebuild()["removed_stale"], 1)
        self.assertEqual(self.rebuild()["indexed"], 0)
        restored = self.create("explicitly added again")
        self.assertEqual((restored["fact_id"], restored["version"]), (old["fact_id"], 4))

    def test_old_reindex_cannot_overwrite_concurrent_update(self):
        fact = self.create("old")

        def during_rebuild(texts):
            with connect(self.scenario) as db:
                db.execute("UPDATE memory_facts SET value = 'new', version = 2 WHERE fact_id = %s",
                           (fact["fact_id"],))
            return vectors(texts)

        self.embed.side_effect = during_rebuild
        outcome = self.rebuild()
        self.assertEqual((outcome["indexed"], outcome["changed_during_rebuild"]), (0, 1))
        self.assertFalse(self.client.get("/memory").json()[0]["indexed"])

    def test_provider_failure_never_finishes_a_partial_turn(self):
        self.chat.side_effect = ModelResponseError("provider-private")
        error = self.send()
        self.assertEqual(error.status_code, 502)
        self.assertNotIn("provider-private", error.text)
        self.assertEqual(self.client.get(f"/dialogs/{self.dialog}/messages").json(), [])
        states = self.client.get(f"/dialogs/{self.dialog}/requests").json()
        self.assertEqual(states[0]["state"], "failed")
        self.assertIsNotNone(states[0]["finished_at"])
        self.chat.side_effect = None
        self.assertEqual(self.send("next").status_code, 200)
        self.assertEqual(self.payload()["history"], [])

    def test_disconnected_worker_does_not_block_new_messages(self):
        async def abandon():
            async with async_session(self.scenario) as db:
                await dialogs.begin(db, "alice", self.dialog, "interrupted", "lost", "test")
        asyncio.run(abandon())
        self.assertEqual(self.send().status_code, 200)
        self.assertEqual(self.payload()["history"], [])
        states = self.client.get(f"/dialogs/{self.dialog}/requests").json()
        self.assertEqual([r["state"] for r in states], ["failed", "completed"])
        self.assertNotIn("lost", self.client.get(f"/dialogs/{self.dialog}/messages").text)

    def test_cancelled_generation_leaves_no_completed_messages(self):
        async def cancel():
            async with async_session(self.scenario) as db:
                self.chat.side_effect = asyncio.CancelledError
                with self.assertRaises(asyncio.CancelledError):
                    await dialogs.send(
                        db, self.scenario, "alice", self.dialog, "abort", "Вопрос",
                        ModelAPI(None, Endpoint.from_env("EMBED")), ModelAPI(None, Endpoint.from_env("LLM")), None,
                    )
        asyncio.run(cancel())
        self.assertEqual(self.client.get(f"/dialogs/{self.dialog}/messages").json(), [])
        state = self.client.get(f"/dialogs/{self.dialog}/requests").json()[0]
        self.assertEqual(state["state"], "cancelled")
        self.assertIsNotNone(state["finished_at"])

    def test_deletion_while_generating_rejects_outdated_result(self):
        fact = self.create("old-marker")

        async def delete_during_generation(*args, **kwargs):
            response = await asyncio.to_thread(self.edit, fact)
            self.assertEqual(response.status_code, 200)
            return {"content": '{"recall":1,"answer":"","evidence":[]}'}

        self.chat.side_effect = delete_during_generation
        result = self.send()
        self.assertEqual(result.status_code, 409)
        self.assertNotIn("old-marker", result.text)
        self.assertEqual(self.client.get(f"/dialogs/{self.dialog}/messages").json(), [])
        self.assertEqual(self.client.get(f"/dialogs/{self.dialog}/requests").json()[0]["state"], "failed")

    def test_context_limits_and_memory_not_used_as_service_evidence(self):
        self.create("irrelevant " + "x" * 380, "other")
        self.create("У нас Business", "claimed_plan")
        self.chat.return_value = {"content": '{"recall":0,"answer":"Тариф Business","evidence":[]}'}
        with patch.dict(memory.CONFIG["memory"], {"context_chars": 140}):
            result = self.send(query="Какой сейчас тариф?").json()
        self.assertNotIn("Business", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["trace"]["memory"]["hits"][1]["decision"], "over_budget")
        self.assertLessEqual(result["trace"]["memory"]["context_chars"], 140)
        with patch.dict(memory.CONFIG["history"], {"context_chars": 10}):
            self.send("next").raise_for_status()
        self.assertEqual(self.payload()["history"], [])
        self.assertEqual(len(self.client.get(f"/dialogs/{self.dialog}/messages").json()), 4)

    def test_response_schema_and_out_of_range_memory_reference(self):
        self.assertEqual(dialogs.response_format("qwen3:8b")["type"], "json_schema")
        self.assertEqual(dialogs.response_format("generic-model"), {"type": "json_object"})
        self.create("private-marker")
        self.chat.return_value = {"content": '{"recall":2,"answer":"fake","evidence":[]}'}
        invalid = self.send().raise_for_status().json()
        self.assertEqual(invalid["trace"]["outcome"], "invalid_memory")
        self.assertNotIn("private-marker", invalid["answer"])
        self.chat.return_value = {"content": "{}"}
        self.assertEqual(self.send("empty").json()["trace"]["outcome"], "invalid_format")
        self.chat.return_value = {"content": '{"recall":0,"answer":"","evidence":[]}'}
        missing = self.send("missing").json()
        self.assertEqual(missing["trace"]["outcome"], "insufficient_evidence")
        self.assertNotIn("private-marker", missing["answer"])

    def test_simultaneous_dialogs_and_conflict(self):
        entered, release = Event(), Event()

        async def hold(messages, **kwargs):
            if json.loads(messages[-1]["content"])["question"] == "hold":
                entered.set()
                self.assertTrue(await asyncio.to_thread(release.wait, 10))
            return {"content": '{"recall":0,"answer":"","evidence":[]}'}

        self.chat.side_effect = hold
        other = self.new_dialog()
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.send, "first", "hold")
            try:
                self.assertTrue(entered.wait(5))
                states = self.client.get(f"/dialogs/{self.dialog}/requests").json()
                self.assertEqual(states[0]["state"], "running")
                self.assertEqual(self.client.get(f"/dialogs/{self.dialog}/messages").json(), [])
                self.assertEqual(self.send("second").status_code, 409)
                self.assertEqual(self.send("first", dialog=other).status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result().status_code, 200)
        self.assertEqual(len(self.client.get(f"/dialogs/{self.dialog}/messages").json()), 2)
