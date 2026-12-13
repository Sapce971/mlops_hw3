"""Drive real agent/domain routes and isolated PostgreSQL using scripted model responses."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import tools
from app.agent import create_app, domain_client
from app.model_api import ModelAPI
from app.seed import isolated_scenario, seed
from app.storage import connect

DONE = {"content": "DONE"}
DRAFT = {"service_id": "upload", "subject": "Загрузка", "description": "Долго грузится", "priority": "P2"}


def call(name, **args):
    return {"id": "call-" + name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def invoke(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def auth(user):
    return {"Authorization": "Bearer " + os.environ["TOKEN_" + user.upper()]}


class AgentFixture(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        self.embed = self.enterContext(patch.object(ModelAPI, "embed", side_effect=lambda texts: [
            [1.0, 0.0] if "Размер загружаемого файла" in t or "\n" not in t else [0.0, 1.0]
            for t in texts
        ]))
        self.chat = self.enterContext(patch.object(ModelAPI, "chat"))
        seed(self.scenario, index=True)
        self.app = create_app(self.scenario)
        self.client = self.enterContext(TestClient(self.app))
        self.path = self.new_dialog()
        self.number = 0

    def new_dialog(self, user="alice"):
        dialog = self.client.post("/dialogs", headers=auth(user)).raise_for_status().json()
        return "/dialogs/" + dialog["dialog_id"]

    def ask(self, *replies, query="Вопрос", path=None, user="alice", key=None):
        self.number += 1
        self.chat.reset_mock()
        self.chat.side_effect = replies
        response = self.client.post(
            (path or self.path) + "/messages",
            headers={**auth(user), "Idempotency-Key": key or f"ask-{self.number}"}, json={"query": query},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertNotIn(auth(user)["Authorization"], str(result) + str(self.chat.await_args_list))
        return result

    def confirm(self, proposal, key="create", path=None, user="alice", **extra):
        return self.client.post(
            (path or self.path) + "/confirm", headers={**auth(user), "Idempotency-Key": key},
            json={"proposal_id": proposal["proposal_id"], **extra},
        )

    def counts(self):
        with connect(self.scenario) as db:
            return db.execute("SELECT count(*), (SELECT count(*) FROM ticket_proposals) FROM tickets").fetchone()


class AgentTests(AgentFixture):
    def test_planner_distinguishes_current_request_from_history(self):
        first = self.ask(invoke(call("get_service_status", service_id="upload")),
                         query="Сейчас есть сбой загрузки?")
        self.assertNotIn(tools.CONFIG["planner"]["history_hint"], self.chat.await_args.args[0][0]["content"])
        question = "Какой у нас тариф?"
        second = self.ask(invoke(call("get_account", account_only=True)), query=question)
        system, user = self.chat.await_args.args[0]
        payload = json.loads(user["content"])
        self.assertIn(tools.CONFIG["planner"]["history_hint"], system["content"])
        self.assertEqual(payload["history"][0]["assistant"], first["answer"])
        self.assertEqual(list(payload)[-1], "question")
        self.assertEqual(payload["question"], question)
        self.assertEqual([t["name"] for t in second["trace"]["tools"]], ["get_account"])

    def test_multi_step_account_and_search_are_grounded(self):
        account = invoke(dict(call("get_account"), index=0))
        search = invoke(call("search_knowledge", query="Размер файла Team"))
        final = {"content": json.dumps({"recall": 0, "answer": "На Team предел 1024 МиБ.",
                                        "evidence": [{"source": 1, "quote": "Team — 1024 МиБ"}]})}
        result = self.ask(account, search, final, query="Какой у нас лимит файла?")
        trace = result["trace"]
        self.assertEqual([x["name"] for x in trace["tools"]], ["get_account", "search_knowledge"])
        self.assertEqual(trace["steps"], 2)
        self.assertIn("[upload_limits@v2]", result["answer"])
        first, second, last = self.chat.await_args_list
        self.assertEqual(len(first.kwargs["tools"]), 5)
        feedback = second.args[0][-1]
        self.assertNotIn("index", second.args[0][-2]["tool_calls"][0])
        self.assertEqual(feedback["role"], "tool")
        self.assertEqual(feedback["tool_call_id"], "call-get_account")
        self.assertEqual(json.loads(feedback["content"])["plan"], "Team")
        self.assertNotIn("create_ticket", [f["function"]["name"] for f in second.kwargs["tools"]])
        self.assertEqual(json.loads(last.args[0][-1]["content"])["account"]["plan"], "Team")

    def test_simple_question_and_live_account_override(self):
        self.embed.reset_mock()
        result = self.ask({"content": "GREETING"}, query="Привет")
        self.embed.assert_not_awaited()
        self.assertEqual(result["trace"]["tools"], [])
        self.assertEqual(result["trace"]["outcome"], "greeting")
        self.assertEqual(self.chat.await_count, 1)
        self.client.post("/memory", headers=auth("alice"),
                         json={"memory_key": "claimed_plan", "value": "У нас Business"}).raise_for_status()
        with connect(self.scenario) as db:
            db.execute("UPDATE accounts SET plan = 'Starter' WHERE tenant_id = 'aurora'")
        result = self.ask(invoke(call("get_account")), {"content": "Business"})
        self.assertIn("Starter", result["answer"])
        self.assertNotIn("Business", result["answer"])
        self.assertEqual(len(result["trace"]["tools"]), 1)

    def test_account_only_uses_live_account_without_a_second_model_call(self):
        with connect(self.scenario) as db:
            db.execute("UPDATE accounts SET plan='Business' WHERE tenant_id='aurora'")
        direct = invoke(call("get_account", account_only=True))
        result = self.ask(direct, query="Какой пакет подключён у нас?")
        self.assertIn("Business", result["answer"])
        self.assertEqual(self.chat.await_count, 1)
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.ask(invoke(call("get_account")), direct)["trace"]["stop_reason"], "repeat_limit")

    def test_service_region_and_ticket_ownership(self):
        result = self.ask(invoke(call("get_service_status", service_id="upload")), DONE)
        self.assertEqual([t["name"] for t in result["trace"]["tools"]], ["get_account", "get_service_status"])
        self.assertIn("INC-17", result["answer"])
        own = self.ask(invoke(call("get_ticket", ticket_id="T100")), DONE)
        self.assertIn("open", own["answer"])
        for ticket_id in ("T101", "T200"):
            denied = self.ask(invoke(call("get_ticket", ticket_id=ticket_id)))
            self.assertEqual(denied["trace"]["stop_reason"], "not_found_or_forbidden")
            self.assertEqual(self.chat.await_count, 1)
            self.assertNotIn("PRIVATE-BOREALIS", str(denied) + str(self.chat.await_args_list))
        allowed = self.ask(invoke(call("get_ticket", ticket_id="T101")), DONE,
                           path=self.new_dialog("olga"), user="olga")
        self.assertIn("in_progress", allowed["answer"])

    def test_invalid_calls_never_reach_domain(self):
        broken = call("get_account")
        broken["function"]["arguments"] = "{"
        with patch("app.tools.domain") as transport:
            for raw in [
                broken, call("unknown"), call("get_account", user_id="other"),
                call("get_account", account_only="yes"),
                call("get_service_status", service_id="other"), call("get_ticket", ticket_id="../account"),
                call("search_knowledge", query="test", tenant_id="other"),
                call("create_ticket", **DRAFT, confirmed=True), call("create_ticket", proposal_id="x"),
                call("create_ticket", **dict(DRAFT, priority="P0")),
            ]:
                with self.subTest(call=raw):
                    denied = self.ask(invoke(raw))
                    self.assertEqual(denied["trace"]["outcome"], "tool_error")
                    self.assertEqual(denied["trace"]["tools"], [])
            denied = self.ask(invoke(call("create_ticket", **DRAFT), call("get_account")))
            self.assertEqual(denied["trace"]["stop_reason"], "invalid_arguments")
            transport.assert_not_awaited()

    def test_invalid_http_result_never_reaches_the_next_step(self):
        async def stub():
            def respond(request):
                return httpx.Response(200, json={"plan": "private-response", "unknown": True})
            async with httpx.AsyncClient(base_url="https://test.invalid",
                                         transport=httpx.MockTransport(respond)) as client:
                yield client
        self.app.dependency_overrides[domain_client] = stub
        result = self.ask(invoke(call("get_account")))
        self.assertEqual(result["trace"]["stop_reason"], "invalid_result")
        self.assertNotIn("private-response", str(result))
        self.assertEqual(self.chat.await_count, 1)

    def test_read_cannot_turn_into_a_proposal(self):
        initial = self.counts()
        result = self.ask(invoke(call("get_account")), invoke(call("create_ticket", **DRAFT)))
        self.assertEqual(result["trace"]["stop_reason"], "invalid_arguments")
        self.assertEqual(self.counts(), initial)
        batch = invoke(call("get_service_status", service_id="upload"), call("get_account"))
        result = self.ask(batch, invoke(call("create_ticket", **DRAFT)))
        self.assertEqual(self.chat.await_count, 1)
        self.assertEqual(result["trace"]["outcome"], "answered")
        self.assertEqual(self.counts(), initial)

    def test_limits_stop_without_another_execution(self):
        account = invoke(call("get_account"))
        duplicate = self.ask(account, account)
        self.assertEqual(duplicate["trace"]["outcome"], "limit_reached")
        self.assertEqual(duplicate["trace"]["stop_reason"], "repeat_limit")
        self.assertEqual(len(duplicate["trace"]["tools"]), 1)
        with patch.dict(tools.LIMITS, {"steps": 1}):
            result = self.ask(account)
            self.assertEqual(result["trace"]["stop_reason"], "step_limit")
            self.assertEqual(self.chat.await_count, 1)
        with patch.dict(tools.LIMITS, {"calls": 1}):
            result = self.ask(invoke(call("get_service_status", service_id="auth")))
            self.assertEqual(result["trace"]["stop_reason"], "call_limit")
            self.assertEqual(len(result["trace"]["tools"]), 1)
        self.assertEqual(self.ask({"content": "GREETING"})["trace"]["outcome"], "greeting")

    def test_proposal_binding_replacement_and_exactly_once_confirmation(self):
        initial, _ = self.counts()
        query = "Подготовь обращение"
        first = self.ask(invoke(call("create_ticket", **DRAFT)), query=query, key="draft")
        old = first["proposal"]
        self.assertEqual(self.ask(query=query, key="draft"), first)
        self.chat.assert_not_awaited()
        self.assertEqual(self.counts(), (initial, 1))
        self.assertEqual(self.ask({"content": "CONFIRM"}, query="Да")["trace"]["outcome"],
                         "confirmation_required")
        self.assertEqual(self.confirm(old, user="anton").status_code, 404)
        self.assertEqual(self.confirm(old, path=self.new_dialog()).status_code, 404)
        self.assertEqual(self.confirm(old, subject="Подмена").status_code, 422)
        changed = dict(DRAFT, description="Только report.csv")
        new = self.ask(invoke(call("create_ticket", **changed)), query="Исправь текст")["proposal"]
        self.assertNotEqual(old["proposal_id"], new["proposal_id"])
        self.assertEqual(self.client.get(self.path + "/proposal", headers=auth("alice")).json(), new)
        self.assertEqual(self.confirm(old).status_code, 409)
        self.assertEqual(self.counts(), (initial, 2))
        actual = self.confirm(new).raise_for_status().json()
        self.assertEqual(actual["trace"]["tools"][0]["phase"], "confirm")
        self.assertEqual(actual["ticket"]["description"], changed["description"])
        self.assertEqual(self.confirm(new).json()["ticket"], actual["ticket"])
        self.assertEqual(self.confirm(new, key="another").status_code, 409)
        self.assertIsNone(self.client.get(self.path + "/proposal", headers=auth("alice")).json())
        self.assertEqual(self.counts(), (initial + 1, 2))
