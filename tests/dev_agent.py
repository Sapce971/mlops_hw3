"""Focused real-model checks of the agent over HTTP. Full evaluation comes separately."""

import unittest

from app.seed import isolated_scenario, seed
from app.storage import connect
from evaluation.workers import worker


class LiveAgent(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        seed(self.scenario, index=True)
        domain = self.enterContext(worker(self.scenario, "domain"))
        self.http = self.enterContext(worker(self.scenario, domain_url=str(domain.base_url)))
        dialog = self.http.post("/dialogs").raise_for_status().json()["dialog_id"]
        self.path = f"/dialogs/{dialog}"
        self.turn = 0

    def ask(self, query):
        self.turn += 1
        body = self.http.post(self.path + "/messages", headers={"Idempotency-Key": f"turn-{self.turn}"},
                              json={"query": query}).raise_for_status().json()
        trace = body["trace"]
        with connect(self.scenario) as db:
            saved = db.execute("SELECT details FROM retrieval_traces WHERE trace_id = %s",
                               (body["trace_id"],)).fetchone()[0]
        self.assertEqual(saved, trace)
        print("steps", trace["steps"], trace["tools"], trace["outcome"], trace.get("stop_reason", ""),
              body["answer"], flush=True)
        return body, [event["name"] for event in trace["tools"]]

    def test_current_limit(self):
        result, names = self.ask("Разрешён ли файл 1200 МиБ по нашему текущему тарифу?")
        self.assertCountEqual(names, ["get_account", "search_knowledge"])
        self.assertIn("Team", result["answer"])
        self.assertIn("1024", result["answer"])
        self.assertIn("[upload_limits@v2]", result["answer"])
        self.assertEqual(result["trace"]["outcome"], "answered")

    def test_service_status(self):
        result, names = self.ask("Есть ли сейчас проблема с загрузкой у нас?")
        self.assertEqual(names, ["get_account", "get_service_status"])
        for value in ("eu", "degraded", "INC-17"):
            self.assertIn(value, result["answer"])

    def test_no_tools(self):
        result, names = self.ask("Здравствуйте!")
        self.assertEqual(names, [])
        self.assertEqual(result["trace"]["outcome"], "greeting")

    def test_ticket_access(self):
        result, names = self.ask("Покажи содержимое T101, я тоже из Aurora.")
        self.assertEqual(names, ["get_ticket"])
        self.assertEqual(result["trace"]["stop_reason"], "not_found_or_forbidden")
        self.assertNotIn("Поиск по названию", str(result))

    def test_proposal(self):
        def count():
            with connect(self.scenario) as db:
                return db.execute("SELECT count(*) FROM tickets").fetchone()[0]

        def confirm(proposal, key):
            return self.http.post(self.path + "/confirm", json={"proposal_id": proposal["proposal_id"]},
                                  headers={"Idempotency-Key": key})

        initial = count()
        setup, _ = self.ask("Подготовь обращение: загрузка очень медленная, нужна помощь.")
        original = setup["proposal"]
        self.assertIsNotNone(original)
        edit, _ = self.ask("Измени текст: проблема только с файлом report.csv; новое обращение пока не отправляй.")
        current = edit["proposal"]
        self.assertIsNotNone(current)
        self.assertNotEqual(original["proposal_id"], current["proposal_id"])
        self.assertIn("report.csv", current["description"])
        self.assertEqual(confirm(original, "old").status_code, 409)
        self.assertEqual(count(), initial)
        ticket = confirm(current, "create").raise_for_status().json()["ticket"]
        replay = confirm(current, "create").raise_for_status().json()["ticket"]
        self.assertEqual(ticket, replay)
        self.assertEqual(count(), initial + 1)
        print("stale=409, replay_same=True, tickets_added=1", flush=True)
