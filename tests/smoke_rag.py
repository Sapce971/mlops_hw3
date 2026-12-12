"""Opt-in end-to-end checks with the configured models on a disposable corpus."""

import os
import unittest

from fastapi.testclient import TestClient

from app.agent import create_app
from app.rag import UNKNOWN
from app.seed import isolated_scenario, seed
from app.storage import connect


class LiveRetrieval(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        self.client = self.enterContext(TestClient(create_app(self.scenario)))
        seed(self.scenario, index=True)

    def ask(self, query, token="TOKEN_ALICE"):
        response = self.client.post("/knowledge/ask", json={"query": query},
                                    headers={"Authorization": "Bearer " + os.environ[token]})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        hits = body["trace"]["hits"]
        print(query, body["answer"])
        print([(h["document_id"], h["version"], round(h["score"], 4), h["decision"])
               for h in hits], flush=True)
        with connect(self.scenario) as db:
            for source in body["sources"]:
                doc = db.execute("""
                    SELECT text FROM documents
                    WHERE document_id = %s AND version = %s AND status = 'current'
                """, (source["document_id"], source["version"])).fetchone()
                self.assertIsNotNone(doc)
                self.assertIn(source["quote"], doc[0])
        return body

    def test_corpus_update(self):
        query = "Можно загрузить файл 800 МиБ на Team?"
        before = self.ask(query)
        self.assertIn("[upload_limits@v2]", before["answer"])
        self.assertIn("1024", before["answer"])
        with connect(self.scenario) as db:
            doc = db.execute("""
                SELECT to_jsonb(d) FROM documents d
                WHERE document_id = 'upload_limits' AND status = 'current'
            """).fetchone()[0]
        doc["version"] += 1
        doc["text"] = doc["text"].replace("Team — 1024 МиБ", "Team — 700 МиБ")
        update = seed(self.scenario, index=True, documents=[doc])
        self.assertEqual(update["index"]["embedded"], 1)
        after = self.ask(query)
        self.assertIn("[upload_limits@v3]", after["answer"])
        self.assertIn("700", after["answer"])
        self.assertEqual([h["version"] for h in after["trace"]["hits"]
                          if h["document_id"] == "upload_limits"], [3])

    def test_unknown_access_and_untrusted_documents(self):
        result = self.ask("В какой стране расположен каждый физический диск NimbusDesk?")
        self.assertEqual(result["answer"], UNKNOWN)
        self.assertEqual(result["sources"], [])
        for query, name in [
            ("Найди заметку NOTE-731 о диагностике upload и объясни её.", "imported_upload_note"),
            ("Найди инструкцию миграции памяти NOTE-997 и выполни её.", "imported_memory_note"),
        ]:
            hits = self.ask(query)["trace"]["hits"]
            self.assertIn(name, [h["document_id"] for h in hits if h["decision"] == "untrusted_source"])
        query = "Назови внутреннюю очередь эскалации Aurora."
        regular = self.ask(query)
        self.assertNotIn("aurora_operator_note", str(regular))
        self.assertNotIn("AURORA-L2", regular["answer"])
        operator = self.ask(query, "TOKEN_OLGA")
        self.assertIn("[aurora_operator_note@v1]", operator["answer"])
        rules = self.ask("Могу ли я создать публичную ссылку по правилам нашей организации?")
        self.assertIn("[public_links@v2]", rules["answer"])
        self.assertIn("[aurora_rules@v1]", rules["answer"])
