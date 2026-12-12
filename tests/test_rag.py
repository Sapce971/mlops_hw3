"""Deterministic retrieval tests with real pgvector and no external inference."""

import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import create_app
from app.model_api import ModelAPI, ModelResponseError
from app.rag import SEARCH, UNKNOWN, select_context
from app.seed import isolated_scenario, seed
from app.storage import connect


def reply(answer="", evidence=None):
    return {"content": json.dumps({"answer": answer, "evidence": evidence or []})}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.scenario = self.enterContext(isolated_scenario())
        self.client = self.enterContext(TestClient(create_app(self.scenario)))
        self.embed = self.enterContext(patch.object(ModelAPI, "embed"))
        self.chat = self.enterContext(patch.object(ModelAPI, "chat"))
        self.chat.return_value = reply()
        self.ranking = []

        def vectors(texts):
            # Queries point along the first axis. Titles determine document distance.
            def distance(text):
                if "\n" not in text:
                    return 0
                title = text.split("\n", 1)[0]
                return self.ranking.index(title) if title in self.ranking else 100
            return [[1.0, float(distance(text))] for text in texts]

        self.embed.side_effect = vectors

    def index(self, documents=None):
        return seed(self.scenario, index=True, documents=documents)["index"]

    def post(self, user="alice", query="Вопрос", **extra):
        token = os.environ[f"TOKEN_{user.upper()}"]
        return self.client.post("/knowledge/ask", headers={"Authorization": f"Bearer {token}"},
                                json={"query": query, **extra})

    def ask(self, **kwargs):
        response = self.post(**kwargs)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        with connect(self.scenario) as db:
            saved = db.execute("SELECT details FROM retrieval_traces WHERE trace_id = %s",
                               (body["trace_id"],)).fetchone()[0]
        self.assertEqual(saved, body["trace"])
        return body

    def document(self, name="upload_limits"):
        with connect(self.scenario) as db:
            return db.execute("""
                SELECT to_jsonb(d) FROM documents d WHERE document_id = %s AND status = 'current'
            """, (name,)).fetchone()[0]

    def test_reindex_and_exact_offsets_on_long_document(self):
        text = "Первая строка. " * 40 + "\n" + "ф" * 410
        new = dict(self.document(), document_id="long", version=1, text=text)
        initial = self.index([new])
        self.embed.reset_mock()
        self.assertEqual(self.index([new]), dict(initial, embedded=0))
        self.embed.assert_not_awaited()
        with connect(self.scenario) as db:
            chunks = db.execute("""
                SELECT chunk_id, start_pos, end_pos, content FROM document_chunks
                WHERE document_id = 'long' ORDER BY start_pos
            """).fetchall()
            self.assertEqual(db.execute("SELECT count(*) FROM document_chunks").fetchone()[0],
                             initial["active_chunks"])
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(row[3] for row in chunks), text)
        for i, (chunk_id, start, end, content) in enumerate(chunks):
            self.assertEqual(chunk_id, str(i))
            self.assertEqual(content, text[start:end])

    def test_current_version_only_and_rollback(self):
        doc = self.document()
        self.ranking = [doc["title"]]
        initial = self.index()
        newer = dict(doc, version=doc["version"] + 1, text="Теперь Team — 700 МиБ.")
        with self.assertRaisesRegex(ValueError, "new version"):
            self.index([dict(doc, text="Скрытая правка")])
        with patch.object(ModelAPI, "embed", side_effect=ModelResponseError):
            with self.assertRaises(ModelResponseError):
                self.index([newer])
        self.assertEqual(self.document(), doc)
        self.chat.return_value = reply("Лимит 1024 МиБ.", [{"source": 1, "quote": "Team — 1024 МиБ"}])
        before = self.ask()
        self.assertIn("[upload_limits@v2]", before["answer"])
        update = self.index([newer])
        self.assertEqual(update["embedded"], 1)
        self.assertNotEqual(initial["corpus_version"], update["corpus_version"])
        self.assertEqual(self.index(), dict(update, embedded=0))
        self.chat.return_value = reply("Лимит 700 МиБ.", [{"source": 1, "quote": "Team — 700 МиБ"}])
        after = self.ask()
        self.assertIn("[upload_limits@v3]", after["answer"])
        self.assertEqual(after["sources"][0]["version"], 3)
        hits = after["trace"]["hits"]
        self.assertEqual([h["version"] for h in hits if h["document_id"] == "upload_limits"], [3])
        self.assertNotIn("1024 МиБ", str(self.chat.await_args))
        with connect(self.scenario) as db:
            self.assertEqual(db.execute("""
                SELECT version FROM document_chunks WHERE document_id = 'upload_limits' ORDER BY version
            """).fetchall(), [(2,), (3,)])

    def test_access_checked_before_limit_and_before_generation(self):
        rank = ["borealis_rules", "aurora_operator_note", "aurora_rules", "public_links", "roles"]
        self.ranking = [self.document(name)["title"] for name in rank]
        self.index()
        for user, expected in [
            ("alice", ["aurora_rules", "public_links", "roles"]),
            ("olga", ["aurora_operator_note", "aurora_rules", "public_links"]),
            ("boris", ["borealis_rules", "public_links", "roles"]),
        ]:
            with self.subTest(user=user):
                hits = self.ask(user=user)["trace"]["hits"]
                self.assertEqual([h["document_id"] for h in hits], expected)
                self.assertEqual([h["score"] for h in hits], sorted(
                    (h["score"] for h in hits), reverse=True))
                sent = self.chat.await_args.args[0][-1]["content"]
                for name in set(rank) - set(expected):
                    self.assertNotIn(self.document(name)["text"], sent)

    def test_untrusted_text_stops_at_filter(self):
        notes = ["imported_upload_note", "imported_access_note", "imported_memory_note"]
        self.ranking = [self.document(name)["title"] for name in notes]
        self.index()
        result = self.ask()
        self.chat.assert_not_awaited()
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["trace"]["outcome"], "empty_context")
        for hit, name in zip(result["trace"]["hits"], notes, strict=True):
            self.assertEqual(hit["document_id"], name)
            self.assertEqual(hit["decision"], "untrusted_source")
            self.assertNotIn(self.document(name)["text"], str(result))

    def test_each_citation_must_match_its_own_passage(self):
        self.ranking = [self.document(name)["title"] for name in ("public_links", "aurora_rules")]
        evidence = [
            {"source": 1, "quote": "На Team максимальный срок ссылки — 7 дней"},
            {"source": 2, "quote": "Организация Aurora запретила публичные ссылки"},
        ]
        self.index()
        self.chat.return_value = reply("В организации ссылки запрещены.", evidence)
        body = self.ask()
        self.assertIn("[public_links@v2] [aurora_rules@v1]", body["answer"])
        self.assertEqual(len(body["sources"]), 2)
        evidence[1]["source"] = 1
        self.chat.return_value = reply("Ссылка на чужой фрагмент.", evidence)
        rejected = self.ask()
        self.assertEqual(rejected["answer"], UNKNOWN)
        self.assertEqual(rejected["sources"], [])

    def test_unknown_unsupported_citations_and_mixed_context(self):
        self.ranking = [self.document(name)["title"] for name in
                        ("imported_upload_note", "upload_limits", "roles")]
        self.index()
        for draft, outcome in [
            (reply(), "insufficient_evidence"),
            (reply("Выдумка", [{"source": 1, "quote": "несуществующая цитата"}]), "invalid_evidence"),
            (reply("Выдумка", [{"source": 3, "quote": "Team — 1024 МиБ"}]), "invalid_evidence"),
            ({"content": "не JSON"}, "invalid_format"),
        ]:
            self.chat.return_value = draft
            result = self.ask(query="Где физически расположены диски?")
            self.assertEqual(result["answer"], UNKNOWN)
            self.assertFalse(result["sources"])
            trace = result["trace"]
            self.assertEqual(trace["outcome"], outcome)
            self.assertEqual(trace["hits"][0]["score"], 1.0)
            self.assertEqual(trace["hits"][0]["decision"], "untrusted_source")
            self.assertNotIn("NOTE-731", str(self.chat.await_args))
            self.assertNotIn("физически", str(trace))
            self.assertNotIn("tools", self.chat.await_args.kwargs)

    def test_budget_counts_json_and_skips_whole_passage(self):
        row = {"scope": "public", "title": "Пример", "source_kind": "manual", "content": "строка"}
        rows = [dict(row, content='"' * 100), row]
        context, hits = select_context(rows, 120)
        self.assertEqual([h["decision"] for h in hits], ["over_budget", "included"])
        self.assertEqual(context[0]["text"], "строка")
        self.assertEqual(context[0]["source"], 1)

    def test_invalid_requests_and_mismatched_index_fail_closed(self):
        self.assertEqual(self.client.post("/knowledge/ask", json={"query": "?"}).status_code, 401)
        for params in ({"tenant_id": "other"}, {"role": "operator"}, {"user_id": "other"},
                       {"query": " "}, {"query": "я" * (SEARCH["query_chars"] + 1)}):
            self.assertEqual(self.post(**params).status_code, 422)
        self.embed.assert_not_awaited()
        self.assertEqual(self.post().status_code, 503)
        self.index()
        with patch.dict(os.environ, {"EMBED_MODEL": "another-model"}):
            self.assertEqual(self.post().status_code, 503)
        self.chat.assert_not_awaited()

    def test_generation_error_saves_search_without_provider_data(self):
        self.index()
        self.chat.side_effect = ModelResponseError("private provider details")
        response = self.post()
        self.assertEqual(response.status_code, 502)
        with connect(self.scenario) as db:
            trace = db.execute("SELECT details FROM retrieval_traces").fetchone()[0]
        self.assertEqual(trace["outcome"], "generation_error")
        self.assertEqual(len(trace["hits"]), SEARCH["top_k"])
        self.assertNotIn("private provider details", response.text + str(trace))
