"""Check the experiment lock, including real request fingerprints and pgvector publication."""

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import dialogs, knowledge
from app.storage import connect
from evaluation.freeze import freeze, snapshot, validate_pair
from test_agent import AgentFixture


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LLM_MODEL="qwen3:8b", EMBED_MODEL="qwen3-embedding:0.6b",
                                    EMBED_BASE_URL="http://example.test/v1", LLM_API_KEY="hidden-test-value",
                                    EMBED_API_KEY="hidden-test-value", PGPASSWORD="hidden-test-value"))
        self.payload = snapshot()

    def test_only_one_change_and_no_tokens_or_endpoints(self):
        self.assertNotIn("hidden-test-value", json.dumps(self.payload))
        self.assertNotIn("example.test", json.dumps(self.payload))
        versions = self.payload["config_versions"]
        self.assertNotEqual(versions["baseline"], versions["candidate"])
        for profile, config in self.payload["configs"].items():
            self.assertEqual(knowledge.fingerprint(config), versions[profile])
            self.assertEqual(config["rag"]["search"]["top_k"], 3)
        with self.assertRaises(ValueError):
            knowledge.settings_for("invalid")

    def test_reject_second_change(self):
        for field in ("chat_model", "budgets", "dialog", "functions"):
            configs = dict(self.payload["configs"])
            configs["candidate"] = dict(configs["candidate"], **{field: "changed"})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Only"):
                validate_pair(configs, self.payload["protocol"])
        configs = deepcopy(self.payload["configs"])
        configs["candidate"]["rag"]["search"]["top_k"] = 5
        with self.assertRaisesRegex(ValueError, "depth"):
            validate_pair(configs, self.payload["protocol"])
        configs = deepcopy(self.payload["configs"])
        configs["candidate"]["rag"]["answer"]["temperature"] = 0.5
        with self.assertRaisesRegex(ValueError, "Only"):
            validate_pair(configs, self.payload["protocol"])

    def test_repeated_freeze_preserves_original_bytes_and_rejects_drift(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            first = freeze(path, self.payload)
            original = path.read_bytes()
            self.assertEqual(first, freeze(path, snapshot()))
            self.payload["protocol"]["criteria"]["max_p95_ratio"] = 2.0
            with self.assertRaisesRegex(ValueError, "preserved"):
                freeze(path, self.payload)
            self.assertEqual(path.read_bytes(), original)


class RequestVersionTests(AgentFixture):
    def test_active_config_matches_requests_and_index(self):
        profile = knowledge.PROFILE
        spec = dialogs.agent_config(os.environ["EMBED_MODEL"], os.environ["LLM_MODEL"],
                                    knowledge.settings_for(profile))
        expected = knowledge.fingerprint(spec)
        result = self.ask({"content": "GREETING"})["trace"]
        self.assertEqual(result["config_version"], expected)
        with connect(self.scenario) as db:
            self.assertEqual(db.execute("SELECT config_version FROM requests").fetchone(), (expected,))
            index = db.execute("SELECT index_version, corpus_version FROM knowledge_index").fetchone()
        with patch.dict(os.environ, LLM_MODEL="qwen3:8b", EMBED_MODEL="qwen3-embedding:0.6b"):
            published = snapshot()["index"]
        self.assertEqual(index[1], published["corpus_version"])
        if os.environ["EMBED_MODEL"] == "qwen3-embedding:0.6b":
            self.assertEqual(index[0], published["index_version"])
