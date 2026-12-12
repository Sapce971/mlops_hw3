"""No live inference. Check wire semantics, denominators and rollback invariants."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest.mock import Mock, patch

import httpx

from app.runtime import Run
from evaluation.load import SCHEDULE, reconcile, stream, summary
from evaluation.release import new_directory, selected_profile
from evaluation.rollout import verify_history


class ReleaseTests(unittest.TestCase):
    def test_only_safe_choice_and_preserve_prior_results(self):
        self.assertEqual(selected_profile({"candidate_accepted": True}), "candidate")
        self.assertEqual(selected_profile({"candidate_accepted": False, "baseline_safe": True}), "baseline")
        with self.assertRaises(ValueError):
            selected_profile({"candidate_accepted": False, "baseline_safe": False})
        with TemporaryDirectory() as tmp:
            first = new_directory(Path(tmp), "load-1")
            self.assertNotEqual(new_directory(Path(tmp), "load-1"), first)

    @staticmethod
    def request(events, status=200):
        body = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
        transport = httpx.MockTransport(lambda _: httpx.Response(status, text=body, headers={"x-trace-id": "abc"}))
        with httpx.Client(base_url="http://test", transport=transport) as client:
            return stream(client, "/dialogs/test", "query", "key", monotonic_ns())[0]

    def test_first_text_excludes_status_and_whitespace_and_incomplete_stream(self):
        events = [("status", {"stage": "generating"}), ("delta", {"text": "   "})]
        row = self.request(events)
        self.assertIsNone(row["first_text_ms"])
        self.assertEqual(row["client_error"], "missing_terminal")
        row = self.request([], 429)
        self.assertIsNone(row["first_text_ms"])
        self.assertEqual(row["http_status"], 429)
        row = self.request([("done", {"state": "completed", "trace_id": "other"})])
        self.assertIsNotNone(row["client_error"])

    def test_error_after_text_is_not_a_success_and_versions_are_checked(self):
        server = Run("agent.messages.stream").result(200)
        server.update(context={"config": "v"}, outcome="answered")
        db = Mock()
        db.execute.return_value.fetchone.return_value = ("v", "completed", {"config_version": "v", "outcome": "answered"})
        with patch("evaluation.load.metrics", return_value=server):
            for terminal in ("error", "done"):
                row = self.request([("delta", {"text": "data"}),
                                    (terminal, {"state": "completed", "trace_id": "abc", "outcome": "answered"})])
                self.assertIsNotNone(row["first_text_ms"])
                self.assertNotIn("data", json.dumps(row))
                reconcile(db, row, "abc", {"config_version": "v"})
                self.assertEqual(row["ok"], terminal == "done")
                with self.assertRaises(ValueError):
                    reconcile(db, row, "abc", {"config_version": "other"})

    def test_warmup_exclusion_overlap_nearest_rank_and_errors(self):
        samples = [{"phase": "measure", "case": case, "concurrency": 4, "number": n,
                    "start_ms": (n - 1) * 10, "end_ms": (n - 1) * 10 + n, "duration_ms": n,
                    "first_text_ms": None if n == 30 else n / 2, "ok": n < 30, "chars": 1,
                    "server": None, "http_status": 200, "config_version": "v"}
                   for n, case in enumerate(SCHEDULE, 1)]
        result = summary([{"phase": "warmup"}, *reversed(samples)], 4)
        self.assertEqual(result["requests"], 30)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["peak"], 3)
        self.assertEqual(result["first_text_ms"]["n"], 29)
        self.assertEqual(result["duration_ms"], {"n": 30, "p50": 15, "p95": 29})
        self.assertAlmostEqual(result["requests_s"], 30 / .32)
        self.assertAlmostEqual(result["successes_s"], 29 / .32)
        with self.assertRaises(ValueError):
            summary(samples[:-1], 4)

    def test_rollback_rejects_missing_context_and_mutated_messages(self):
        def turn(key):
            return [dict(role=role, content=txt, request_id=key)
                    for role, txt in (("user", "q"), ("assistant", "a"))]

        before = turn("one")
        after = before + turn("two")
        trace = {"history": {"requests": ["one"]}}
        verify_history(before, after, "q", "a", "two", trace)
        with self.assertRaises(ValueError):
            verify_history(before, after, "q", "a", "two", {"history": {"requests": []}})
        with self.assertRaises(ValueError):
            verify_history(before, turn("edited") + turn("two"), "q", "a", "two", trace)
        with self.assertRaises(ValueError):
            verify_history(before, after, "q", "wrong", "two", trace)
