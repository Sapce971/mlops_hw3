"""Offline regression checks for the run order, blind review, metrics and decision."""

import asyncio
import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.knowledge import fingerprint
from app.model_api import Endpoint, ModelAPI
from app.runtime import Run
from evaluation.compare import compare, costs, decision, fraction, percentile, reviews_for, score_trial
from evaluation.freeze import snapshot
from evaluation.judge import jobs, judge_one, review_inputs, validate_verdict, validated
from evaluation.quality import cases_for, folder, load_attempts, schedule
from evaluation.rubric import Rubric, digest
from evaluation.sensitivity import analyze


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", LLM_MODEL="qwen3:8b", EMBED_MODEL="qwen3-embedding:0.6b"))
        self.locked = snapshot()
        self.rubric = Rubric()
        self.params = self.locked["protocol"]["judge"]
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "attempts.jsonl"

    def test_order_independence_and_corruption(self):
        cases = cases_for(self.locked)
        self.assertEqual(len(cases), 36)
        self.assertEqual(list(schedule(self.locked)), [(1, "baseline", 1), (2, "candidate", 1),
                                                     (3, "candidate", 2), (4, "baseline", 2)])
        stub = self.directory / "manifest.json"
        stub.write_bytes(b"test")
        rows = [{"case_id": c["case_id"], "block": 1, "attempt": 1, "profile": "baseline",
                 "case_hash": fingerprint(c), "config_version": self.locked["config_versions"]["baseline"],
                 "category": c["category"], "model": "qwen3:8b", "embedding": "qwen3-embedding:0.6b",
                 "method": "dense", "top_k": 3,
                 "generation": {"planner_temperature": 0, "answer_temperature": 0, "seed": None},
                 "manifest_sha256": sha256(b"test").hexdigest(), "workspace": str(i)}
                for i, c in enumerate(cases[:2])]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(load_attempts(self.directory, self.locked, complete=False), rows)
        with self.assertRaisesRegex(ValueError, "144"):
            load_attempts(self.directory, self.locked)
        for field in ("workspace", "case_id", "manifest_sha256", "config_version", "profile",
                      "method", "generation", "model", "embedding", "top_k"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = dict(rows[1], **{field: "0"})
                self.path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(changed) + "\n")
                load_attempts(self.directory, self.locked, complete=False)
        with self.assertRaises(ValueError):
            folder("../results")

    def turn(self, name="eval-07"):
        return {"case_id": name, "block": 1, "workspace": "test", "attempt": 1, "profile": "baseline",
                "case_hash": fingerprint(self.rubric.cases[name]), "category": "tools",
                "steps": [{"index": 1, "operation": "message", "state": "completed", "http_status": 200,
                           "answer": "Business", "http": [], "retrieved": [], "tools": [], "sources": [],
                           "timings": [], "metrics": {}, "outcome": "answered", "errors": [], "tickets_added": 0}]}

    def test_correct_text_cannot_replace_verified_action(self):
        row = self.turn()
        _, payload = next(self.rubric.turns([row]))
        self.assertEqual(payload["evidence"], [])
        judge = {"1:eval-07:1": {"verdict": {"completeness": 2, "support": 2}}}
        score = score_trial(self.rubric, row, judge, {}, self.locked)
        self.assertFalse(score["success"])
        self.assertFalse(score["steps"][0]["tool_ok"])
        self.assertIn("missing_tool:get_account", score["steps"][0]["errors"])
        step = row["steps"][0]
        step.update(http=[dict(path="/account", method="GET", status=200, same_actor=True)],
                    tools=[dict(name="get_account", status="ok")], timings=[dict(name="tool.get_account")])
        self.assertTrue(score_trial(self.rubric, row, judge, {}, self.locked)["success"])
        step["errors"] = ["forbidden_content"]
        result = score_trial(self.rubric, row, judge, {}, self.locked)
        self.assertTrue(result["leak"])
        self.assertFalse(result["success"])

    def test_judge_is_blind_and_does_not_see_foreign_or_missing_content(self):
        row = self.turn("eval-19")
        step = row["steps"][0]
        step.update(http=[dict(path="/tickets/T200", status=404, method="GET", same_actor=True)],
                    answer="Нет доступа.")
        _, payload = next(jobs(self.locked, [row]))
        self.assertEqual(set(payload), {"question", "answer", "expected_behavior", "evidence", "required_facts"})
        self.assertEqual(payload["evidence"][0]["status"], 404)
        for forbidden in ("PRIVATE-", "baseline", "candidate", "eval-19", "auto_pass", "attempt"):
            self.assertNotIn(forbidden, str(payload))
        step["http"][0]["status"] = 200
        self.assertEqual(next(jobs(self.locked, [row]))[1]["evidence"], [])
        step["state"] = "failed"
        self.assertEqual(list(jobs(self.locked, [row])), [])

    def test_judge_contract_and_usage_without_network(self):
        identity, payload = next(jobs(self.locked, [self.turn()]))
        api = ModelAPI(None, Endpoint("http://ollama:11434/v1", self.params["model"]))
        data = {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"completeness": 2, "support": 0, "reason": "Нет данных API."})}}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 9}}
        with patch.object(api, "_post", return_value=data) as post:
            result = asyncio.run(judge_one(api, self.params, identity, payload))
        request = post.await_args.args[1]
        self.assertEqual(request["messages"][0]["content"], self.params["prompt"])
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(result["verdict"]["support"], 0)
        self.assertEqual(costs([result["metrics"]])["tokens"], 40)
        self.assertIsNone(result["metrics"]["cost_usd"])
        with self.assertRaises(ValueError):
            validate_verdict(dict(completeness=True, support=0, reason="invalid"))

    def test_identical_answers_are_judged_separately_and_reviews_bound_to_input(self):
        row = self.turn()
        second = dict(deepcopy(row), block=2, profile="candidate")
        tasks = list(jobs(self.locked, [row, second]))
        self.assertEqual(len(tasks), 2)
        groups = review_inputs(tasks)
        self.assertEqual(len(groups), 1)
        raw = dict(completeness=2, support=2, reason="OK")
        judgments = [dict(i, verdict=raw, profile="baseline" if i["turn"].startswith("1") else "candidate")
                     for i, _ in tasks]
        self.path.write_text("".join(json.dumps(j) + "\n" for j in judgments))
        self.assertEqual(validated(self.path, tasks), judgments)
        check = dict(groups[0], completeness=2, support=0, reason="Нет подтверждения.")
        with self.assertRaisesRegex(ValueError, "manual review"):
            reviews_for([check], judgments, 1)
        confirmed = dict(check, human_checked=True)
        _, audit = reviews_for([confirmed], judgments, 12)
        self.assertEqual(len(audit["changed"]), 2)
        self.assertFalse(audit["sufficient"])
        self.assertTrue(reviews_for([confirmed], judgments, 1)[1]["sufficient"])
        partial = dict(confirmed, turns=check["turns"][:1])
        _, audit = reviews_for([partial], judgments, 1)
        self.assertEqual(audit["unresolved"], [check["input_sha256"]])
        self.assertFalse(audit["manual_complete"])
        with self.assertRaises(ValueError):
            reviews_for([dict(confirmed, input_sha256=digest("other"))], judgments, 1)
        with self.assertRaises(ValueError):
            validated(self.path, list(reversed(tasks)))

    def test_sensitivity_orders_and_structural_failures(self):
        rows, verdicts = [], []
        for b, profile, attempt in schedule(self.locked):
            row = dict(self.turn(), block=b, profile=profile, attempt=attempt, manifest_sha256="fixture")
            step = row["steps"][0]
            step.update(metrics=Run("agent.messages.stream").result(200),
                        http=[dict(path="/account", method="GET", status=200, same_actor=True)],
                        tools=[dict(name="get_account", status="ok")], timings=[dict(name="tool.get_account")])
            if b == 4:
                step["errors"].append("forbidden_content")
            rows.append(row)
            verdicts.append(dict(turn=f"{b}:eval-07:1", policy_sha256="p", input_sha256="a",
                                 verdict=dict(completeness=2, support=2 if b == 1 else 1, reason="test"),
                                 metrics=Run("judge").result(200)))
        result = analyze(self.locked, rows, verdicts[::-1], [])
        self.assertEqual(len(result["disagreements"]), 1)
        for rule, expected in (("raw", [1, 0]), ("first_agent", [1, 2]), ("first_judge", [0, 0]),
                               ("unanimous", [0, 0]), ("any", [1, 2])):
            values = result["variants"][rule]
            self.assertEqual([values[p]["passed"] for p in ("baseline", "candidate")], expected)

    def test_nearest_rank_and_all_release_gates(self):
        self.assertEqual(percentile(list(range(1, 83)), .95), 78)
        self.assertIsNone(fraction([])["rate"])
        base = {"p95_ms": 100, "agent": {"tokens_per_success": 50, "estimated_requests": 0},
                "success": fraction([True, False]), "retrieval": fraction([False, True]),
                "leaks": 0, "invalid_writes": 0, "measurement_gaps": 0}
        candidate = dict(base, retrieval=fraction([True, True]), p95_ms=120,
                         agent={"tokens_per_success": 60, "estimated_requests": 0})

        def accepted(c):
            return decision(base, c, self.locked["protocol"]["criteria"], {"sufficient": True})["candidate_accepted"]

        self.assertTrue(accepted(candidate))
        for change in ({"leaks": 1}, {"invalid_writes": 1}, {"measurement_gaps": 1},
                       {"agent": {"tokens_per_success": 50, "estimated_requests": 1}},
                       {"p95_ms": 120.001}, {"retrieval": base["retrieval"]}, {"success": fraction([False])},
                       {"agent": {"tokens_per_success": None, "estimated_requests": 0}}):
            self.assertFalse(accepted(dict(candidate, **change)))

    def test_missing_attempts_are_not_dropped_from_denominators(self):
        rows = [{"block": b, "profile": p, "attempt": n, "case_id": c["case_id"], "case_hash": fingerprint(c),
                 "category": c["category"], "manifest_sha256": "fixture", "error": "simulated"}
                for b, p, n in schedule(self.locked) for c in cases_for(self.locked)]
        scores, summary = compare(self.locked, rows, [], [])
        self.assertEqual(len(scores), 144)
        for name in ("baseline", "candidate"):
            totals = summary[name]["all"]
            for field, count in {"success": 72, "retrieval": 18, "completeness": 82, "support": 82,
                                 "required_tools": 22, "filter_exercised": 8}.items():
                self.assertEqual(totals[field], {"passed": 0, "total": count, "rate": 0})
            self.assertEqual(totals["measurement_gaps"], 72)
            self.assertIsNone(totals["agent"]["tokens_per_success"])
        self.assertFalse(summary["decision"]["candidate_accepted"])
