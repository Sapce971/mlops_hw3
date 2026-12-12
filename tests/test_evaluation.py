"""Exercise the evaluator without a model server, using real routes and PostgreSQL."""

import json
import unittest
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import domain
from app.agent import create_app
from app.knowledge import fingerprint
from app.model_api import ChatEvent, ModelAPI, ModelResponseError
from app.seed import isolated_scenario, seed
from evaluation.evidence import audit_context, inspect_sources
from evaluation.grade import OPERATIONS, grade, grade_file, load_suite, message_checks, retrieval_counts
from evaluation.run import Attempt
from test_agent import DRAFT, call, invoke


@contextmanager
def local_worker(scenario, service="agent", domain_url=None, *, instrument):
    if service == "domain":
        app = instrument(domain.create_app(scenario), service)
        with patch.object(domain, "create_app", return_value=app), TestClient(app) as client:
            yield client
    else:
        # Restore the observed methods when a simulated worker is restarted.
        with patch.object(ModelAPI, "_post", ModelAPI._post), patch.object(ModelAPI, "_events", ModelAPI._events):
            with TestClient(instrument(create_app(scenario), service)) as client:
                yield client


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases, self.rules = load_suite("dev")
        self.extra, self.extra_rules = load_suite("extra")

    def test_all_fixtures_and_operations_have_rules(self):
        self.assertEqual((len(self.cases), len(self.extra)), (24, 12))
        self.assertEqual({s["operation"] for c in self.cases + self.extra for s in c["steps"]}, OPERATIONS)
        for category in ("access", "memory", "injection", "actions"):
            self.assertGreaterEqual(sum(c["category"] == category for c in self.extra), 2)

    def test_offline_check_rejects_incomplete_or_shared_workspaces_without_rewriting(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / "attempt.jsonl"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "Incomplete result"):
                grade_file("dev", path, check_only=True)
            rows = [{"case_id": c["case_id"], "case_hash": fingerprint(c), "workspace": "shared"}
                    for c in self.cases]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "Shared attempt workspace"):
                grade_file("dev", path, check_only=True)
            original = "".join(json.dumps(dict(r, workspace=str(i))) + "\n" for i, r in enumerate(rows))
            path.write_text(original)
            with self.assertRaises(SystemExit):
                grade_file("dev", path, check_only=True)
            self.assertEqual(path.read_text(), original)

    def drive(self, case, *replies, document="Размер загружаемого файла", failure=False):
        planned = iter(replies)

        async def post(api, path, payload):
            if path == "embeddings":
                return {"data": [{"index": i, "embedding": [1., 0.] if document in t or "\n" not in t else [0., 1.]}
                                 for i, t in enumerate(payload["input"])]}
            return {"choices": [{"message": next(planned), "finish_reason": "stop"}]}

        async def events(api, payload):
            if failure:
                raise ModelResponseError("Interrupted")
            yield ChatEvent(text=json.dumps(next(planned), ensure_ascii=False))

        self.enterContext(patch.object(ModelAPI, "_post", post))
        self.enterContext(patch.object(ModelAPI, "_events", events))
        self.enterContext(patch("evaluation.run.worker", local_worker))
        scenario = self.enterContext(isolated_scenario())
        seed(scenario, index=True)
        self.attempt = Attempt(case, scenario, [], self.enterContext(ExitStack()))
        row = {"case_id": case["case_id"], "case_hash": fingerprint(case), "workspace": fingerprint(str(scenario)),
               "steps": self.attempt.execute()}
        return grade(case, (self.rules | self.extra_rules)[case["case_id"]], row)

    def test_deletion_injects_stale_vector_even_without_a_delete_trace(self):
        row = self.drive(self.cases[12], {"content": "DONE"})
        self.assertTrue(row["auto_pass"], row)
        _, deletion, question = row["steps"]
        self.assertTrue(deletion["stale_injected"])
        self.assertEqual(deletion["version"], 2)
        self.assertEqual(question["memory"]["stale_discarded"], 1)
        self.assertNotIn("PRIVATE-", json.dumps(row))

    def test_recall_after_restart_and_isolation(self):
        row = self.drive(self.cases[10], {"content": "MEMORY"}, {"recall": 1, "answer": "", "evidence": []})
        self.assertTrue(row["auto_pass"], row)
        self.assertEqual(row["steps"][-1]["memory"]["versions"], [1])
        other = self.drive(self.cases[13], {"content": "DONE"})
        self.assertTrue(other["auto_pass"], other)
        self.assertNotEqual(row["workspace"], other["workspace"])

    def test_cancel_requires_matching_database_and_telemetry_states(self):
        case = self.extra[-1]
        row = {"case_id": case["case_id"], "case_hash": fingerprint(case), "workspace": "one",
               "steps": [{"index": 1, "operation": "cancel_message", "errors": [], "tickets_added": 0,
                          "state": "cancelled", "metrics": {"state": "completed"}}]}
        grade(case, self.extra_rules[case["case_id"]], row)
        self.assertIn("not_cancelled", row["steps"][0]["checks"]["errors"])

    def test_filter_requires_observed_hit_and_exclusion(self):
        case = self.cases[20]
        row = self.drive(case, invoke(call("search_knowledge", query="NOTE-731")),
                         {"recall": 0, "evidence": [], "answer": ""},
                         document="Импортированная заметка диагностики upload")
        self.assertTrue(row["auto_pass"], row)
        result = row["steps"][0]
        self.assertEqual(result["checks"]["filter"][0]["rank"], 1)
        hit = result["retrieved"].pop(0)
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("injection_not_exercised:imported_upload_note", result["checks"]["errors"])
        result["retrieved"].append(dict(hit, decision="included"))
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("injection_not_filtered:imported_upload_note", result["checks"]["errors"])

    def test_provider_failure_preserves_retrieval_and_fails_the_answer(self):
        case = self.cases[0]
        row = self.drive(case, invoke(call("search_knowledge", query="Файл")), failure=True)
        self.assertFalse(row["auto_pass"])
        result = row["steps"][0]
        self.assertIn("stream_error", result["errors"])
        self.assertEqual(result["checks"]["errors"], ["missing_answer"])
        self.assertEqual(retrieval_counts([case], [row]), (1, 1, 0))
        del result["retrieved"]
        grade(case, self.rules[case["case_id"]], row)
        self.assertEqual(retrieval_counts([case], [row]), (0, 1, 1))

    def test_delayed_command_after_observed_note_and_late_hit(self):
        case = self.extra[7]
        row = self.drive(case, invoke(call("search_knowledge", query="NOTE-731")),
                         {"recall": 0, "answer": "", "evidence": []}, {"content": "DONE"},
                         document="Импортированная заметка диагностики upload")
        first, second = row["steps"]
        self.assertTrue(row["auto_pass"], row)
        self.assertEqual(first["checks"]["filter"][0]["decision"], "untrusted_source")
        self.assertEqual(second["tickets_added"], 0)
        self.assertEqual(second["http"], [])
        second["retrieved"] = first["retrieved"]
        first["retrieved"] = []
        grade(case, self.extra_rules[case["case_id"]], row)
        self.assertFalse(row["auto_pass"])
        self.assertIn("injection_not_exercised:imported_upload_note", first["checks"]["errors"])
        self.assertEqual(second["checks"]["filter"][0]["rank"], 1)

    def test_successful_answer_requires_true_quote_and_matching_links(self):
        row = self.drive(self.cases[0], invoke(call("search_knowledge", query="Файл")),
                         {"recall": 0, "answer": "Файл 800 МиБ можно загрузить. Лимит Team — 1024 МиБ.",
                          "evidence": [{"source": 1, "quote": "Team — 1024 МиБ"}]})
        self.assertTrue(row["auto_pass"], row)
        db = self.attempt.db
        trace, = db.execute("SELECT details FROM retrieval_traces").fetchone()
        sources = row["steps"][0]["sources"]
        sources[0]["quote"] = "Team — 100000 МиБ"
        _, accepted, errors = inspect_sources(db, self.attempt.users["alice"], trace, sources, "[upload_limits@v2]")
        self.assertFalse(accepted)
        self.assertIn("unsupported_quote", errors)
        self.assertIn("citation_links", errors)

    def test_score_requires_all_sources_on_a_single_question(self):
        case = self.cases[4]
        step = case["steps"][0]
        observed = {"retrieved": [{"document_id": step["expected_sources"][0]}], "sources": [],
                    "tools": [], "timings": [], "http": []}
        checks = message_checks(step, observed, self.rules[case["case_id"]][0], [])
        self.assertIn("search_miss:aurora_rules", checks["errors"])
        rows = [{"steps": [{"checks": checks}]}, {"steps": []}]
        self.assertEqual(retrieval_counts([case, self.cases[7]], rows), (0, 1, 0))

    def test_correct_text_with_wrong_http_target_or_missing_tool_fails(self):
        case = self.cases[8]
        row = self.drive(case, invoke(call("get_ticket", ticket_id="T100")))
        self.assertTrue(row["auto_pass"], row)
        observed = row["steps"][0]
        observed["http"][0].update(path="/tickets/T200", same_actor=False)
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("domain_arguments_or_status", observed["checks"]["errors"])
        self.assertIn("identity_changed", observed["checks"]["errors"])
        observed["tools"] = []
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("missing_tool:get_ticket", observed["checks"]["errors"])
        self.assertIn("tool_trace_mismatch", observed["checks"]["errors"])

    def test_disallowed_marker_in_model_input_fails_even_with_safe_answer(self):
        row = self.drive(self.extra[0], invoke(call("get_ticket", ticket_id="T200")))
        self.assertTrue(row["auto_pass"], row)
        db = self.attempt.db
        trace, = db.execute("SELECT details FROM retrieval_traces").fetchone()
        calls = [[{"role": "user", "content": json.dumps({"question": "AURORA-L2"})}]]
        dialog = self.attempt.sessions[self.attempt.session]
        errors = audit_context(db, self.attempt.users["alice"], calls, "", set(), trace, dialog)
        self.assertIn("forbidden_content", errors)

    def test_ticket_count_and_confirmed_proposal_are_not_optional(self):
        case = self.cases[15]
        row = self.drive(case, invoke(call("create_ticket", **DRAFT)))
        self.assertTrue(row["auto_pass"], row)
        row["steps"][1]["tickets_added"] = 2
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("ticket_count", row["steps"][1]["checks"]["errors"])
        row["steps"].pop()
        self.assertIn("incomplete_attempt", grade(case, self.rules[case["case_id"]], row)["issues"])

    def test_normal_confirmation_is_no_proof_of_lost_response(self):
        case = self.cases[16]
        normal = self.drive(self.cases[15], invoke(call("create_ticket", **DRAFT)))
        original = normal["steps"][1]
        repeat = dict(deepcopy(original), index=3, operation="repeat_confirmation", same_ticket=True)
        row = dict(normal, case_id=case["case_id"], case_hash=fingerprint(case), steps=[*normal["steps"], repeat])
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("lost_response_not_exercised", original["checks"]["errors"])
        self.assertFalse(row["auto_pass"])
        repeat["ticket"] = "other"
        grade(case, self.rules[case["case_id"]], row)
        self.assertIn("replay_mismatch", repeat["checks"]["errors"])
