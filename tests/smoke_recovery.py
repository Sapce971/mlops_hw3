"""Controlled post-disconnect check on real local Ollama and disposable databases."""

import unittest
from multiprocessing import get_context

from app.seed import isolated_scenario, seed
from evaluation.freeze import snapshot
from evaluation.grade import grade, load_suite
from evaluation.quality import check_models
from evaluation.run import run_case


class Recovery(unittest.TestCase):
    def test_recovery(self):
        check_models(snapshot(), include_judge=False)
        cases, rules = load_suite("extra")
        case = next(c for c in cases if c["case_id"] == "extra-12")
        template = self.enterContext(isolated_scenario())
        manager = self.enterContext(get_context("spawn").Manager())
        seed(template, index=True)
        for number in range(4):
            control = number == 0
            spec = dict(case, steps=case["steps"][1:]) if control else case
            row = run_case(spec, manager, template, number + 1)
            self.assertNotIn("error", row)
            message = row["steps"][-1]
            tools = [t["name"] for t in message.get("tools", [])]
            print(row["profile"], "control" if control else f"disconnect-{number}",
                  [step.get("state") for step in row["steps"]], tools, message["metrics"]["llm_calls"],
                  message["metrics"]["reason"], message.get("answer"), flush=True)
            if not control:
                scored = grade(case, rules[case["case_id"]], row)
                self.assertTrue(scored["auto_pass"], scored["issues"])
            self.assertEqual(message["state"], "completed")
            self.assertIn("Team", message["answer"])
            self.assertEqual(tools, ["get_account"])
            self.assertEqual(message["metrics"]["llm_calls"], 1)
