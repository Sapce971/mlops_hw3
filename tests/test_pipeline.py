"""New experiments, archived evidence and grouped-review invariants."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import quality
from evaluation.compare import compare
from evaluation.freeze import snapshot
from evaluation.sensitivity import review_queue, worksheet


class PipelineTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(quality, "RESULTS", root))
        self.enterContext(patch.dict("os.environ", LLM_MODEL="qwen3:8b", EMBED_MODEL="qwen3-embedding:0.6b"))

    def test_new_run_resume_and_drift(self):
        first, data = quality.prepare("")
        other, _ = quality.prepare(None)
        self.assertNotEqual(first, other)
        manifest = first / "manifest.json"
        initial = manifest.read_bytes()
        self.assertEqual(quality.prepare(first.name), (first, data))
        self.assertEqual(json.loads(initial)["snapshot"], quality.locked_snapshot(first))
        with patch.dict("os.environ", MODEL_TIMEOUT="177"):
            with self.assertRaises(ValueError):
                quality.prepare(first.name)
            with self.assertRaises(ValueError):
                quality.locked_snapshot(first)
        self.assertEqual(manifest.read_bytes(), initial)
        for bad in ("step12", "step13", "step14", "step17", "../app"):
            with self.assertRaises(ValueError):
                quality.prepare(bad)

    def test_default_baseline_schedules_real_block_and_no_judge_check(self):
        with patch("sys.argv", ["evaluation.quality", "--run", ""]), \
                patch.object(quality, "PROFILE", "baseline"), patch.object(quality, "execute") as execute:
            quality.main()
        directory, data, block, number, offset = execute.call_args.args
        self.assertTrue(directory.name.startswith("eval-"))
        self.assertEqual((block, number, offset), (1, 1, 0))
        self.assertEqual(len(quality.cases_for(data)), 36)
        with patch.dict("os.environ", LLM_BASE_URL="http://ollama:11434/v1", EMBED_BASE_URL="http://ollama:11434/v1"), \
                patch("evaluation.quality.httpx.get") as get:
            pins = data["protocol"]["ollama_sha256"]
            get.return_value.raise_for_status.return_value.json.return_value = {"models": [
                {"name": k, "digest": v} for k, v in pins.items() if k != data["protocol"]["judge"]["model"]]}
            quality.check_models(data, include_judge=False)
            with self.assertRaisesRegex(ValueError, "gpt-oss"):
                quality.check_models(data)

    def test_review_queue_and_partial_override(self):
        inputs = [{"turns": [f"1:x:{i}", f"2:x:{i}"], "input_sha256": str(i)} for i in range(14)]
        queue = review_queue(inputs, inputs[1:], 12)
        self.assertEqual(queue, inputs[1:])
        self.assertEqual(len(review_queue(inputs, inputs[-1:], 12)), 12)
        rows = [{"block": b, "profile": p, "case_id": "x", "steps": [{"index": 1}]}
                for b, p in [(1, "baseline"), (2, "candidate")]]
        grade = {"completeness": 2, "support": 2, "reason": "OK"}
        review = dict(grade, turns=["1:x:1"], input_sha256="test", human_checked=True)
        verdicts = [dict(turn=f"{n}:x:1", input_sha256="test", verdict=grade) for n in (1, 2)]
        item = dict(question="Вопрос", answer="<test>", expected_behavior="OK", required_facts=[], evidence=[])
        sheet = worksheet([dict(inputs[1], input=item)], verdicts)
        self.assertIn("&lt;test&gt;", sheet)
        self.assertIn("[2/2](verdicts.jsonl#L2)", sheet)
        self.assertNotIn("human_checked", sheet)
        with self.assertRaisesRegex(ValueError, "all matching"):
            compare(snapshot(), rows, verdicts, [review])
