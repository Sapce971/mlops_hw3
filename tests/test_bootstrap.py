"""Test project isolation, model selection and credential persistence without Docker."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.health import bootstrap_models
from tools import bootstrap
from tools.init_env import create_env


class BootstrapTests(unittest.TestCase):
    def test_independent_secrets_and_existing_file_preserved(self):
        with TemporaryDirectory() as tmp:
            envs = []
            for name in (".env", ".env.bootstrap"):
                target = Path(tmp) / name
                Path(str(target) + ".example").write_text("TOKEN_ALICE=\nPOSTGRES_PASSWORD=\nAPP_PORT=8001\n")
                create_env(target)
                self.assertEqual(target.stat().st_mode & 0o777, 0o600)
                self.assertIn("APP_PORT=8001", target.read_text())
                envs.append(target.read_bytes())
                create_env(target)
                self.assertEqual(target.read_bytes(), envs[-1])
            self.assertNotEqual(*envs)

    def test_isolated_compose_and_cleanup(self):
        with patch.dict(os.environ, LLM_BASE_URL="https://example.invalid", TOKEN_ALICE="private",
                        COMPOSE_PROJECT_NAME="manual", APP_PORT="8888"), \
                patch("tools.bootstrap.subprocess.run") as run, patch.object(Path, "exists", return_value=True):
            for action in ("bootstrap-down", "bootstrap-clean"):
                bootstrap.main(action)
                argv = run.call_args.args[0]
                self.assertEqual(argv[argv.index("--project-name") + 1], "nimbusdesk-bootstrap")
                self.assertEqual(argv[argv.index("--env-file") + 1], ".env.bootstrap")
                self.assertEqual("--volumes" in argv, action == "bootstrap-clean")
                for name in ("TOKEN_ALICE", "APP_PORT", "LLM_BASE_URL", "COMPOSE_PROJECT_NAME"):
                    self.assertNotIn(name, run.call_args.kwargs["env"])

    def test_cached_weights_and_seed_order(self):
        def fake(*args, **kwargs):
            if "--bootstrap-models" in args:
                return "qwen3:8b\nqwen3-embedding:0.6b\n"
            if args[-1] == "list":
                return "NAME ID SIZE\nqwen3:8b xxx 5GB\n"
        with patch("tools.bootstrap.compose", side_effect=fake) as invoke:
            bootstrap.start()
        calls = [c.args for c in invoke.call_args_list]
        self.assertEqual([c[-1] for c in calls if "pull" in c], ["qwen3-embedding:0.6b"])
        self.assertEqual(calls[-2][-1], "app.seed")
        self.assertEqual(calls[-1][-2:], ("domain", "agent"))

    def test_bootstrap_refuses_external_provider(self):
        with patch.dict(os.environ, LLM_BASE_URL="https://example.invalid/v1"):
            with self.assertRaises(SystemExit):
                list(bootstrap_models())
