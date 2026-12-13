"""Manage the self-contained Compose project without touching the manual .env."""

import os
import subprocess
import sys
from pathlib import Path

from .init_env import create_env

PROJECT = "nimbusdesk-bootstrap"
ENV = Path(".env.bootstrap")
COMPOSE = ["docker", "compose", "--project-name", PROJECT, "--file", "compose.yaml",
           "--env-file", str(ENV), "--profile", "ollama"]


def compose(*args, capture=False):
    # Variables exported by a shell take precedence over Compose --env-file.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("COMPOSE_", "TOKEN_", "EMBED_", "LLM_", "NIMBUSDESK_"))
           and k not in {"APP_PORT", "DOMAIN_PORT", "PHOENIX_PORT", "POSTGRES_PASSWORD",
                         "HEALTH_TIMEOUT", "MODEL_TIMEOUT", "SMOKE_MAX_TOKENS"}}
    return subprocess.run([*COMPOSE, *args], env=env, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def start():
    compose("build", "agent")
    compose("up", "-d", "--wait", "--wait-timeout", "180", "db", "phoenix", "ollama")
    # Read the effective settings in the service, never dump the Compose config or secrets.
    models = compose("run", "--rm", "--no-deps", "-T", "agent", "python", "-m", "app.health",
                     "--bootstrap-models", capture=True).splitlines()
    installed = compose("exec", "-T", "ollama", "ollama", "list", capture=True)
    names = {line.split()[0] for line in installed.splitlines() if line.strip()}
    for model in models:
        if model not in names:
            print(f"Downloading {model} into the project volume")
            compose("exec", "-T", "ollama", "ollama", "pull", model)
    compose("run", "--rm", "--no-deps", "-T", "-v", "./data:/srv/data:ro",
            "agent", "python", "-m", "app.seed")
    compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "180", "domain", "agent")


def main(action):
    if action == "bootstrap":
        create_env(ENV)
    if not ENV.exists():
        sys.exit("Missing .env.bootstrap. Run make bootstrap first.")
    if action in {"bootstrap-down", "bootstrap-clean"}:
        compose("down", *(["--volumes"] if action == "bootstrap-clean" else []))
        return
    if action == "bootstrap":
        start()
    elif action != "bootstrap-health":
        sys.exit("Unknown bootstrap command")
    compose("run", "--rm", "--no-deps", "-T", "agent", "python", "-m", "app.health",
            "--strict", *(["--probe"] if action == "bootstrap" else []))
    for name, port in (("agent", 8000), ("domain", 8100), ("phoenix", 6006)):
        addr = compose("port", name, str(port), capture=True).strip()
        print(f"{name}: http://{addr}")
    print(f"Test credentials: TOKEN_* in {ENV}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except FileNotFoundError as exc:
        sys.exit(f"Missing {exc.filename}. Check the project root and Docker installation.")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Bootstrap stopped ({exc.returncode}). Check Docker Compose, ports, network and RAM. "
                 "Retry make bootstrap or use the manual host Ollama setup in reports/STARTUP.md.")
