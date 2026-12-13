"""Check services and model lists. Bootstrap also requests a live grounded answer."""

import argparse
import os
import sys

import httpx
import psycopg

from .model_api import Endpoint

TIMEOUT = int(os.environ["HEALTH_TIMEOUT"])


class CheckFailed(Exception):
    """A diagnostic safe to show in the terminal."""


def check_service(url, expected):
    response = httpx.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    if expected:
        body = response.json()
        if not isinstance(body, dict) or body.get("service") != expected or body.get("status") != "ok":
            raise CheckFailed("Unexpected service response")
    return f"HTTP {response.status_code}"


def check_model(prefix):
    endpoint = Endpoint.from_env(prefix)
    response = httpx.get(f"{endpoint.base_url}/models", headers=endpoint.headers, timeout=TIMEOUT)
    response.raise_for_status()
    if not any(entry["id"] == endpoint.model for entry in response.json()["data"]):
        raise CheckFailed("Model missing from GET /models")
    return "listed by API"


def check_postgres():
    with psycopg.connect(connect_timeout=TIMEOUT) as conn:
        return conn.execute("SHOW server_version").fetchone()[0]


def check_pgvector():
    with psycopg.connect(connect_timeout=TIMEOUT) as conn:
        version, distance = conn.execute(
            "SELECT extversion, '[1,0]'::vector <-> '[0,0]'::vector "
            "FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        if distance != 1:
            raise CheckFailed("Unexpected vector distance")
        return version


def check(label, probe, *args, optional=False):
    try:
        result = probe(*args)
    except CheckFailed as exc:
        reason = str(exc)
    except httpx.HTTPStatusError as exc:
        reason = f"HTTP {exc.response.status_code}"
    except (httpx.RequestError, httpx.InvalidURL, psycopg.Error, KeyError, TypeError, ValueError) as exc:
        # URLs and database connection strings may include credentials.
        reason = type(exc).__name__
    else:
        print(f"[OK] {label} — {result}")
        return True
    level = "WARN" if optional else "FAIL"
    print(f"[{level}] {label} — {reason}")
    return False


def bootstrap_models():
    for prefix, name in (("LLM", "qwen3:8b"), ("EMBED", "qwen3-embedding:0.6b")):
        endpoint = Endpoint.from_env(prefix)
        if endpoint.base_url != "http://ollama:11434/v1" or endpoint.model != name:
            sys.exit(f"Unexpected {prefix} endpoint or model. Check .env.bootstrap.")
        yield name


def check_answer():
    response = httpx.post("http://agent:8000/knowledge/ask",
                          json={"query": "Какой максимальный размер одного файла на тарифе Team?"},
                          headers={"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]}, timeout=195)
    response.raise_for_status()
    result = response.json()
    if not result["answer"].strip() or not result["sources"] or result["trace"]["outcome"] != "answered":
        raise CheckFailed("No grounded answer. Inspect the trace in Phoenix.")
    return "answer with sources"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--bootstrap-models", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_models or args.probe:
        names = list(bootstrap_models())
        if args.bootstrap_models:
            print(*names, sep="\n")
            return 0
    required = [
        check("Agent", check_service, "http://agent:8000/health", "agent"),
        check("Domain API", check_service, os.environ["DOMAIN_URL"] + "/health", "domain"),
        check("PostgreSQL", check_postgres),
        check("pgvector", check_pgvector),
        check("Phoenix", check_service, os.environ["PHOENIX_URL"] + "/healthz", None),
    ]
    for prefix in ("LLM", "EMBED"):
        model = os.environ[f"{prefix}_MODEL"]
        ok = check(f"{prefix} {model}", check_model, prefix, optional=not args.strict)
        if args.strict:
            required.append(ok)
    if args.probe and all(required):
        required.append(check("Live RAG", check_answer))
    return 0 if all(required) else 1


if __name__ == "__main__":
    sys.exit(main())
