"""Check the running stack from the Compose network without invoking inference."""

import os
import sys

import httpx
import psycopg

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
    url = os.environ[f"{prefix}_BASE_URL"].rstrip("/")
    model = os.environ[f"{prefix}_MODEL"]
    key = os.environ.get(f"{prefix}_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    response = httpx.get(f"{url}/models", headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    if not any(entry["id"] == model for entry in response.json()["data"]):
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


def main():
    required = [
        check("Agent", check_service, "http://agent:8000/health", "agent"),
        check("Domain API", check_service, os.environ["DOMAIN_URL"] + "/health", "domain"),
        check("PostgreSQL", check_postgres),
        check("pgvector", check_pgvector),
        check("Phoenix", check_service, os.environ["PHOENIX_URL"] + "/healthz", None),
    ]
    for prefix in ("LLM", "EMBED"):
        model = os.environ[f"{prefix}_MODEL"]
        check(f"{prefix} {model}", check_model, prefix, optional=True)
    return 0 if all(required) else 1


if __name__ == "__main__":
    sys.exit(main())
