"""Load the supplied fixtures without resetting state created by the services."""

import asyncio
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from .knowledge import index_current
from .model_api import Endpoint, ModelAPI
from .storage import connect, migrate, schema_name

DATA = Path(__file__).resolve().parents[1] / "data"


def counts(conn: psycopg.Connection) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("""
            SELECT (SELECT count(*) FROM accounts) AS accounts,
                   (SELECT count(*) FROM identities) AS identities,
                   (SELECT count(*) FROM service_statuses) AS service_statuses,
                   (SELECT count(*) FROM tickets) AS tickets,
                   count(*) AS documents,
                   count(*) FILTER (WHERE status = 'current') AS current_documents
            FROM documents
        """).fetchone()


def load_fixtures(conn: psycopg.Connection, state: dict, documents: list[dict]):
    if state["schema_version"] != 1:
        raise ValueError("Unsupported service state schema")

    with conn.cursor() as cur:
        cur.executemany("""
            INSERT INTO accounts (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
            VALUES (%(tenant_id)s, %(name)s, %(plan)s, %(region)s,
                    %(storage_used_gib)s, %(storage_limit_gib)s)
            ON CONFLICT (tenant_id) DO NOTHING
        """, state["accounts"])
        cur.executemany("""
            INSERT INTO identities (user_id, tenant_id, role)
            VALUES (%(user_id)s, %(tenant_id)s, %(role)s)
            ON CONFLICT (user_id) DO NOTHING
        """, state["identities"])
        cur.executemany("""
            INSERT INTO service_statuses (region, service_id, status, incident_id, description)
            VALUES (%(region)s, %(service_id)s, %(status)s, %(incident_id)s, %(description)s)
            ON CONFLICT (region, service_id) DO NOTHING
        """, state["service_statuses"])
        cur.executemany("""
            INSERT INTO tickets (ticket_id, tenant_id, user_id, service_id,
                                 subject, description, priority, status)
            VALUES (%(ticket_id)s, %(tenant_id)s, %(user_id)s, %(service_id)s,
                    %(subject)s, %(description)s, %(priority)s, %(status)s)
            ON CONFLICT (ticket_id) DO NOTHING
        """, state["tickets"])
        cur.executemany("""
            INSERT INTO documents (document_id, version, title, text,
                                   scope, tenant_id, status, source_kind)
            VALUES (%(document_id)s, %(version)s, %(title)s, %(text)s, %(scope)s,
                    %(tenant_id)s, %(status)s, %(source_kind)s)
            ON CONFLICT (document_id, version) DO NOTHING
        """, documents)


def prepare_versions(conn: psycopg.Connection, documents: list[dict]) -> list[dict]:
    """Retire superseded versions without reviving them on an older seed."""
    stored = {}
    current = {}
    for (doc,) in conn.execute("SELECT to_jsonb(d) FROM documents d"):
        stored[doc["document_id"], doc["version"]] = doc
        if doc["status"] == "current":
            current[doc["document_id"]] = doc["version"]

    additions = []
    seen = set()
    for doc in documents:
        name, revision = doc["document_id"], doc["version"]
        key = (name, revision)
        if key in seen:
            raise ValueError("Duplicate document version")
        seen.add(key)
        previous = stored.get(key)
        if previous and dict(previous, status=doc["status"]) != doc:
            raise ValueError(f"Changed content or access requires a new version of {name}")
        active = current.get(name)
        retiring = doc["status"] == "obsolete" and active == revision
        replacing = not previous and doc["status"] == "current" and active and revision > active
        if retiring or replacing:
            conn.execute("""
                UPDATE documents SET status = 'obsolete' WHERE document_id = %s AND version = %s
            """, (name, active))
        if not previous:
            additions.append(dict(doc, status="obsolete") if active and revision < active else doc)
    return additions


async def build_index(conn: psycopg.Connection) -> dict:
    async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"])) as client:
        return await index_current(conn, ModelAPI(client, Endpoint.from_env("EMBED")))


def seed(scenario: UUID | None = None, *, index: bool = False, documents: list[dict] | None = None) -> dict:
    """Offline fixtures for tests, or a single atomic import and index for make seed."""
    state = json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))
    if documents is None:
        with (DATA / "knowledge.jsonl").open(encoding="utf-8") as source:
            documents = [json.loads(line) for line in source if line.strip()]

    with connect(scenario) as conn:
        installed = migrate(conn, scenario)
        before = counts(conn)
        if index:
            documents = prepare_versions(conn, documents)
        load_fixtures(conn, state, documents)
        result = {"migrations": installed, "before": before, "after": counts(conn)}
        if index:
            result["index"] = asyncio.run(build_index(conn))
    return result


@contextmanager
def isolated_scenario():
    """Yield a fresh, seeded workspace shared by connections for one test attempt."""
    scenario = uuid4()
    seed(scenario)
    try:
        yield scenario
    finally:
        with connect(scenario) as conn:
            schema = sql.Identifier(schema_name(scenario))
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


if __name__ == "__main__":
    print(json.dumps(seed(index=True), indent=2))
