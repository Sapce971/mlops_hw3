"""PostgreSQL connections and transactional migrations for one workspace."""

from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

MIGRATIONS = Path(__file__).with_name("migrations")


def schema_name(scenario: UUID | None) -> str:
    return "nimbusdesk" if scenario is None else f"scenario_{scenario.hex}"


def connection_options(scenario: UUID | None) -> dict:
    # public contains the vector extension. Test connections omit the live schema.
    return {"options": f"-c search_path={schema_name(scenario)},public", "connect_timeout": 5}


def connect(scenario: UUID | None = None) -> psycopg.Connection:
    return psycopg.connect(**connection_options(scenario))


@asynccontextmanager
async def async_session(scenario: UUID | None = None):
    """One short-lived session. Only explicit transactions span multiple statements."""
    async with await psycopg.AsyncConnection.connect(
        **connection_options(scenario), autocommit=True, row_factory=dict_row,
    ) as db:
        yield db


async def one(db: psycopg.AsyncConnection, query: str, params=()):
    return await (await db.execute(query, params)).fetchone()


async def rows(db: psycopg.AsyncConnection, query: str, params=()):
    return await (await db.execute(query, params)).fetchall()


def migrate(conn: psycopg.Connection, scenario: UUID | None) -> list[str]:
    """Hold the workspace lock through both migration and seed in the caller's transaction."""
    schema = schema_name(scenario)
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (schema,))
    conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
    if conn.execute("SELECT current_schema()").fetchone()[0] != schema:
        raise RuntimeError("Unexpected schema on the migration connection")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            filename text PRIMARY KEY,
            checksum text NOT NULL,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    applied = dict(conn.execute("SELECT filename, checksum FROM schema_migrations"))
    installed = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        script = path.read_text(encoding="utf-8")
        checksum = sha256(script.encode()).hexdigest()
        if path.name in applied:
            if applied[path.name] != checksum:
                raise RuntimeError(f"Applied migration has changed: {path.name}")
            continue
        conn.execute(script)
        conn.execute(
            "INSERT INTO schema_migrations (filename, checksum) VALUES (%s, %s)",
            (path.name, checksum),
        )
        installed.append(path.name)
    return installed
