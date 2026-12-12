"""User-owned facts in PostgreSQL, with a rebuildable pgvector projection."""

import asyncio
import json
import os
import tomllib
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .knowledge import fingerprint
from .model_api import Endpoint, ModelAPI, ModelResponseError
from .storage import async_session, connect, migrate, one, rows

CONFIG = tomllib.loads(Path(__file__).with_name("dialogs.toml").read_text(encoding="utf-8"))
MEMORY = CONFIG["memory"]


class FactValue(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str = Field(min_length=1, max_length=MEMORY["value_chars"], pattern=r"^[^\x00]+$")


class NewFact(FactValue):
    memory_key: str = Field(min_length=1, max_length=64, pattern=r"^[\w.-]+$")


def index_version(endpoint: Endpoint) -> str:
    return MEMORY["index_version"] + "-" + fingerprint([endpoint.base_url, endpoint.model])


def fact_text(fact: dict) -> str:
    return f"{fact['memory_key'].replace('_', ' ')}\n{fact['value']}"


async def list_facts(db, user_id: str):
    return await rows(db, """
        SELECT f.fact_id, f.memory_key, f.value, f.version, e.fact_id IS NOT NULL AS indexed
        FROM memory_facts f LEFT JOIN memory_embeddings e
          ON e.fact_id = f.fact_id AND e.version = f.version AND e.index_version = %s
        WHERE f.user_id = %s AND f.deleted_at IS NULL ORDER BY f.memory_key
    """, (index_version(Endpoint.from_env("EMBED")), user_id))


async def create_fact(db, user_id: str, draft: NewFact):
    fact = await one(db, """
        INSERT INTO memory_facts AS f (user_id, memory_key, value) VALUES (%s, %s, %s)
        ON CONFLICT (user_id, memory_key) DO UPDATE
            SET value = excluded.value, version = f.version + 1, deleted_at = NULL
            WHERE f.deleted_at IS NOT NULL
        RETURNING fact_id, memory_key, value, version
    """, (user_id, draft.memory_key, draft.value))
    if not fact:
        raise HTTPException(409, "Memory key already exists")
    return fact


async def change_fact(db, user_id: str, fact_id: UUID, version: int, value: str | None):
    async with db.transaction():
        current = await one(db, """
            SELECT version FROM memory_facts
            WHERE user_id = %s AND fact_id = %s AND deleted_at IS NULL FOR UPDATE
        """, (user_id, fact_id))
        if not current:
            raise HTTPException(404, "Memory fact not found")
        if current["version"] != version:
            raise HTTPException(409, "Memory version changed")
        fact = await one(db, """
            UPDATE memory_facts SET value = %s, version = version + 1,
                deleted_at = CASE WHEN %s THEN now() END
            WHERE fact_id = %s RETURNING fact_id, memory_key, value, version, deleted_at
        """, (value, value is None, fact_id))
        if value is None:
            await db.execute("DELETE FROM memory_embeddings WHERE fact_id = %s", (fact_id,))
        await db.execute("UPDATE identities SET memory_epoch = memory_epoch + 1 WHERE user_id = %s",
                         (user_id,))
        return fact


async def publish(db, fact: dict, version: str, vector: list[float]) -> bool:
    # Lock and recheck after inference. A late worker cannot undo an edit or deletion.
    cur = await db.execute("""
        INSERT INTO memory_embeddings (fact_id, version, index_version, embedding)
        SELECT fact_id, version, %s, %s::vector FROM memory_facts
        WHERE fact_id = %s AND version = %s AND deleted_at IS NULL FOR UPDATE
        ON CONFLICT (fact_id, index_version) DO UPDATE
        SET version = excluded.version, embedding = excluded.embedding
    """, (version, json.dumps(vector, allow_nan=False), fact["fact_id"], fact["version"]))
    return cur.rowcount == 1


async def index_fact(db, fact: dict, embeddings: ModelAPI):
    try:
        vector, = await embeddings.embed([fact_text(fact)])
    except (httpx.HTTPError, ModelResponseError):
        # The committed fact remains authoritative. make reindex can repair the projection.
        return {**fact, "indexed": False}
    indexed = await publish(db, fact, index_version(embeddings.endpoint), vector)
    return {**fact, "indexed": indexed}


async def search(db, user_id: str, query: str, embeddings: ModelAPI):
    version = index_version(embeddings.endpoint)
    counts = await one(db, """
        SELECT count(*) AS total, count(*) FILTER (
            WHERE f.deleted_at IS NOT NULL OR f.version <> e.version
        ) AS discarded
        FROM memory_embeddings e JOIN memory_facts f USING (fact_id)
        WHERE f.user_id = %s AND e.index_version = %s
    """, (user_id, version))
    trace = {
        "index_version": version, "filters": ["owner", "not_deleted", "current_version"],
        "stale_discarded": counts["discarded"], "top_k": MEMORY["top_k"], "hits": [],
    }
    if counts["total"] == counts["discarded"]:
        return [], trace, None
    vector, = await embeddings.embed([query])
    # Only the owner and exact current version can supply text. Filter before LIMIT.
    hits = await rows(db, """
        SELECT f.fact_id, f.memory_key, f.value, f.version,
               1 - (e.embedding <=> %s::vector) AS score
        FROM memory_embeddings e JOIN memory_facts f USING (fact_id, version)
        WHERE f.user_id = %s AND f.deleted_at IS NULL AND e.index_version = %s
          AND vector_dims(e.embedding) = %s
        ORDER BY score DESC, f.fact_id LIMIT %s
    """, (json.dumps(vector, allow_nan=False), user_id, version, len(vector), MEMORY["top_k"]))
    trace["hits"] = [{"fact_id": str(h["fact_id"]), "version": h["version"], "score": h["score"]}
                     for h in hits]
    return hits, trace, vector


async def reindex(db, embeddings: ModelAPI):
    facts = await rows(db, """
        SELECT fact_id, memory_key, value, version FROM memory_facts
        WHERE deleted_at IS NULL ORDER BY fact_id
    """)
    version = index_version(embeddings.endpoint)
    vectors = []
    size = MEMORY["batch_size"]
    for offset in range(0, len(facts), size):
        batch = facts[offset:offset + size]
        vectors.extend(await embeddings.embed([fact_text(fact) for fact in batch]))
    if len({len(v) for v in vectors}) > 1:
        raise ModelResponseError("Inconsistent memory vector dimensions")
    written = 0
    async with db.transaction():
        for fact, vector in zip(facts, vectors, strict=True):
            written += await publish(db, fact, version, vector)
        removed = await db.execute("""
            DELETE FROM memory_embeddings e WHERE NOT EXISTS (
                SELECT FROM memory_facts f WHERE f.fact_id = e.fact_id
                    AND f.version = e.version AND f.deleted_at IS NULL
            )
        """)
    return {"index_version": version, "indexed": written,
            "changed_during_rebuild": len(facts) - written, "removed_stale": removed.rowcount}


async def rebuild(scenario: UUID | None = None):
    timeout = float(os.environ["MODEL_TIMEOUT"])
    async with async_session(scenario) as db, httpx.AsyncClient(timeout=timeout) as client:
        return await reindex(db, ModelAPI(client, Endpoint.from_env("EMBED")))


if __name__ == "__main__":
    with connect() as db:
        migrate(db, None)
    print(json.dumps(asyncio.run(rebuild()), indent=2))
