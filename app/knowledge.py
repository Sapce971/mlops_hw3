"""Build a versioned pgvector index from the current source documents."""

import json
import os
import tomllib
from hashlib import sha256
from pathlib import Path

import psycopg

from .model_api import Endpoint, ModelAPI, ModelResponseError

_COMMON = tomllib.loads(Path(__file__).with_name("rag.toml").read_text(encoding="utf-8"))
VARIANTS = _COMMON.pop("variants")
PROFILE = os.getenv("NIMBUSDESK_CONFIG", "baseline")


def settings_for(profile: str) -> dict:
    if profile not in VARIANTS or VARIANTS[profile] not in {"dense", "hybrid"}:
        raise ValueError("Unknown retrieval profile or method")
    search = dict(_COMMON["search"], method=VARIANTS[profile])
    if search["top_k"] <= 0 or search["rrf_constant"] <= 0:
        raise ValueError("Expected positive ranking parameters")
    return {**_COMMON, "search": search}


SETTINGS = settings_for(PROFILE)
INDEX = SETTINGS["index"]


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def index_version(endpoint: Endpoint) -> str:
    spec = [endpoint.base_url, endpoint.model, INDEX["chunk_chars"]]
    return f"{INDEX['version']}-{fingerprint(spec)}"


def split_text(text: str, limit: int = INDEX["chunk_chars"]):
    """Keep the original whitespace so each range is an exact source slice."""
    if not text.strip() or limit < 1:
        raise ValueError("Expected a non-empty document and a positive chunk size")
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            for mark in ("\n", ". ", " "):
                boundary = text.rfind(mark, start + limit // 2, end)
                if boundary >= 0:
                    end = boundary + len(mark)
                    break
        yield start, end, text[start:end]
        start = end


async def index_current(conn: psycopg.Connection, embeddings: ModelAPI) -> dict:
    """Caller holds the seed lock. A failed batch rolls back the entire publication."""
    version = index_version(embeddings.endpoint)
    docs = [row[0] for row in conn.execute("""
        SELECT to_jsonb(d) FROM documents d WHERE status = 'current' ORDER BY document_id
    """)]
    corpus = fingerprint(docs)
    cached = {
        (doc_id, revision, chunk_id): dims
        for doc_id, revision, chunk_id, dims in conn.execute("""
            SELECT document_id, version, chunk_id, vector_dims(embedding)
            FROM document_chunks WHERE index_version = %s
        """, (version,))
    }
    missing = []
    dimensions = set(cached.values())
    total = 0
    for doc in docs:
        for i, (start, end, content) in enumerate(split_text(doc["text"])):
            key = (doc["document_id"], doc["version"], str(i))
            total += 1
            if key not in cached:
                missing.append((key, start, end, content, doc["title"]))

    size = INDEX["batch_size"]
    for offset in range(0, len(missing), size):
        batch = missing[offset:offset + size]
        vectors = await embeddings.embed([f"{title}\n{body}" for _, _, _, body, title in batch])
        dimensions.update(map(len, vectors))
        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO document_chunks (document_id, version, chunk_id, index_version,
                                             start_pos, end_pos, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
            """, [
                (*key, version, start, end, body, json.dumps(vector, allow_nan=False))
                for (key, start, end, body, _), vector in zip(batch, vectors, strict=True)
            ])

    if len(dimensions) != 1 or not total:
        raise ModelResponseError("Empty index or inconsistent embedding dimensions")
    dims = dimensions.pop()
    conn.execute("""
        INSERT INTO knowledge_index (index_version, corpus_version, dimensions)
        VALUES (%s, %s, %s)
        ON CONFLICT (singleton) DO UPDATE SET index_version = excluded.index_version,
            corpus_version = excluded.corpus_version, dimensions = excluded.dimensions
    """, (version, corpus, dims))
    return {"index_version": version, "corpus_version": corpus, "dimensions": dims,
            "active_chunks": total, "embedded": len(missing)}
