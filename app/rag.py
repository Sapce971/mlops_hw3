"""Access-controlled vector retrieval and answers with checked source references."""

import asyncio
import json
from uuid import UUID

import httpx
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import runtime
from .knowledge import SETTINGS, fingerprint, index_version
from .model_api import ModelAPI, ModelResponseError
from .storage import connect

SEARCH = SETTINGS["search"]
ANSWER = SETTINGS["answer"]
UNKNOWN = "В доступных документах нет достаточных сведений для ответа."


class IndexUnavailable(Exception):
    pass


def nearest(scenario: UUID | None, user_id: str, vector: list[float], version: str):
    with connect(scenario) as db:
        db.row_factory = dict_row
        # The index manifest and results must refer to the same published corpus.
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        index = db.execute("""
            SELECT index_version, corpus_version FROM knowledge_index
            WHERE index_version = %s AND dimensions = %s
        """, (version, len(vector))).fetchone()
        if not index:
            raise IndexUnavailable
        rows = db.execute("""
            SELECT c.document_id, c.version, c.chunk_id, c.start_pos, c.end_pos,
                   d.scope, d.source_kind, d.title, c.content,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM document_chunks c JOIN documents d USING (document_id, version)
            JOIN identities i ON i.user_id = %s
            WHERE c.index_version = %s AND d.status = 'current'
              AND (d.scope = 'public' OR
                   (d.tenant_id = i.tenant_id AND
                    (d.scope = 'tenant' OR (d.scope = 'operator' AND i.role = 'operator'))))
            ORDER BY score DESC, c.document_id, c.version, c.start_pos
            LIMIT %s
        """, (json.dumps(vector, allow_nan=False), user_id, version, SEARCH["top_k"])).fetchall()
    return index, rows


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def select_context(rows: list[dict], budget: int):
    """Keep whole passages only. The trace never contains raw document text."""
    context, hits = [], []
    for row in rows:
        hit = {k: v for k, v in row.items() if k not in ("content", "title")}
        hits.append(hit)
        if row["source_kind"] != "manual":
            hit["decision"] = "untrusted_source"
            continue
        passage = {"source": len(context) + 1, "scope": row["scope"],
                   "title": row["title"], "text": row["content"]}
        if len(encode([*context, passage])) > budget:
            hit["decision"] = "over_budget"
            continue
        context.append(passage)
        hit.update(decision="included", source=passage["source"])
    return context, hits


async def search_knowledge(query: str, user_id: str, embeddings: ModelAPI, scenario: UUID | None,
                           *, vector: list[float] | None = None):
    if vector is None:
        vector, = await embeddings.embed([query])
    with runtime.span("knowledge.search", "RETRIEVER", top_k=SEARCH["top_k"]) as info:
        index, rows = await asyncio.to_thread(
            nearest, scenario, user_id, vector, index_version(embeddings.endpoint),
        )
        context, hits = select_context(rows, SEARCH["context_chars"])
        info["included"] = len(context)
        runtime.snapshot(search_topics=runtime.topics(query), index=index, passages=hits)
    trace = {
        **index, "metric": "cosine", "top_k": SEARCH["top_k"],
        "filters": ["current", "public_or_same_tenant", "operator_role_for_operator_scope"],
        "hits": hits, "context_chars": len(encode(context)), "budget_chars": SEARCH["context_chars"],
    }
    return context, trace


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    source: int = Field(ge=1)
    quote: str = Field(min_length=4)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    answer: str
    evidence: list[Evidence]


def verify_answer(message: dict, context: list[dict], hits: list[dict]):
    """Only the server maps passage numbers to authorized document versions."""
    try:
        draft = Draft.model_validate_json(message.get("content") or "")
    except ValidationError:
        return UNKNOWN, [], "invalid_format"
    if message.get("tool_calls"):
        return UNKNOWN, [], "insufficient_evidence"
    return verify_draft(draft, context, hits)


def verify_draft(draft: Draft, context: list[dict], hits: list[dict]):
    if not draft.answer or not draft.evidence:
        return UNKNOWN, [], "insufficient_evidence"
    allowed = {hit["source"]: hit for hit in hits if hit["decision"] == "included"}
    sources = []
    for item in draft.evidence:
        hit = allowed.get(item.source)
        if not hit or item.quote not in context[item.source - 1]["text"]:
            return UNKNOWN, [], "invalid_evidence"
        sources.append({"document_id": hit["document_id"], "version": hit["version"],
                        "chunk_id": hit["chunk_id"], "quote": item.quote})
    links = dict.fromkeys(f"[{s['document_id']}@v{s['version']}]" for s in sources)
    return draft.answer + " " + " ".join(links), sources, "answered"


def save_trace(scenario: UUID | None, trace: dict) -> UUID:
    with connect(scenario) as db:
        return db.execute(
            "INSERT INTO retrieval_traces (trace_id, details) VALUES (%s, %s) RETURNING trace_id",
            (runtime.trace_id(), Jsonb(trace))
        ).fetchone()[0]


async def generate(chat: ModelAPI, payload: dict, prompt: str = ANSWER["prompt"],
                   *, response_format: dict | None = None) -> dict:
    prompt += ANSWER["model_suffix"].get(chat.endpoint.model, "")
    return await chat.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": encode(payload)}],
        response_format=response_format or {"type": "json_object"}, max_tokens=ANSWER["max_tokens"],
        temperature=ANSWER["temperature"],
    )


async def ask(query: str, user_id: str, embeddings: ModelAPI, chat: ModelAPI, scenario: UUID | None):
    runtime.question(query)
    context, trace = await search_knowledge(query, user_id, embeddings, scenario)
    trace["config_version"] = fingerprint(SETTINGS)
    if context:
        try:
            message = await generate(chat, {"question": query, "passages": context})
        except (httpx.HTTPError, ModelResponseError):
            await asyncio.to_thread(save_trace, scenario, dict(trace, outcome="generation_error"))
            raise
        answer, sources, outcome = verify_answer(message, context, trace["hits"])
    else:
        answer, sources, outcome = UNKNOWN, [], "empty_context"
    trace["outcome"] = outcome
    trace["citations"] = [{k: v for k, v in s.items() if k != "quote"} for s in sources]
    with runtime.span("persist"):
        trace_id = await asyncio.to_thread(save_trace, scenario, trace)
    runtime.outcome(outcome)
    if run := runtime.CURRENT.get():
        run.completed = True
    return {"answer": answer, "sources": sources, "trace_id": trace_id, "trace": trace}
