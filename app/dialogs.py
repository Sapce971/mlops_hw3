"""One running request per dialog, durable history and validated personal context."""

import asyncio
from uuid import UUID

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from pydantic import Field, ValidationError

from . import memory, rag
from .knowledge import SETTINGS, fingerprint
from .memory import CONFIG
from .model_api import ModelAPI
from .storage import one, rows


async def owned(db, user_id: str, dialog_id: UUID):
    if not await one(db, "SELECT 1 FROM dialogs WHERE user_id = %s AND dialog_id = %s",
                     (user_id, dialog_id)):
        raise HTTPException(404, "Dialog not found")


async def history(db, user_id: str, dialog_id: UUID):
    await owned(db, user_id, dialog_id)
    return await rows(db, """
        SELECT m.request_id, m.role, m.content FROM messages m JOIN requests r USING (request_id)
        WHERE r.dialog_id = %s AND r.state = 'completed' ORDER BY m.message_id
    """, (dialog_id,))


async def begin(db, user_id: str, dialog_id: UUID, key: str, query: str, config: str):
    await owned(db, user_id, dialog_id)
    # The session (not a transaction) holds this lock until the HTTP request ends.
    # A crashed worker loses the lock. Its unfinished request is safe to retire.
    lock = await one(db, "SELECT pg_try_advisory_lock(hashtextextended(%s, 1)) AS acquired",
                     (str(dialog_id),))
    if not lock["acquired"]:
        raise HTTPException(409, "Dialog is busy")
    await db.execute("""
        UPDATE requests SET state = 'failed', finished_at = now()
        WHERE dialog_id = %s AND state = 'running'
    """, (dialog_id,))
    previous = await one(db, """
        SELECT r.request_id, r.state, u.content AS query, a.content AS answer,
               r.sources, r.trace_id, t.details AS trace
        FROM requests r JOIN messages u ON u.request_id = r.request_id AND u.role = 'user'
        LEFT JOIN messages a ON a.request_id = r.request_id AND a.role = 'assistant'
        LEFT JOIN retrieval_traces t ON t.trace_id = r.trace_id
        WHERE r.dialog_id = %s AND r.idempotency_key = %s
    """, (dialog_id, key))
    if previous:
        if previous.pop("query") != query or previous["state"] != "completed":
            raise HTTPException(409, "Key belongs to a different or unfinished request")
        return previous

    async with db.transaction():
        request = await one(db, """
            INSERT INTO requests (dialog_id, idempotency_key, state, config_version, memory_epoch)
            SELECT %s, %s, 'running', %s, memory_epoch FROM identities WHERE user_id = %s
            RETURNING request_id, state, memory_epoch
        """, (dialog_id, key, config, user_id))
        await db.execute("INSERT INTO messages (request_id, role, content) VALUES (%s, 'user', %s)",
                         (request["request_id"], query))
        return request


async def recent_turns(db, dialog_id: UUID, epoch: int):
    turns = await rows(db, """
        SELECT r.request_id, u.content AS "user", a.content AS assistant
        FROM requests r JOIN messages u ON r.request_id = u.request_id AND u.role = 'user'
        JOIN messages a ON r.request_id = a.request_id AND a.role = 'assistant'
        WHERE r.dialog_id = %s AND r.state = 'completed' AND r.memory_epoch = %s
        ORDER BY u.message_id DESC LIMIT %s
    """, (dialog_id, epoch, CONFIG["history"]["turns"]))
    history, ids = [], []
    for turn in turns:
        request_id = turn.pop("request_id")
        if len(rag.encode([turn, *history])) > CONFIG["history"]["context_chars"]:
            break
        history.insert(0, turn)
        ids.insert(0, str(request_id))
    return history, ids


def select_facts(hits: list[dict], trace: dict):
    facts = []
    for hit, details in zip(hits, trace["hits"], strict=True):
        fact = {"number": len(facts) + 1, "key": hit["memory_key"], "value": hit["value"]}
        if len(rag.encode([*facts, fact])) > CONFIG["memory"]["context_chars"]:
            details["decision"] = "over_budget"
            continue
        facts.append(fact)
        details.update(decision="included", number=fact["number"])
    trace["context_chars"] = len(rag.encode(facts))
    return facts


class DialogDraft(rag.Draft):
    recall: int = Field(ge=0)


def response_format(model: str) -> dict:
    if model not in CONFIG["dialog"]["schema_models"]:
        return {"type": "json_object"}
    return {"type": "json_schema", "json_schema": {
        "name": "dialog_answer", "strict": True, "schema": DialogDraft.model_json_schema(),
    }}


def verify(message: dict, payload: dict, trace: dict):
    try:
        draft = DialogDraft.model_validate_json(message.get("content") or "")
    except ValidationError:
        return rag.UNKNOWN, [], "invalid_format"
    number = draft.recall
    if message.get("tool_calls") or number > len(payload["memory"]):
        return rag.UNKNOWN, [], "invalid_memory"
    if not number:
        if not draft.answer and not draft.evidence:
            return "В доступных данных нет сведений для ответа.", [], "insufficient_evidence"
        return rag.verify_draft(draft, payload["passages"], trace["hits"])
    # Return exactly the user's note. It is never cited as a verified service rule.
    trace["memory"]["selected"] = number
    return "В вашей памяти сохранено «" + payload["memory"][number - 1]["value"] + "».", [], "recalled"


async def check_epoch(db, user_id: str, epoch: int):
    owner = await one(db, "SELECT memory_epoch FROM identities WHERE user_id = %s FOR SHARE",
                      (user_id,))
    if owner["memory_epoch"] != epoch:
        raise HTTPException(409, "Memory changed during the request")


async def finish(db, user_id, request, trace, answer, sources):
    async with db.transaction():
        await check_epoch(db, user_id, request["memory_epoch"])
        saved = await one(db, "INSERT INTO retrieval_traces (details) VALUES (%s) RETURNING trace_id",
                          (Jsonb(trace),))
        request_id = request["request_id"]
        await db.execute("INSERT INTO messages (request_id, role, content) VALUES (%s, 'assistant', %s)",
                         (request_id, answer))
        await db.execute("""
            UPDATE requests SET state = 'completed', finished_at = now(), trace_id = %s, sources = %s
            WHERE request_id = %s
        """, (saved["trace_id"], Jsonb(sources), request_id))
    return {"request_id": request_id, "state": "completed", "answer": answer,
            "sources": sources, "trace": trace, **saved}


async def send(db, scenario, user_id: str, dialog_id: UUID, key: str, query: str,
               embeddings: ModelAPI, chat: ModelAPI):
    config = fingerprint([CONFIG, SETTINGS, embeddings.endpoint.model, chat.endpoint.model])
    request = await begin(db, user_id, dialog_id, key, query, config)
    if request["state"] == "completed":
        return request
    try:
        vector, = await embeddings.embed([query])
        passages, trace = await rag.search_knowledge(query, user_id, embeddings, scenario, vector=vector)
        turns, turn_ids = await recent_turns(db, dialog_id, request["memory_epoch"])
        hits, trace["memory"] = await memory.search(db, user_id, vector, embeddings.endpoint)
        facts = select_facts(hits, trace["memory"])
        trace.update(config_version=config, request_id=str(request["request_id"]),
                     history={"requests": turn_ids, "context_chars": len(rag.encode(turns))})
        payload = {"question": query, "passages": passages, "memory": facts, "history": turns}
        if passages or facts:
            await check_epoch(db, user_id, request["memory_epoch"])
            message = await rag.generate(chat, payload, CONFIG["dialog"]["prompt"],
                                         response_format=response_format(chat.endpoint.model))
            answer, sources, outcome = verify(message, payload, trace)
        else:
            answer, sources, outcome = rag.UNKNOWN, [], "empty_context"
        trace["outcome"] = outcome
        trace["citations"] = [{k: v for k, v in s.items() if k != "quote"} for s in sources]
        return await finish(db, user_id, request, trace, answer, sources)
    except (Exception, asyncio.CancelledError) as exc:
        state = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        await db.execute("""
            UPDATE requests SET state = %s, finished_at = now()
            WHERE request_id = %s AND state = 'running'
        """, (state, request["request_id"]))
        raise
