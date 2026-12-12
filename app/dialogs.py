"""One running request per dialog, durable history and validated personal context."""

import asyncio
import os
from contextlib import aclosing
from uuid import UUID

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import from_json

from . import actions, memory, rag, runtime, tools
from .domain import Confirmation
from .knowledge import SETTINGS, fingerprint
from .memory import CONFIG
from .model_api import ModelAPI
from .storage import one, rows
from .streaming import Events


async def owned(db, user_id: str, dialog_id: UUID):
    if not await one(db, "SELECT 1 FROM dialogs WHERE user_id = %s AND dialog_id = %s",
                     (user_id, dialog_id)):
        raise HTTPException(404, "Dialog not found")


async def history(db, user_id: str, dialog_id: UUID):
    await owned(db, user_id, dialog_id)
    return await rows(db, """
        SELECT m.request_id, m.role, m.content, r.created_at,
               CASE WHEN m.role = 'assistant' THEN r.sources END AS sources
        FROM messages m JOIN requests r USING (request_id)
        WHERE r.dialog_id = %s AND r.state = 'completed' ORDER BY m.message_id
    """, (dialog_id,))


async def lock_dialog(db, user_id: str, dialog_id: UUID):
    await owned(db, user_id, dialog_id)
    # The session (not a transaction) holds this lock until the HTTP request ends.
    # A crashed worker loses the lock. Its unfinished request is safe to retire.
    lock = await one(db, "SELECT pg_try_advisory_lock(hashtextextended(%s, 1)) AS acquired",
                     (str(dialog_id),))
    if not lock["acquired"]:
        raise HTTPException(409, "Dialog is busy")


async def pending(db, dialog_id: UUID):
    row = await one(db, """
        SELECT proposal FROM requests WHERE dialog_id = %s AND proposal_state = 'pending'
    """, (dialog_id,))
    return row["proposal"] if row else None


async def save_trace(db, trace):
    return await one(db, """
        INSERT INTO retrieval_traces (trace_id, details) VALUES (%s, %s) RETURNING trace_id
    """, (runtime.trace_id(), Jsonb(trace)))


async def confirm(db, user_id: str, dialog_id: UUID, intent: Confirmation, key: str, client):
    await lock_dialog(db, user_id, dialog_id)
    row = await one(db, """
        SELECT request_id, proposal, proposal_state FROM requests
        WHERE dialog_id = %s AND proposal->>'proposal_id' = %s AND state = 'completed'
    """, (dialog_id, str(intent.proposal_id)))
    if not row:
        raise HTTPException(404, "Proposal not found")
    if row["proposal_state"] == "replaced":
        raise HTTPException(409, "Proposal has been replaced")
    try:
        with runtime.span("tool.create_ticket", "TOOL", phase="confirm"):
            ticket = await tools.confirm(client, intent, key, row["proposal"])
    except tools.ToolError as exc:
        runtime.outcome("tool_error", exc.code)
        raise HTTPException(exc.status, exc.code) from None
    trace = {"request_id": str(row["request_id"]), "outcome": "confirmed",
             "tools": [{"name": "create_ticket", "phase": "confirm", "status": "ok"}]}
    with runtime.span("persist"):
        async with db.transaction():
            await db.execute("UPDATE requests SET proposal_state = 'confirmed' WHERE request_id = %s",
                             (row["request_id"],))
            saved = await save_trace(db, trace)
    runtime.outcome("confirmed")
    return {"ticket": ticket, "trace": trace, **saved}


async def begin(db, user_id: str, dialog_id: UUID, key: str, query: str, config: str):
    await lock_dialog(db, user_id, dialog_id)
    await db.execute("""
        UPDATE requests SET state = 'failed', finished_at = now()
        WHERE dialog_id = %s AND state = 'running'
    """, (dialog_id,))
    previous = await one(db, """
        SELECT r.request_id, r.state, u.content AS query, a.content AS answer,
               r.sources, r.trace_id, t.details AS trace, r.proposal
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


class StreamDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    recall: int = Field(ge=0)
    evidence: list[rag.Evidence]
    answer: str


def response_format(model: str, schema=DialogDraft) -> dict:
    if model not in CONFIG["dialog"]["schema_models"]:
        return {"type": "json_object"}
    return {"type": "json_schema", "json_schema": {
        "name": "dialog_answer", "strict": True, "schema": schema.model_json_schema(),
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
    runtime.snapshot(selected_memory=number)
    return "В вашей памяти сохранено «" + payload["memory"][number - 1]["value"] + "».", [], "recalled"


async def stream_draft(chat, payload, trace, prompt, events):
    """Only stream the answer field once the earlier evidence is complete and valid."""
    prompt += CONFIG["stream"]["prompt"] + rag.ANSWER["model_suffix"].get(chat.endpoint.model, "")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": rag.encode(payload)}]
    stream = chat.stream(messages, max_tokens=rag.ANSWER["max_tokens"],
                         temperature=rag.ANSWER["temperature"],
                         response_format=response_format(chat.endpoint.model, StreamDraft))
    async with aclosing(stream):
        return await consume_draft(stream, payload, trace, events)


async def consume_draft(stream, payload, trace, events):
    raw = ""
    async for part in stream:
        if not part.text:
            continue
        raw += part.text
        try:
            obj = from_json(raw, allow_partial="trailing-strings")
            if not isinstance(obj, dict) or list(obj) != ["recall", "evidence", "answer"]:
                continue
            draft = DialogDraft.model_validate(obj)
        except ValueError:
            continue
        if not draft.recall and draft.answer:
            _, sources, _ = rag.verify_draft(draft, payload["passages"], trace["hits"])
            if sources:
                await events.extend(draft.answer, CONFIG["stream"]["chunk_chars"])
    # Re-parse the complete object with the same checks as the JSON endpoint.
    return verify({"content": raw}, payload, trace)


async def check_epoch(db, user_id: str, epoch: int):
    owner = await one(db, "SELECT memory_epoch FROM identities WHERE user_id = %s FOR SHARE",
                      (user_id,))
    if owner["memory_epoch"] != epoch:
        raise HTTPException(409, "Memory changed during the request")


async def finish(db, user_id, request, trace, answer, sources, proposal):
    async with db.transaction():
        await check_epoch(db, user_id, request["memory_epoch"])
        saved = await save_trace(db, trace)
        request_id = request["request_id"]
        await db.execute("INSERT INTO messages (request_id, role, content) VALUES (%s, 'assistant', %s)",
                         (request_id, answer))
        if proposal:
            await db.execute("""
                UPDATE requests SET proposal_state = 'replaced' WHERE proposal_state = 'pending'
                AND dialog_id = (SELECT dialog_id FROM requests WHERE request_id = %s)
            """, (request_id,))
        await db.execute("""
            UPDATE requests SET state = 'completed', finished_at = now(), trace_id = %s, sources = %s,
                                proposal = %s, proposal_state = %s
            WHERE request_id = %s
        """, (saved["trace_id"], Jsonb(sources), Jsonb(proposal) if proposal else None,
              "pending" if proposal else None, request_id))
    return {"request_id": request_id, "state": "completed", "answer": answer,
            "sources": sources, "trace": trace, "proposal": proposal, **saved}


def agent_config(embedding_model: str, chat_model: str, settings=SETTINGS) -> dict:
    """One representation for request fingerprints and the experiment manifest."""
    return {
        "rag": settings, "dialog": CONFIG, "tools": tools.CONFIG, "functions": tools.FUNCTIONS,
        "budgets": runtime.LIMITS, "embedding_model": embedding_model, "chat_model": chat_model,
        "model_timeout_seconds": float(os.environ["MODEL_TIMEOUT"]),
    }


async def send(db, scenario, user_id: str, dialog_id: UUID, key: str, query: str,
               embeddings: ModelAPI, chat: ModelAPI, client, *, events: Events | None = None):
    config = fingerprint(agent_config(embeddings.endpoint.model, chat.endpoint.model))
    with runtime.span("request.begin"):
        request = await begin(db, user_id, dialog_id, key, query, config)
    run = runtime.CURRENT.get()
    replay = request["state"] == "completed"
    trace = {"hits": [], "config_version": config, "request_id": str(request["request_id"])}
    runtime.question(query)
    runtime.snapshot(config=config)
    try:
        if events:
            await events.emit("start", request_id=request["request_id"], state=request["state"], replay=replay)
        if replay:
            runtime.snapshot(original_trace_id=str(request["trace_id"]))
            runtime.outcome("replay")
            if events:
                await events.extend(request["answer"], CONFIG["stream"]["chunk_chars"])
            if run:
                run.completed = True
            return request
        if events:
            await events.emit("status", stage="planning")
        with runtime.span("history"):
            turns, turn_ids = await recent_turns(db, dialog_id, request["memory_epoch"])
            trace["history"] = {"requests": turn_ids, "context_chars": len(rag.encode(turns))}
            runtime.snapshot(history=[runtime.topics(t["user"]) for t in turns])
        with runtime.span("memory", "RETRIEVER"):
            hits, trace["memory"], vector = await memory.search(db, user_id, query, embeddings)
            facts = select_facts(hits, trace["memory"])
            runtime.snapshot(memory=[{k: v for k, v in hit.items() if k != "fact_id"}
                                     for hit in trace["memory"]["hits"]])
        payload = {"question": query, "passages": [], "memory": facts, "history": turns}
        agent = actions.Agent(user_id, scenario, client, chat, embeddings, vector,
                              await pending(db, dialog_id), payload, trace, events_out=events)

        async def answer_from_context(payload, trace, hint):
            prompt = CONFIG["dialog"]["prompt"] + hint
            if events:
                await events.emit("status", stage="generating")
                if not agent.replies:
                    return await stream_draft(chat, payload, trace, prompt, events)
            message = await rag.generate(chat, payload, prompt,
                                         response_format=response_format(chat.endpoint.model))
            return verify(message, payload, trace)

        async def check_memory():
            await check_epoch(db, user_id, request["memory_epoch"])

        answer, sources, outcome = await agent.run(answer_from_context, check_memory)
        trace["outcome"] = outcome
        runtime.outcome(outcome, trace.get("stop_reason"))
        trace["citations"] = [{k: v for k, v in s.items() if k != "quote"} for s in sources]
        runtime.snapshot(citations=trace["citations"])
        if events:
            await events.extend(answer, CONFIG["stream"]["chunk_chars"])
        with runtime.span("persist"):
            result = await finish(db, user_id, request, trace, answer, sources, agent.proposal)
        if run:
            run.completed = True
        return result
    except (Exception, asyncio.CancelledError) as exc:
        cause = runtime.reason(exc)
        state = "cancelled" if cause == "cancelled" else "failed"
        limited = isinstance(exc, runtime.Limit) or cause == "deadline"
        runtime.outcome("limit_reached" if limited else state, cause)
        if not replay:
            trace.update(outcome="limit_reached" if limited else state, stop_reason=cause)
            with runtime.span("persist.failure"):
                async with db.transaction():
                    saved = await save_trace(db, trace)
                    await db.execute("""
                        UPDATE requests SET state = %s, finished_at = now(), trace_id = %s
                        WHERE request_id = %s AND state = 'running'
                    """, (state, saved["trace_id"], request["request_id"]))
        raise
