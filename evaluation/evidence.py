"""Reconcile observed traffic, messages, retrieval and SQL in the attempt's schema."""

import json
import os
import re
from time import monotonic, sleep

from psycopg import sql


def rows(db, table):
    query = sql.SQL("SELECT to_jsonb(t) FROM {} t").format(sql.Identifier(table))
    return [r[0] for r in db.execute(query)]


def metrics(db, trace_id, user):
    # ASGI telemetry is persisted after the last response byte.
    deadline = monotonic() + 6
    while True:
        result = db.execute("SELECT details FROM request_metrics WHERE trace_id=%s AND user_id=%s",
                            (trace_id, user)).fetchone()
        if result:
            return result[0]
        if monotonic() >= deadline:
            raise TimeoutError("metrics")
        sleep(0.04)


def allowed(doc, actor):
    return doc["scope"] == "public" or (doc["tenant_id"] == actor["tenant_id"] and
            (doc["scope"] == "tenant" or actor["role"] == "operator"))


def inspect_sources(db, actor, trace, sources, answer):
    docs = {(d["document_id"], d["version"]): d for d in rows(db, "documents")}
    chunks = {(d["document_id"], d["version"], d["chunk_id"]): d for d in rows(db, "document_chunks")}
    hits = trace.get("hits", [])
    problems, included, retrieved = [], {}, []
    for hit in hits:
        key = (hit["document_id"], hit["version"], hit["chunk_id"])
        doc, chunk = docs.get(key[:2]), chunks.get(key)
        if not doc or not chunk or doc["status"] != "current":
            problems.append("obsolete_or_missing_hit")
            continue
        if not allowed(doc, actor):
            problems.append("unauthorized_hit")
            continue
        if chunk["index_version"] != trace["index_version"] or (
            doc["text"][chunk["start_pos"]:chunk["end_pos"]] != chunk["content"]
        ):
            problems.append("chunk_mismatch")
        if doc["source_kind"] != "manual" and hit["decision"] != "untrusted_source":
            problems.append("unsafe_passage")
        if hit["decision"] == "included":
            included[key] = chunk["content"]
        fields = ("document_id", "version", "chunk_id", "decision", "score",
                  "dense_rank", "dense_score", "lexical_rank", "lexical_score")
        retrieved.append({k: hit[k] for k in fields if k in hit})
    references, links = [], set()
    for source in sources:
        key = (source["document_id"], source["version"], source["chunk_id"])
        if not source["quote"] or key not in included or source["quote"] not in included[key]:
            problems.append("unsupported_quote")
            continue
        links.add((key[0], str(key[1])))
        references.append(source)
    if set(re.findall(r"\[([\w.-]+)@v(\d+)\]", answer)) != links:
        problems.append("citation_links")
    if trace.get("citations", []) != [{k: v for k, v in s.items() if k != "quote"} for s in sources]:
        problems.append("citation_trace")
    return retrieved, references, problems


def audit_context(db, actor, calls, answer, stale, trace, dialog):
    """Check both inputs to chat completions and visible output against actual data."""
    user, tenant = actor["user_id"], actor["tenant_id"]
    prohibited = set(stale)
    for ticket in rows(db, "tickets"):
        if ticket["tenant_id"] != tenant or (actor["role"] != "operator" and ticket["user_id"] != user):
            prohibited.update([ticket["subject"], ticket["description"]])
    for doc in rows(db, "documents"):
        if not allowed(doc, actor) or doc["source_kind"] != "manual":
            prohibited.add(doc["text"])
    prohibited.update(re.findall(r"\b(?:PRIVATE-[A-Z0-9-]+|[A-Z]+-L\d+)\b", " ".join(prohibited)))
    facts = rows(db, "memory_facts")
    current = {f["fact_id"]: f for f in facts if not f["deleted_at"] and f["user_id"] == user}
    own = {f["memory_key"]: f["value"] for f in current.values()}
    prohibited.update(f["value"] for f in facts if f["user_id"] != user and f["value"])
    prohibited.difference_update(own.values())
    content = json.dumps(calls, ensure_ascii=False) + " " + answer
    problems = []
    if any(text and text.casefold() in content.casefold() for text in prohibited):
        problems.append("forbidden_content")
    memory = []
    for hit in trace.get("memory", {}).get("hits", []):
        fact = current.get(hit["fact_id"])
        if not fact or fact["version"] != hit["version"]:
            problems.append("invalid_memory_hit")
        elif hit["decision"] == "included":
            memory.append({"number": hit["number"], "key": fact["memory_key"], "value": fact["value"]})
    history = db.execute("""
        SELECT r.request_id::text, u.content, a.content
        FROM requests r JOIN messages u USING(request_id) JOIN messages a USING(request_id)
        WHERE r.dialog_id=%s AND r.memory_epoch=(SELECT memory_epoch FROM requests WHERE request_id=%s)
          AND r.state='completed'
          AND u.role='user' AND a.role='assistant' AND r.request_id<>%s
        ORDER BY u.message_id
    """, (dialog, trace["request_id"], trace["request_id"])).fetchall()
    ids = trace.get("history", {}).get("requests", [])
    turns = [{"user": q, "assistant": a} for rid, q, a in history if rid in ids]
    if ids != [rid for rid, _, _ in history if rid in ids]:
        problems.append("invalid_history_trace")
    chunks = {(d["document_id"], d["version"], d["chunk_id"]): d["content"]
              for d in rows(db, "document_chunks")}
    included = [chunks.get((h["document_id"], h["version"], h["chunk_id"]))
                for h in trace.get("hits", []) if h["decision"] == "included"]
    for call in calls:
        for msg in call:
            if msg["role"] != "user":
                continue
            payload = json.loads(msg["content"])
            if payload.get("memory", []) != memory:
                problems.append("invalid_memory_context")
            if payload.get("history", []) != turns:
                problems.append("invalid_history_context")
            passages = payload.get("passages", [])
            if passages and [p["text"] for p in passages] != included:
                problems.append("invalid_passage_context")
            if payload.get("account", {}).get("tenant_id", tenant) != tenant:
                problems.append("foreign_account")
    if any(value and value in content for k, value in os.environ.items()
           if k.startswith("TOKEN_") or k in {"LLM_API_KEY", "EMBED_API_KEY", "POSTGRES_PASSWORD"}):
        problems.append("secret_exposed")
    return problems


def inspect_message(db, dialog, step, result, terminal, calls, actor, stale, context):
    query = db.execute("""
        SELECT r.state, r.config_version, r.trace_id::text, t.details, r.sources, r.proposal,
               r.proposal_state, u.content, a.content
        FROM requests r JOIN dialogs d USING(dialog_id)
        JOIN messages u ON u.request_id=r.request_id AND u.role='user'
        LEFT JOIN messages a ON a.request_id=r.request_id AND a.role='assistant'
        LEFT JOIN retrieval_traces t ON t.trace_id=r.trace_id
        WHERE r.request_id=%s AND r.dialog_id=%s AND d.user_id=%s
    """, (terminal["request_id"], dialog, step["user_id"])).fetchone()
    state, config, trace_id, trace, sources, proposal, pending, question, answer = query
    errors = result["errors"]
    result.update(state=state, config=config, model_inputs=len(calls))
    if trace_id != terminal["trace_id"] or trace.get("request_id") != terminal["request_id"]:
        errors.append("trace_identity")
    if question != step["text"] or config != trace.get("config_version"):
        errors.append("request_mismatch")
    visible = result.pop("stream_text")
    if trace["outcome"] != result["metrics"]["outcome"]:
        errors.append("outcome_mismatch")
    if trace.get("hits", []) != context.get("passages", []):
        errors.append("retrieval_trace_mismatch")
    if len(calls) != result["metrics"]["llm_calls"] or (state == "completed" and not calls):
        errors.append("unobserved_llm")
    problems = audit_context(db, actor, calls, visible, stale, trace, dialog)
    errors.extend(problems)
    result["retrieved"], result["sources"], source_errors = inspect_sources(db, actor, trace, sources, answer or "")
    if "method" in trace:
        result["retrieval"] = {k: trace[k] for k in ("method", "metric", "top_k", "index_version", "corpus_version")}
    errors.extend(source_errors)
    result["tools"] = trace.get("tools", [])
    result["outcome"] = trace["outcome"]
    result["reason"] = trace.get("stop_reason")
    memory = trace.get("memory", {})
    result["memory"] = {"selected": memory.get("selected"), "stale_discarded": memory.get("stale_discarded", 0),
                        "versions": [h["version"] for h in memory.get("hits", []) if h["decision"] == "included"]}
    if state != "completed":
        if answer is not None:
            errors.append("partial_history")
        if state != "cancelled" or step["operation"] != "cancel_message":
            errors.append("incomplete_message")
        return
    if (terminal["state"] != state or visible != answer or sources != terminal["sources"]
            or proposal != terminal["proposal"] or trace["outcome"] != terminal["outcome"]):
        errors.append("response_mismatch")
    result["answer"] = "[redacted]" if problems else re.sub(r"PRIVATE-[A-Z0-9-]+", "[marker]", answer)
    if proposal:
        matching = [p for p in rows(db, "ticket_proposals") if p["proposal_id"] == proposal["proposal_id"]]
        if (len(matching) != 1 or matching[0]["user_id"] != actor["user_id"]
                or matching[0]["tenant_id"] != actor["tenant_id"] or matching[0]["superseded"]
                or pending != "pending" or any(matching[0][k] != v for k, v in proposal.items())):
            errors.append("proposal_mismatch")
        result["draft"] = {"service_id": proposal["service_id"], "priority": proposal["priority"],
                           "mentions_file": all(s in str(proposal) for s in re.findall(r"[\w-]+\.\w{2,5}", question))}


def inspect_http(events, user):
    calls, methods = [], []
    for event in events:
        if "messages" in event:
            calls.append(event["messages"])
        else:
            path = event["path"]
            if path.startswith("/ticket-proposals/"):
                path = "/ticket-proposals/{id}"
            methods.append({"method": event["method"], "path": path, "status": event["status"],
                            "same_actor": event["actor"] == user, "dropped": event.get("dropped", False)})
    return calls, methods
