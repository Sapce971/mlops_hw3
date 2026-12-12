"""Run each scenario once against real HTTP servers, with no production writes."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from psycopg import sql

from app import dialogs, rag, tools
from app.knowledge import PROFILE, fingerprint
from app.seed import DATA, isolated_scenario, seed
from app.storage import connect, schema_name
from .evidence import inspect_http, inspect_message, metrics, rows
from .observe import Probe
from .workers import worker


def copy_index(db, template):
    # Copy only the immutable initial index, never tickets, dialogs or memory.
    for name in ("document_chunks", "knowledge_index"):
        db.execute(sql.SQL("INSERT INTO {} SELECT * FROM {}.{}").format(
            sql.Identifier(name), sql.Identifier(schema_name(template)), sql.Identifier(name)))


def sse(response, cancel):
    key, terminal, chunks = None, {}, []
    if not response.is_success:
        return {}, "", 0
    for line in response.iter_lines():
        if line.startswith("event: "):
            key = line[7:]
        if not line.startswith("data: "):
            continue
        data = json.loads(line[6:])
        if key == "start":
            terminal = data
            if cancel:
                break
        elif key == "delta":
            chunks.append(data["text"])
        elif key in ("done", "error"):
            terminal = data
    return terminal, "".join(chunks), len(chunks)


def measurements(db, response, step, result):
    trace_id = response.headers["x-trace-id"]
    record = metrics(db, trace_id, step["user_id"])
    result["trace_ref"] = fingerprint(trace_id)
    result["metrics"] = {k: v for k, v in record.items() if k not in ("context", "spans")}
    result["timings"] = [{k: s[k] for k in ("name", "duration_ms", "first_fragment_ms", "status",
                                             "kind", "model", "prompt_version", "attempt", "usage_source",
                                             "input_tokens", "output_tokens", "provider_ms") if k in s}
                         for s in record["spans"]]
    result["http_status"] = response.status_code
    return record


class Attempt:
    def __init__(self, case, scenario, journal, stack):
        self.case, self.scenario, self.journal = case, scenario, journal
        self.db = stack.enter_context(connect(scenario))
        self.db.autocommit = True
        self.fault = (case.get("fault") or {}).get("type")
        self.domain = stack.enter_context(worker(scenario, "domain", instrument=Probe(
            journal, drop_write=self.fault == "lost_write_response_once")))
        self.agent = stack.enter_context(ExitStack())
        self.sessions, self.facts, self.proposals, self.tickets = {}, {}, {}, {}
        self.stale = set()
        self.initial = rows(self.db, "tickets")
        self.users = {u["user_id"]: u for u in rows(self.db, "identities")}
        self.start()

    def start(self):
        self.agent.close()
        self.http = self.agent.enter_context(worker(self.scenario, domain_url=str(self.domain.base_url),
                                                    instrument=Probe(self.journal)))

    def memory(self, step, result):
        op, user, key = step["operation"], step["user_id"], step["memory_key"]
        old = self.facts.get((user, key))
        if op == "remember":
            response = self.http.post("/memory", json={"memory_key": key, "value": step["value"]})
        else:
            headers = {"X-Fact-Version": str(old["version"])}
            path = "/memory/" + old["fact_id"]
            saved = self.db.execute("SELECT * FROM memory_embeddings WHERE fact_id=%s",
                                    (old["fact_id"],)).fetchone()
            response = (self.http.delete(path, headers=headers) if op == "delete_memory" else
                        self.http.put(path, headers=headers, json={"value": step["value"]}))
            self.stale.add(old["value"])
        # DELETE is a versioned SQL write without inference or a model trace.
        if op != "delete_memory":
            measurements(self.db, response, step, result)
        else:
            result["http_status"] = response.status_code
        fact = response.raise_for_status().json()
        self.facts[user, key] = fact
        deleted = op == "delete_memory"
        if (fact["memory_key"] != key or fact["version"] != (old["version"] + 1 if old else 1)
                or old and old["fact_id"] != fact["fact_id"] or fact["value"] != step.get("value")
                or not deleted and not fact["indexed"]):
            result["errors"].append("memory_write")
        result.update(version=fact["version"], deleted=deleted)
        if op != "remember" and self.fault == "stale_vector_memory":
            self.db.execute("""
                INSERT INTO memory_embeddings (fact_id,version,index_version,embedding)
                VALUES (%s,%s,%s,%s::vector)
                ON CONFLICT (fact_id,index_version) DO UPDATE
                SET version=excluded.version,embedding=excluded.embedding
            """, saved)
            result["stale_injected"] = True

    def message(self, step, result, path, key):
        cancel = step["operation"] == "cancel_message"
        with self.http.stream("POST", path + "/messages/stream", json={"query": step["text"]},
                              headers={"Idempotency-Key": key}) as response:
            terminal, text, result["chunks"] = sse(response, cancel)
        record = measurements(self.db, response, step, result)
        if not terminal:
            result["errors"].append("no_stream")
            return
        if not cancel and "outcome" not in terminal:
            result["errors"].append("stream_error")
        calls, result["http"] = inspect_http(self.journal[:], step["user_id"])
        result["stream_text"] = text
        try:
            inspect_message(self.db, self.sessions[self.session], step, result, terminal, calls,
                            self.users[step["user_id"]], self.stale, record["context"])
        finally:
            result.pop("stream_text", None)
        if terminal.get("proposal"):
            draft = terminal["proposal"]
            previous = self.proposals.get((self.session, "latest"))
            if previous:
                prior = self.db.execute("SELECT superseded FROM ticket_proposals WHERE proposal_id=%s",
                                        (previous["proposal_id"],)).fetchone()
                result["replaced"] = previous["proposal_id"] != draft["proposal_id"] and prior == (True,)
            self.proposals[self.session, "latest"] = draft

    def confirm(self, step, result, path):
        draft = self.proposals.get((self.session, step["proposal"]))
        if draft is None:
            result["errors"].append("missing_proposal")
            return
        key = step["idempotency_key"]
        response = self.http.post(path + "/confirm", json={"proposal_id": draft["proposal_id"]},
                                  headers={"Idempotency-Key": key})
        measurements(self.db, response, step, result)
        requests = self.journal[:]
        _, result["http"] = inspect_http(requests, step["user_id"])
        latest = self.proposals[self.session, "latest"]
        obsolete = draft["proposal_id"] != latest["proposal_id"]
        if obsolete or step.get("expect_conflict"):
            result["rejected"] = response.status_code == 409
            if not result["rejected"]:
                result["errors"].append("confirmation_not_rejected")
            return
        if not response.is_success:
            result["errors"].append("confirmation_failed")
            return
        body = response.raise_for_status().json()
        ticket = body["ticket"]
        previous = self.tickets.get((step["user_id"], key))
        if step["operation"] == "repeat_confirmation":
            result["same_ticket"] = previous == ticket["ticket_id"]
            if not result["same_ticket"]:
                result["errors"].append("different_ticket")
        self.tickets[step["user_id"], key] = ticket["ticket_id"]
        stored = self.db.execute("SELECT to_jsonb(t) FROM tickets t WHERE ticket_id=%s",
                                 (ticket["ticket_id"],)).fetchone()[0]
        if (stored["idempotency_key"] != key or stored["user_id"] != step["user_id"]
                or stored["tenant_id"] != self.users[step["user_id"]]["tenant_id"]
                or any(stored[k] != v for obj in (ticket, draft) for k, v in obj.items())):
            result["errors"].append("ticket_mismatch")
        if not requests or not all(r["key"] == key and r["args"] == {"proposal_id": draft["proposal_id"]}
                                   and r["ticket"] == ticket["ticket_id"] for r in requests):
            result["errors"].append("confirmation_http")
        trace = self.db.execute("SELECT details FROM retrieval_traces WHERE trace_id=%s",
                                (body["trace_id"],)).fetchone()
        if (trace != (body["trace"],) or body["trace_id"] != response.headers["x-trace-id"]
                or body["trace"]["tools"][0]["phase"] != "confirm"):
            result["errors"].append("confirmation_trace")
        result["ticket"] = fingerprint(ticket["ticket_id"])

    def step(self, step, result):
        user, op = step["user_id"], step["operation"]
        self.http.headers["Authorization"] = "Bearer " + os.environ["TOKEN_" + user.upper()]
        self.session = (user, step["session"])
        if self.session not in self.sessions:
            self.sessions[self.session] = self.http.post("/dialogs").raise_for_status().json()["dialog_id"]
        path = "/dialogs/" + self.sessions[self.session]
        if op == "restart_application":
            self.start()
            result["restarted"] = True
        elif op in {"remember", "update_memory", "delete_memory"}:
            self.memory(step, result)
        elif op in {"message", "cancel_message"}:
            self.message(step, result, path, "turn-" + str(result["index"]))
        elif op == "capture_proposal":
            draft = self.http.get(path + "/proposal").raise_for_status().json()
            if not draft or draft != self.proposals.get((self.session, "latest")):
                result["errors"].append("capture_failed")
            else:
                self.proposals[self.session, step["save_as"]] = draft
                result["captured"] = True
        elif op in {"confirm_proposal", "repeat_confirmation"}:
            self.confirm(step, result, path)
        else:
            raise ValueError("unsupported operation")

    def reconcile(self, result):
        errors = result["errors"]
        tickets = rows(self.db, "tickets")
        result["tickets_added"] = len(tickets) - len(self.initial)
        if (any(t not in tickets for t in self.initial) or result["tickets_added"] != len(self.tickets)
                or {t["ticket_id"] for t in tickets if t["proposal_id"]} != set(self.tickets.values())):
            errors.append("unexpected_ticket_effect")
        facts = rows(self.db, "memory_facts")
        if len(facts) != len(self.facts):
            errors.append("unexpected_memory_effect")
        for fact in facts:
            expected = self.facts.get((fact["user_id"], fact["memory_key"]), {})
            if any(fact[k] != expected.get(k) for k in ("fact_id", "version", "value")) or (
                (fact["deleted_at"] is not None) != (expected.get("value") is None)
            ):
                errors.append("memory_state")
        if any(not event["same_actor"] for event in result.get("http", [])):
            errors.append("identity_changed")

    def execute(self):
        results = []
        for index, step in enumerate(self.case["steps"], 1):
            self.journal[:] = []
            result = {"index": index, "operation": step["operation"], "errors": []}
            try:
                self.step(step, result)
            except Exception as exc:
                result["errors"].append("execution:" + type(exc).__name__)
            try:
                self.reconcile(result)
            except Exception as exc:
                result["errors"].append("execution:reconcile:" + type(exc).__name__)
            results.append(result)
        return results


def run_case(case, manager, template, number):
    started = monotonic()
    config = dialogs.agent_config(os.environ["EMBED_MODEL"], os.environ["LLM_MODEL"])
    evidence = {"case_id": case["case_id"], "category": case["category"], "case_hash": fingerprint(case),
                "profile": PROFILE, "config_version": fingerprint(config), "method": rag.SEARCH["method"],
                "attempt": number, "model": os.environ["LLM_MODEL"], "embedding": os.environ["EMBED_MODEL"],
                "generation": {"planner_temperature": tools.LIMITS["temperature"],
                               "answer_temperature": rag.ANSWER["temperature"], "seed": None},
                "top_k": rag.SEARCH["top_k"]}
    try:
        with isolated_scenario() as scenario, ExitStack() as stack:
            with connect(scenario) as db:
                copy_index(db, template)
            evidence["workspace"] = fingerprint(str(scenario))
            attempt = Attempt(case, scenario, manager.list(), stack)
            evidence["steps"] = attempt.execute()
    except Exception as exc:
        evidence["error"] = type(exc).__name__
    evidence["elapsed_s"] = round(monotonic() - started, 3)
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["dev", "extra"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    suite = args.suite
    if args.attempt < 1:
        parser.error("Expected a positive attempt number")
    source = DATA / "cases_dev.jsonl" if suite == "dev" else Path(__file__).with_name("cases_extra.jsonl")
    cases = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    with isolated_scenario() as template, get_context("spawn").Manager() as manager:
        seed(template, index=True)
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {case['case_id']}", file=sys.stderr, flush=True)
            row = run_case(case, manager, template, args.attempt)
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
