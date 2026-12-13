"""Opt-in real model smoke suite and rollback on one persistent, isolated PostgreSQL dialog."""

import argparse
import os
from multiprocessing import get_context
from unittest.mock import patch

from app.knowledge import fingerprint
from app.storage import connect
from .evidence import metrics
from .grade import grade, load_suite
from .quality import append, exclusive, folder
from .release import environment, new_directory, now, release_inputs, write_json
from .run import run_case, sse
from .workers import worker

SMOKE = ("dev-19", "dev-15", "dev-11", "dev-17")
SEQUENCE = (("baseline", "dev-08"), ("candidate", "dev-02"), ("baseline", "dev-01"))


def verify_history(before, after, query, answer, request_id, trace):
    prior = [m["request_id"] for m in before if m["role"] == "user"]
    if trace["history"]["requests"] != prior:
        raise ValueError("Prior turns missing from the agent context")
    if len(after) != len(before) + 2 or after[:-2] != before:
        raise ValueError("Dialog history changed")
    if [(m["role"], m["content"], m["request_id"]) for m in after[-2:]] != [
        ("user", query, request_id), ("assistant", answer, request_id)
    ]:
        raise ValueError("Persisted turn differs from the stream")


def stage(client, db, path, profile, case, query, locked, before, number):
    history = client.get(path + "/messages").raise_for_status().json()
    if history != before:
        raise ValueError("Dialog changed across restart")
    with client.stream("POST", path + "/messages/stream", json={"query": query},
                       headers={"Idempotency-Key": f"switch-{number}"}) as response:
        response.raise_for_status()
        terminal, answer, _ = sse(response, False)
        trace_id = response.headers["x-trace-id"]
    if terminal.get("trace_id") != trace_id or terminal.get("state") != "completed" or not answer:
        raise ValueError("Incomplete rollout request")
    request_id = terminal["request_id"]
    record = metrics(db, trace_id, "alice")
    version, trace = db.execute("""
        SELECT r.config_version, t.details FROM requests r JOIN retrieval_traces t USING (trace_id)
        WHERE r.request_id = %s AND r.trace_id = %s AND r.state = 'completed'
    """, (request_id, trace_id)).fetchone()
    if not (version == locked["config_versions"][profile] == trace["config_version"] == record["context"]["config"]):
        raise ValueError("Unexpected version after restart")
    if trace["request_id"] != request_id or record["state"] != "completed" or trace["outcome"] != "answered":
        raise ValueError("No usable response after restart")
    if "method" in trace or case in ("dev-01", "dev-02"):
        if trace.get("method") != locked["configs"][profile]["rag"]["search"]["method"] or any(
                trace.get(k) != locked["index"][k] for k in ("index_version", "corpus_version")):
            raise ValueError("Retrieval profile or index mismatch")
    after = client.get(path + "/messages").raise_for_status().json()
    verify_history(history, after, query, answer, request_id, trace)
    return after, {
        "stage": number, "profile": profile, "config_version": version, "case": case,
        "dialog_ref": fingerprint(path), "trace_ref": fingerprint(trace_id),
        "request_ref": fingerprint(request_id), "previous_requests": list(map(fingerprint, trace["history"]["requests"])),
        "messages_before": len(before), "messages_after": len(after),
        "history_before": fingerprint(history), "history_after": fingerprint(after),
        "outcome": trace["outcome"], "tools": [tool["name"] for tool in trace["tools"]],
        "retrieval": trace.get("method"), "sources": trace.get("citations", []),
        "duration_ms": record["duration_ms"], "llm_calls": record["llm_calls"],
        "input_tokens": record["llm_input_tokens"], "output_tokens": record["llm_output_tokens"],
    }


def switch(scenario, url, cases, locked, output):
    before, path = [], None
    with connect(scenario) as db:
        db.autocommit = True
        for number, (profile, case) in enumerate(SEQUENCE, 1):
            # Every worker is a new interpreter. Its imports see this profile before app creation.
            with patch.dict(os.environ, NIMBUSDESK_CONFIG=profile), worker(scenario, domain_url=url) as client:
                if path is None:
                    path = "/dialogs/" + client.post("/dialogs").raise_for_status().json()["dialog_id"]
                before, row = stage(client, db, path, profile, case, cases[case]["steps"][0]["text"],
                                    locked, before, number)
                append(output, row)
                print(profile, row["config_version"], "messages:", len(before), flush=True)
        persisted = db.execute("""
            SELECT config_version FROM requests WHERE dialog_id = %s ORDER BY created_at, request_id
        """, (path.rsplit("/", 1)[1],)).fetchall()
        if [v for v, in persisted] != [locked["config_versions"][p] for p, _ in SEQUENCE]:
            raise ValueError("Request version history changed")
        return len(before)


def run(directory, locked, meta):
    dev, rules = load_suite("dev")
    cases = {c["case_id"]: c for c in dev}
    write_json(directory / "run.json", dict(meta, started_at=now(), smoke=SMOKE, order=SEQUENCE))
    passed = {}
    with environment(locked) as (scenario, url):
        with get_context("spawn").Manager() as manager, (directory / "smoke.jsonl").open("x", encoding="utf-8") as out:
            for name in SMOKE:
                case = cases[name]
                row = grade(case, rules[name], run_case(case, manager, scenario, 1))
                append(out, row)
                passed[name] = row["auto_pass"] and row["config_version"] == meta["config_version"]
                print(name, passed[name], flush=True)
        with (directory / "switch.jsonl").open("x", encoding="utf-8") as out:
            messages = switch(scenario, url, cases, locked, out)
    write_json(directory / "summary.json", {
        "finished_at": now(), "profile": meta["profile"], "smoke": passed,
        "rollback_verified": True, "messages": messages, "passed": all(passed.values()),
    })
    if not all(passed.values()):
        raise RuntimeError("Release smoke suite failed, inspect smoke.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    root = folder(parser.parse_args().run)
    with exclusive(root):
        locked, meta = release_inputs(root)
        run(new_directory(root, "rollout"), locked, meta)


if __name__ == "__main__":
    main()
