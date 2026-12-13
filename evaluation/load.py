"""Fixed, closed-loop SSE workload against the selected local agent and live Ollama."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import monotonic_ns

import httpx

from app.knowledge import fingerprint
from app.metrics import summarize
from app.storage import connect
from .compare import percentile
from .evidence import metrics
from .grade import load_suite
from .quality import append, exclusive, folder
from .release import environment, new_directory, now, release_inputs, write_json
from .workers import worker

MIX = ("dev-02", "dev-08", "dev-09")
SCHEDULE = MIX * 10
LEVELS = (1, 4, 8)


def stream(client, path, query, key, start):
    """Observe the wire, including errors after HTTP 200. Do not persist response content."""
    def offset():
        return round((monotonic_ns() - start) / 1e6, 3)

    row = {"start_ms": offset(), "http_status": None, "terminal": None,
           "first_text_ms": None, "chars": 0, "client_error": None}
    trace_id = None
    try:
        with client.stream("POST", path + "/messages/stream", json={"query": query},
                           headers={"Idempotency-Key": key}) as response:
            trace_id = response.headers.get("x-trace-id")
            row["http_status"] = response.status_code
            if response.status_code == 200:
                event = None
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        if event == "delta":
                            if row["first_text_ms"] is None and data["text"].strip():
                                row["first_text_ms"] = round(offset() - row["start_ms"], 3)
                            row["chars"] += len(data["text"])
                        if event in {"done", "error"}:
                            if row["terminal"] or data.get("trace_id") != trace_id:
                                raise ValueError("Invalid terminal event")
                            row.update(terminal=event, stream_code=data.get("code"),
                                       stream_state=data["state"], stream_outcome=data.get("outcome"))
                if row["terminal"] is None:
                    row["client_error"] = "missing_terminal"
            else:
                response.read()
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["client_error"] = type(exc).__name__
    row["end_ms"] = offset()
    row["duration_ms"] = round(row["end_ms"] - row["start_ms"], 3)
    return row, trace_id


def reconcile(db, row, trace_id, meta):
    """Fetch measurements after the last byte, outside the client timing interval."""
    row.update(ok=False, config_version=None, trace_ref=None, server=None)
    if not trace_id:
        row["client_error"] = row["client_error"] or "no_trace"
        return
    row["trace_ref"] = fingerprint(trace_id)
    try:
        record = metrics(db, trace_id, "alice")
    except TimeoutError:
        row["client_error"] = row["client_error"] or "missing_metrics"
        return
    row["server"] = {k: v for k, v in record.items() if k not in ("context", "spans")}
    row["spans"] = [{k: s[k] for k in ("name", "kind", "duration_ms", "first_fragment_ms", "status",
                                       "model", "prompt_version", "max_tokens", "usage_source", "attempt",
                                       "input_tokens", "output_tokens", "provider_ms") if k in s}
                    for s in record["spans"] if s["kind"] != "CHAIN"]
    entry = db.execute("""
        SELECT r.config_version, r.state, t.details
        FROM requests r JOIN retrieval_traces t USING (trace_id) WHERE r.trace_id = %s
    """, (trace_id,)).fetchone()
    if not entry:
        # A request rejected before begin() has no dialog record.
        return
    version, state, trace = entry
    row.update(config_version=version, request_state=state, method=trace.get("method"),
               tools=[tool["name"] for tool in trace.get("tools", [])])
    if version != meta["config_version"] or version != trace["config_version"] or (
        version != record["context"]["config"]
    ):
        raise ValueError("Agent version mismatch")
    if "index_version" in trace and any(trace[k] != meta["index"][k] for k in ("corpus_version", "index_version")):
        raise ValueError("Index changed during the benchmark")
    row["ok"] = (not row["client_error"] and row["http_status"] == 200 and row["terminal"] == "done"
                 and row["first_text_ms"] is not None and row["stream_state"] == state == record["state"] == "completed"
                 and row["stream_outcome"] == trace["outcome"] == record["outcome"] == "answered")


def distribution(values):
    return {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95)}


def summary(rows, level):
    samples = [r for r in rows if r["phase"] == "measure"]
    if [(r["number"], r["case"]) for r in sorted(samples, key=lambda r: r["number"])] != list(enumerate(SCHEDULE, 1)):
        raise ValueError("Incomplete workload or unexpected order")
    if any(r["concurrency"] != level for r in samples):
        raise ValueError("Mixed concurrency levels")
    events = sorted((r[k], change) for r in samples for k, change in (("start_ms", 1), ("end_ms", -1)))
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    seconds = (events[-1][0] - events[0][0]) / 1000
    count, ok = len(samples), sum(r["ok"] for r in samples)
    records = [r["server"] for r in samples if r["server"]]
    return {
        "concurrency": level, "peak": peak, "requests": count, "successes": ok,
        "errors": count - ok, "success_rate": ok / count, "error_rate": (count - ok) / count,
        "elapsed_s": seconds, "requests_s": count / seconds, "successes_s": ok / seconds,
        "duration_ms": distribution([r["duration_ms"] for r in samples]),
        "first_text_ms": distribution([r["first_text_ms"] for r in samples if r["first_text_ms"] is not None]),
        "chars": distribution([r["chars"] for r in samples if r["chars"]]),
        "http_status": dict(Counter(str(r["http_status"]) for r in samples)),
        "server_outcomes": dict(Counter(r["outcome"] or r["state"] for r in records)),
        "versions": dict(Counter(r["config_version"] or "unavailable" for r in samples)),
        "server_duration_ms": distribution([r["duration_ms"] for r in records]),
        "server_first_text_ms": distribution([r["first_text_ms"] for r in records if r["first_text_ms"] is not None]),
        "server_metrics": summarize(records),
    }


def phase(client, db, output, meta, queries, name, level):
    schedule = MIX if name == "warmup" else SCHEDULE
    paths = ["/dialogs/" + client.post("/dialogs").raise_for_status().json()["dialog_id"] for _ in schedule]
    collected = []
    with ThreadPoolExecutor(max_workers=1 if name == "warmup" else level) as pool:
        start = monotonic_ns()
        jobs = {pool.submit(stream, client, path, queries[case], f"{name}-{i}", start): (i, case)
                for i, (case, path) in enumerate(zip(schedule, paths, strict=True), 1)}
        for job in as_completed(jobs):
            number, case = jobs[job]
            row, trace_id = job.result()
            row.update(phase=name, concurrency=1 if name == "warmup" else level, number=number, case=case)
            reconcile(db, row, trace_id, meta)
            append(output, row)
            collected.append(row)
            print(level, name, len(collected), "/", len(schedule), case, row["duration_ms"], row["ok"], flush=True)
    return collected


def run_level(root, level, locked, meta):
    cases, _ = load_suite("dev")
    queries = {c["case_id"]: c["steps"][0]["text"] for c in cases if c["case_id"] in MIX}
    directory = new_directory(root, f"load-{level}")
    write_json(directory / "run.json", dict(meta, queries=queries, order=SCHEDULE, warmup=MIX,
                                             concurrency=level, started_at=now()))
    with environment(locked) as (scenario, url), worker(scenario, domain_url=url) as client, connect(scenario) as db:
        db.autocommit = True
        with (directory / "requests.jsonl").open("x", encoding="utf-8") as stream_out:
            warmup = phase(client, db, stream_out, meta, queries, "warmup", level)
            if not any(r["ok"] for r in warmup):
                raise RuntimeError("Warm-up failed, inspect the recorded errors")
            samples = phase(client, db, stream_out, meta, queries, "measure", level)
        result = summary(samples, level)
        result.update(warmup_successes=sum(r["ok"] for r in warmup), finished_at=now())
        write_json(directory / "summary.json", result)
        print("Successes:", result["successes"], "Peak:", result["peak"], flush=True)
        if result["peak"] != level or result["versions"] != {meta["config_version"]: len(samples)}:
            raise RuntimeError("Check actual concurrency or missing version records")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--concurrency", type=int, choices=LEVELS, nargs="+", required=True)
    args = parser.parse_args()
    root = folder(args.run)
    with exclusive(root):
        locked, meta = release_inputs(root)
        for level in args.concurrency:
            run_level(root, level, locked, meta)


if __name__ == "__main__":
    main()
