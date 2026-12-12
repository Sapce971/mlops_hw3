"""Run the four preregistered blocks in order. Never replace previous observations."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from multiprocessing import get_context

import httpx

from app.knowledge import PROFILE, fingerprint
from app.model_api import Endpoint
from app.seed import isolated_scenario, seed
from .freeze import MANIFEST, ROOT, snapshot
from .grade import read
from .run import run_case


def locked_snapshot():
    locked = json.loads(MANIFEST.read_text(encoding="utf-8"))["snapshot"]
    if snapshot() != locked:
        raise ValueError("Frozen experiment does not match code, data or configuration")
    return locked


def check_models(locked, *, include_judge=True):
    for prefix in ("LLM", "EMBED"):
        endpoint = Endpoint.from_env(prefix)
        url = httpx.URL(endpoint.base_url)
        if url.host not in {"host.docker.internal", "ollama", "127.0.0.1", "localhost"}:
            raise ValueError("This experiment requires local Ollama")
        tags = httpx.get(url.copy_with(path="/api/tags"), trust_env=False, timeout=10).raise_for_status()
        installed = {m["name"]: m["digest"] for m in tags.json()["models"]}
        names = [endpoint.model]
        if prefix == "LLM" and include_judge:
            names.append(locked["protocol"]["judge"]["model"])
        for name in names:
            if installed.get(name) != locked["protocol"]["ollama_sha256"][name]:
                raise ValueError("Installed model differs from the frozen digest: " + name)


def folder(run):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run):
        raise ValueError("Invalid run name")
    return ROOT / "results" / run


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def cases_for(locked):
    exp = locked["protocol"]["experiment"]
    cases = read(ROOT / exp["held_out"]) + read(ROOT / exp["supplement"])
    if len(cases) != 36 or len({c["case_id"] for c in cases}) != 36 or any(
        c["reset"] != exp["reset"] for c in cases
    ):
        raise ValueError("Unexpected scenario set")
    return cases


def schedule(locked):
    order = locked["protocol"]["experiment"]["order"]
    for i, profile in enumerate(order, 1):
        yield i, profile, order[:i].count(profile)


def load_attempts(directory, locked, *, complete=True):
    cases = cases_for(locked)
    path = directory / "attempts.jsonl"
    rows = read(path) if path.exists() else []
    expected = [(b, p, n, c) for b, p, n in schedule(locked) for c in cases]
    if len(rows) > len(expected) or (complete and len(rows) != len(expected)):
        raise ValueError(f"Need {len(expected)} attempts, found {len(rows)}")
    manifest_sha = sha256(MANIFEST.read_bytes()).hexdigest()
    workspaces = set()
    for row, (b, p, n, case) in zip(rows, expected):
        config = locked["configs"][p]
        search = config["rag"]["search"]
        required = {
            "block": b, "profile": p, "attempt": n, "case_id": case["case_id"], "category": case["category"],
            "case_hash": fingerprint(case), "config_version": locked["config_versions"][p],
            "manifest_sha256": manifest_sha, "method": search["method"], "top_k": search["top_k"],
            "model": config["chat_model"], "embedding": config["embedding_model"],
            "generation": {"planner_temperature": config["tools"]["limits"]["temperature"],
                           "answer_temperature": config["rag"]["answer"]["temperature"], "seed": None},
        }
        if any(row.get(k) != v for k, v in required.items()):
            raise ValueError("Unexpected attempt order, case or configuration")
        if row.get("workspace") in workspaces:
            raise ValueError("Reused workspace")
        if "workspace" in row:
            workspaces.add(row["workspace"])
    return rows


def execute(directory, locked, block, number, skip):
    cases = cases_for(locked)
    check_models(locked)
    manifest_sha = sha256(MANIFEST.read_bytes()).hexdigest()
    with isolated_scenario() as template, get_context("spawn").Manager() as manager:
        publication = seed(template, index=True)["index"]
        if any(publication[k] != locked["index"][k] for k in ("corpus_version", "index_version")):
            raise ValueError("Published index differs from manifest")
        with (directory / "attempts.jsonl").open("a", encoding="utf-8") as stream:
            for i, case in enumerate(cases[skip:], skip + 1):
                print(f"Block {block}, {PROFILE} #{number}, {i}/{len(cases)}", case["case_id"], flush=True)
                start = datetime.now(timezone.utc).isoformat(timespec="seconds")
                row = run_case(case, manager, template, number)
                append(stream, dict(row, block=block, manifest_sha256=manifest_sha, started_at=start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    directory = folder(args.run)
    locked = locked_snapshot()
    size = len(cases_for(locked))
    if args.all:
        for block, profile, _ in schedule(locked):
            if len(load_attempts(directory, locked, complete=False)) < block * size:
                subprocess.run([sys.executable, "-u", "-m", "evaluation.quality", "--run", args.run],
                               env=dict(os.environ, NIMBUSDESK_CONFIG=profile), check=True)
        print("Complete attempts:", len(load_attempts(directory, locked)))
        return
    with exclusive(directory):
        done = len(load_attempts(directory, locked, complete=False))
        for block, profile, number in schedule(locked):
            if done < block * size:
                if PROFILE != profile:
                    raise SystemExit(f"Next block requires CONFIG={profile}")
                execute(directory, locked, block, number, done % size)
                break
        print("Saved attempts:", len(load_attempts(directory, locked, complete=False)))


if __name__ == "__main__":
    main()
