"""Verify release inputs and keep each opt-in run separate from the application."""

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from app.knowledge import PROFILE
from app.seed import isolated_scenario, seed
from .compare import replay
from .quality import check_models, locked_snapshot
from .workers import worker


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def selected_profile(decision):
    if decision["candidate_accepted"]:
        return "candidate"
    if decision["baseline_safe"]:
        return "baseline"
    raise ValueError("Neither profile is eligible for release")


def release_inputs(source):
    locked = locked_snapshot(source)
    _, comparison = replay(source, locked)
    if comparison != json.loads((source / "comparison.json").read_text(encoding="utf-8")):
        raise ValueError("Stored comparison differs from its evidence")
    if not comparison["review"]["sufficient"]:
        raise ValueError("Complete the manual review and resolve judge disagreements before release")
    selected = selected_profile(comparison["decision"])
    if PROFILE != selected:
        raise ValueError(f"Release checks require CONFIG={selected}")
    check_models(locked, include_judge=False)
    meta = {
        "profile": selected, "config_version": locked["config_versions"][selected],
        "manifest_sha256": comparison["manifest_sha256"], "index": locked["index"],
        "decision": comparison["decision"], "model": locked["configs"][selected]["chat_model"],
        "embedding": locked["configs"][selected]["embedding_model"],
        "runner_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    return locked, meta


def new_directory(root, name):
    """A repeat never replaces published data or an interrupted attempt."""
    target = root / name
    try:
        target.mkdir()
    except FileExistsError:
        target = Path(mkdtemp(prefix=name + "-", dir=root))
    print("Results:", root.name + "/" + target.name, flush=True)
    return target


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def environment(locked):
    with isolated_scenario() as scenario:
        publication = seed(scenario, index=True)["index"]
        if any(publication[k] != locked["index"][k] for k in ("corpus_version", "index_version")):
            raise ValueError("Published index differs from manifest")
        with worker(scenario, "domain") as domain:
            yield scenario, str(domain.base_url)
