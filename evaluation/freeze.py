"""Build and verify the pre-evaluation snapshot without calling a model."""

import json
import os
import re
import tomllib
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from app import dialogs, knowledge
from app.model_api import Endpoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name("experiment.toml")
MANIFEST = ROOT / "results" / "experiment-11.json"


def validate_pair(configs, protocol):
    if set(configs) != {"baseline", "candidate"}:
        raise ValueError("Expected exactly two variants")
    common = deepcopy(configs)
    for profile, method in (("baseline", "dense"), ("candidate", "hybrid")):
        search = common[profile]["rag"]["search"]
        if search.pop("method") != method or search["top_k"] != protocol["criteria"]["retrieval_top_k"]:
            raise ValueError("Unexpected method or retrieval depth")
    if common["baseline"] != common["candidate"]:
        raise ValueError("Only rag.search.method may differ")
    experiment = protocol["experiment"]
    if experiment["changed_field"] != "rag.search.method" or experiment["attempts_per_case"] < 2:
        raise ValueError("Invalid comparison protocol")
    order = experiment["order"]
    if set(order) != set(configs) or any(order.count(p) != experiment["attempts_per_case"] for p in configs):
        raise ValueError("Unbalanced run order")


def snapshot():
    protocol = tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    model = os.environ["LLM_MODEL"]
    embed = Endpoint.from_env("EMBED")
    configs = {p: deepcopy(dialogs.agent_config(embed.model, model, knowledge.settings_for(p)))
               for p in knowledge.VARIANTS}
    validate_pair(configs, protocol)
    pins = protocol["ollama_sha256"]
    names = {model, embed.model, protocol["judge"]["model"]}
    if set(pins) != names or not all(re.fullmatch("[a-f0-9]{64}", d) for d in pins.values()):
        raise ValueError("Model names or digests differ from the experiment specification")

    # The held-out suite is hashed as bytes only. No inspection of its questions or answers.
    experiment = protocol["experiment"]
    files = [ROOT / experiment[k] for k in ("development", "held_out", "supplement")]
    corpus = ROOT / "data" / "knowledge.jsonl"
    files.extend([corpus, ROOT / "data" / "service_state.json", ROOT / "requirements.txt", PROTOCOL])
    files.extend(p for p in (ROOT / "app").rglob("*") if p.suffix in {".py", ".sql", ".toml"})
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    docs = [json.loads(s) for s in corpus.read_text(encoding="utf-8").splitlines() if s.strip()]
    active = sorted((d for d in docs if d["status"] == "current"), key=lambda d: d["document_id"])
    return {
        "schema": 1,
        "protocol": protocol,
        "configs": configs,
        "config_versions": {k: knowledge.fingerprint(v) for k, v in configs.items()},
        "index": {"index_version": knowledge.index_version(embed),
                  "corpus_version": knowledge.fingerprint(active), "documents": len(active),
                  "chunks": sum(1 for d in active for _ in knowledge.split_text(d["text"]))},
        "sha256": hashes,
    }


def freeze(path, payload):
    """Keep the original timestamp. Never replace the record of an earlier decision."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("snapshot") != payload:
            raise ValueError("Experiment changed. The original manifest has been preserved.")
        return saved
    record = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "snapshot": payload}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return record


if __name__ == "__main__":
    manifest = freeze(MANIFEST, snapshot())
    print("Verified", MANIFEST.relative_to(ROOT), manifest["frozen_at"])
    for name, config in manifest["snapshot"]["configs"].items():
        print(name, manifest["snapshot"]["config_versions"][name], config["rag"]["search"]["method"])
    print("Only rag.search.method differs")
