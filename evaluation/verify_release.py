"""Read-only verification of published evidence. No database or model required."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from app.knowledge import fingerprint
from .compare import replay
from .grade import grade, load_suite, read
from .load import LEVELS, MIX, SCHEDULE, summary
from .quality import folder, locked_snapshot
from .release import selected_profile
from .rollout import SEQUENCE, SMOKE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_workload(directory, level, run, cases):
    rows = read(directory / "requests.jsonl")
    require(run["concurrency"] == level and run["order"] == list(SCHEDULE)
            and run["queries"] == {k: cases[k]["steps"][0]["text"] for k in MIX}, "Mixture changed")
    warmup = rows[:len(MIX)]
    require(len(rows) == len(MIX) + len(SCHEDULE) and [r["case"] for r in warmup] == list(MIX)
            and all(r["phase"] == "warmup" for r in warmup), "Invalid warm-up")
    require(len({r["trace_ref"] for r in rows}) == len(rows), "Repeated trace")
    for row in rows:
        require(row["config_version"] == run["config_version"], "Wrong request version")
        require(abs(row["end_ms"] - row["start_ms"] - row["duration_ms"]) < .001, "Duration mismatch")
        if row["ok"]:
            require(row["http_status"] == 200 and row["terminal"] == "done" and not row["client_error"]
                    and row["first_text_ms"] is not None and row["server"]["state"] == "completed"
                    and row["server"]["outcome"] == "answered" and row["server"]["llm_calls"] > 0,
                    "Successful request without a completed answer")
    saved = load_json(directory / "summary.json")
    stats = summary(rows, level)
    require(stats["peak"] == level and all(saved[k] == v for k, v in stats.items())
            and saved["warmup_successes"] == sum(r["ok"] for r in warmup), "Load summary differs from observations")
    print("Concurrency", level, "successes", stats["successes"], "latency (ms)", stats["duration_ms"],
          "requests/s", round(stats["requests_s"], 4))


def check_rollout(directory, locked, cases, rules, version):
    rows = read(directory / "smoke.jsonl")
    require([r["case_id"] for r in rows] == list(SMOKE), "Missing regression cases")
    for row in rows:
        name = row["case_id"]
        require(grade(cases[name], rules[name], row)["auto_pass"] and row["config_version"] == version,
                "Failed release scenario " + name)
    stages = read(directory / "switch.jsonl")
    require([(r["profile"], r["case"]) for r in stages] == list(SEQUENCE)
            and len({s["dialog_ref"] for s in stages}) == 1, "Wrong switch sequence or dialog")
    history = fingerprint([])
    previous = []
    for i, stage in enumerate(stages):
        require(stage["history_before"] == history and stage["previous_requests"] == previous
                and stage["messages_before"] == 2 * i and stage["messages_after"] == 2 * i + 2
                and stage["config_version"] == locked["config_versions"][stage["profile"]]
                and stage["outcome"] == "answered" and stage["request_ref"] not in previous,
                "Lost dialog history or wrong profile")
        previous.append(stage["request_ref"])
        history = stage["history_after"]
    result = load_json(directory / "summary.json")
    require(result["rollback_verified"] and result["passed"] and result["messages"] == 2 * len(stages)
            and result["smoke"] == dict.fromkeys(SMOKE, True), "Inconsistent rollout summary")
    print("Release scenarios:", len(rows), "messages preserved:", result["messages"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    directory = folder(parser.parse_args().run)
    locked = locked_snapshot(directory)
    scores, comparison = replay(directory, locked)
    require(comparison["review"]["sufficient"], "Incomplete manual review")
    require(scores == read(directory / "scores.jsonl"), "Published scores differ from observations")
    require(comparison == load_json(directory / "comparison.json"), "Quality report changed")
    profile = selected_profile(comparison["decision"])
    version = locked["config_versions"][profile]
    cases, rules = load_suite("dev")
    cases = {case["case_id"]: case for case in cases}
    for level in (*LEVELS, None):
        target = directory / (f"load-{level}" if level else "rollout")
        run = load_json(target / "run.json")
        require(run["manifest_sha256"] == comparison["manifest_sha256"] and run["index"] == locked["index"]
                and run["decision"] == comparison["decision"] and run["profile"] == profile
                and run["config_version"] == version, "Mismatched release inputs")
        for name, digest in run["runner_sha256"].items():
            file = Path(__file__).with_name(name)
            require(sha256(file.read_bytes()).hexdigest() == digest, "Changed evaluation code: " + name)
        if level:
            check_workload(target, level, run, cases)
        else:
            check_rollout(target, locked, cases, rules, version)


if __name__ == "__main__":
    main()
