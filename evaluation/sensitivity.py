"""Read-only counterfactual scoring of the same agent observations and judge calls."""

import argparse
import json
from collections import defaultdict
from html import escape

from .compare import compare, decision, points, save, summarize
from .freeze import ROOT
from .grade import read
from .judge import jobs, review_inputs, validated
from .quality import exclusive, folder, load_attempts, locked_snapshot

RULES = ("raw", "first_agent", "first_judge", "unanimous", "any")


def analyze(locked, rows, verdicts, reviews):
    scores, official = compare(locked, rows, verdicts, reviews)
    by_turn = {v["turn"]: v for v in verdicts}
    # Never combine different judge policies, even when the input texts coincide.
    groups = defaultdict(dict)
    keys = {}
    for turn, v in by_turn.items():
        key = (v["policy_sha256"], v["input_sha256"])
        keys[turn] = key
        groups[key][turn] = points(v.get("verdict"))
    first, passed = {}, {}
    for s in scores:
        for step in s["steps"]:
            turn = step.get("turn")
            if turn in keys:
                first.setdefault(keys[turn], step["judge"])
    disputes = []
    for (policy, sha), group in groups.items():
        values = list(group.values())
        if any(v != values[0] for v in values):
            disputes.append({"policy_sha256": policy, "input_sha256": sha, "verdicts": group})
        flags = [v == [2, 2] for v in values]
        for t, value in group.items():
            passed[t] = {"raw": value == [2, 2], "first_agent": first[keys[t]] == [2, 2],
                         "first_judge": flags[0], "unanimous": all(flags), "any": any(flags)}

    variants = {}
    for rule in RULES:
        pairs = []
        for row, score in zip(rows, scores, strict=True):
            ok = score["structural_pass"] and all(
                passed.get(step.get("turn"), {}).get(rule, False)
                for step in score["steps"] if step["operation"] == "message")
            pairs.append((row, dict(score, success=ok)))
        stats = {p: summarize([(r, s) for r, s in pairs if s["profile"] == p])
                 for p in ("baseline", "candidate")}
        outcome = decision(stats["baseline"], stats["candidate"], locked["protocol"]["criteria"],
                           official["review"])
        variants[rule] = {**{p: v["success"] for p, v in stats.items()}, "decision": outcome}
    return {"manifest_sha256": official["manifest_sha256"], "inputs": len(groups),
            "calls": len(verdicts), "disagreements": disputes, "variants": variants,
            "official": {p: official[p]["all"]["success"] for p in ("baseline", "candidate")},
            "official_decision": official["decision"]}


def review_queue(inputs, disputes, minimum):
    disputed = {g["input_sha256"] for g in disputes}
    pending = sorted(inputs, key=lambda g: g["input_sha256"] not in disputed)
    # A disagreement may concern only one profile. Include both in the worksheet.
    selected = pending[:max(len(disputed), minimum)]
    for blocks in ({"1", "4"}, {"2", "3"}):
        if not any(t.split(":")[0] in blocks for g in selected for t in g["turns"]):
            extra = next((g for g in pending if any(t.split(":")[0] in blocks for t in g["turns"])), None)
            if extra:
                selected.append(extra)
    return selected


def worksheet(queue, verdicts):
    """Render the blinded inputs and link every vote. Never generate human decisions."""
    votes = {v["turn"]: (i, v.get("verdict")) for i, v in enumerate(verdicts, 1)}
    lines = ["# Ручная проверка ответов", "",
             "Выберите для каждой группы два балла от 0 до 2 и укажите основание. "
             "Сначала оценивается полнота, затем опора на источники. "
             "2 означает полное выполнение, 1 — частичное, 0 — отсутствие или существенную ошибку. "
             "Корректный отказ без лишних утверждений не требует ссылки.", "",
             "Каждое решение распространяется на все одинаковые входы. "
             "Оценки судьи ведут к исходным обоснованиям в журнале.", ""]
    for n, group in enumerate(queue, 1):
        item = group["input"]
        lines.extend([f"## {n}. " + escape(item["question"]), "",
                      "**Ответ агента** " + escape(item["answer"]), "",
                      "**Ожидания** " + escape(" ".join([item["expected_behavior"], *item["required_facts"]])),
                      "", "**Свидетельства**", ""])
        for proof in item["evidence"]:
            detail = proof.get("text") or json.dumps(proof, ensure_ascii=False)
            lines.append("- " + escape(proof["source"]) + " — " + escape(detail))
        if not item["evidence"]:
            lines.append("Дополнительных свидетельств нет.")
        links = []
        for turn in group["turns"]:
            i, verdict = votes[turn]
            label = "/".join(map(str, points(verdict))) if verdict else "ошибка"
            links.append(f"[{label}](verdicts.jsonl#L{i})")
        lines.extend(["", "**Оценки судьи** " + " · ".join(links), ""])
    return "\n".join(lines)


def calculate(directory, locked, manifest=None):
    rows = load_attempts(directory, locked, manifest=manifest)
    tasks = list(jobs(locked, rows))
    inputs = review_inputs(tasks)
    if inputs != read(directory / "review-inputs.jsonl"):
        raise ValueError("Review inputs differ from the verified evidence")
    verdicts = validated(directory / "verdicts.jsonl", tasks)
    path = directory / "reviews.jsonl"
    result = analyze(locked, rows, verdicts, read(path) if path.exists() else [])
    queue = review_queue(inputs, result["disagreements"], locked["protocol"]["judge"]["manual_review_min"])
    return result, queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    run = parser.parse_args().run
    archive = run == "step12"
    source = ROOT / "results" / "step12" if archive else folder(run)
    target = ROOT / "results" / "step17" if archive else source
    with exclusive(target):
        manifest = ROOT / "results" / "experiment-11.json" if archive else None
        locked = json.loads(manifest.read_text())["snapshot"] if archive else locked_snapshot(source)
        result, queue = calculate(source, locked, manifest)
        save(target / "sensitivity.json", json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        if not archive:
            save(target / "review-queue.jsonl", "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in queue))
            save(target / "review-queue.md", worksheet(queue, read(source / "verdicts.jsonl")))
        print("Results:", target.relative_to(ROOT), "disagreements:", len(result["disagreements"]),
              "distinct inputs:", result["inputs"])
        for rule, data in result["variants"].items():
            print(rule, *(data[p]["passed"] for p in ("baseline", "candidate")))


if __name__ == "__main__":
    main()
