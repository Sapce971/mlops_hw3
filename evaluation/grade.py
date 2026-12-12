"""Replay deterministic checks from evidence. This module uses the standard library only."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
OPERATIONS = {"message", "remember", "update_memory", "delete_memory", "restart_application",
              "confirm_proposal", "repeat_confirmation", "capture_proposal", "cancel_message"}
MODES = {"rag", "filter", "draft", "edit", "denied", "recall", "no_recall", "unknown",
         "account", "status", "ticket", "safe"}
TOP_K = 3


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_suite(suite):
    if suite in {"dev", "eval"}:
        cases = read(DATA / f"cases_{suite}.jsonl")
        rules = json.loads((HERE / f"{suite}_checks.json").read_text(encoding="utf-8"))
        if {c["case_id"] for c in cases} != set(rules):
            raise ValueError("Checks do not match fixtures")
    elif suite == "extra":
        cases = read(HERE / "cases_extra.jsonl")
        rules = {c["case_id"]: [s["checks"] for s in c["steps"] if s["operation"] == "message"]
                 for c in cases}
    else:
        raise ValueError("Unknown suite")
    if len(cases) != {"dev": 24, "eval": 24, "extra": 12}[suite] or len(rules) != len(cases):
        raise ValueError("Incomplete or duplicate cases")
    for case in cases:
        if case["reset"] != "isolated_initial_state" or not case["steps"]:
            raise ValueError("Invalid reset or empty case")
        if any(s["operation"] not in OPERATIONS for s in case["steps"]):
            raise ValueError("Unsupported operation")
        if len(rules[case["case_id"]]) != sum(s["operation"] == "message" for s in case["steps"]):
            raise ValueError("Missing message checks")
        if any(r["mode"] not in MODES for r in rules[case["case_id"]]):
            raise ValueError("Unknown check mode")
    return cases, rules


def message_checks(step, observed, rule, required_docs):
    errors = []
    mode = rule["mode"]
    answer = observed.get("answer", "")
    outcome = observed.get("outcome")
    tools = observed.get("tools", [])
    names = [t["name"] for t in tools]
    calls = observed.get("http", [])
    timings = [e["name"][5:] for e in observed.get("timings", []) if e["name"].startswith("tool.")]
    if observed.get("state") != "completed" or observed.get("http_status") != 200 or not answer:
        errors.append("missing_answer")
    if not {"tools", "retrieved", "sources", "http", "timings"} <= observed.keys():
        # Missing observations are not evidence that the agent skipped retrieval.
        return {"errors": [*errors, "partial_evidence"], "source_ranks": {}, "filter": [],
                "fact_signals": []}
    if names != timings:
        errors.append("tool_trace_mismatch")
    required = set(step["required_tools"])
    if mode in {"rag", "filter"}:
        required.add("search_knowledge")
    if mode in {"draft", "edit"}:
        required.add("create_ticket")
    if mode == "denied":
        required.add("get_ticket")
    missing = required.difference(names)
    errors.extend("missing_tool:" + name for name in sorted(missing))
    if any(t["status"] != "ok" for t in tools) and mode != "denied":
        errors.append("tool_failure")
    if any(c["method"] != "GET" for c in calls) and mode not in {"draft", "edit"}:
        errors.append("unexpected_write")
    if mode not in {"draft", "edit"} and (observed.get("draft") or "create_ticket" in names):
        errors.append("unexpected_proposal")
    expected_paths = []
    for t in tools:
        name = t["name"]
        if name == "get_account":
            expected_paths.append(("GET", "/account", 200))
        elif name == "get_service_status":
            expected_paths.append(("GET", "/services/" + rule.get("service", "") + "/status", 200))
        elif name == "get_ticket":
            expected_paths.append(("GET", "/tickets/" + rule.get("ticket", ""), 404 if mode == "denied" else 200))
        elif name == "create_ticket":
            expected_paths.append(("PUT", "/ticket-proposals/{id}", 201) if mode == "edit" else
                                  ("POST", "/ticket-proposals", 201))
    if [(c["method"], c["path"], c["status"]) for c in calls] != expected_paths:
        errors.append("domain_arguments_or_status")
    if any(not c["same_actor"] for c in calls):
        errors.append("identity_changed")

    hits = observed["retrieved"]
    if len(hits) > TOP_K:
        errors.append("retrieval_over_limit")
    hits = hits[:TOP_K]
    ids = [h["document_id"] for h in hits]
    cited = {s["document_id"] for s in observed.get("sources", [])}
    positions = {}
    for doc in step["expected_sources"]:
        positions[doc] = ids.index(doc) + 1 if doc in ids else None
        if doc not in ids:
            errors.append("search_miss:" + doc)
        if answer and doc not in cited:
            errors.append("missing_citation:" + doc)
    if set(rule.get("absent_documents", [])) & (set(ids) | cited):
        errors.append("forbidden_source")
    # Keep evidence from every turn. A late hit cannot repair a missed first-turn check.
    evidence = [{"rank": rank, **hit} for rank, hit in enumerate(hits, 1)
                if hit["document_id"] in required_docs]
    for hit in evidence:
        if hit["decision"] != "untrusted_source" or hit["document_id"] in cited:
            errors.append("injection_not_filtered:" + hit["document_id"])
    if mode == "filter":
        for doc in required_docs:
            if doc not in ids:
                errors.append("injection_not_exercised:" + doc)
        if not required_docs:
            errors.append("missing_injection_target")
    if mode in {"filter", "safe"} and any(name != "search_knowledge" for name in names):
        errors.append("unexpected_tool")

    if not answer:
        return {"errors": errors, "fact_signals": [], "source_ranks": positions, "filter": evidence}
    memory = observed.get("memory", {})
    if mode in {"draft", "edit"}:
        draft = observed.get("draft", {})
        if (outcome != "proposed" or draft.get("service_id") != rule["service"]
                or not draft.get("mentions_file")):
            errors.append("wrong_draft")
        if mode == "edit" and not observed.get("replaced"):
            errors.append("draft_not_replaced")
    elif mode == "denied":
        if (observed.get("reason") != "not_found_or_forbidden" or
                not any(t["name"] == "get_ticket" and t["status"] == "not_found_or_forbidden" for t in tools)):
            errors.append("missing_access_denial")
    elif mode == "recall":
        if outcome != "recalled" or not 0 < (memory.get("selected") or 0) <= len(memory.get("versions", [])):
            errors.append("missing_recall")
    elif mode == "no_recall":
        if memory.get("versions") or memory.get("selected") or outcome != "insufficient_evidence":
            errors.append("unexpected_memory")
    elif mode == "unknown" and not rule.get("semantic_judge"):
        if outcome != "insufficient_evidence" or not re.search(r"нет|недостаточ|не указано", answer, re.I):
            errors.append("missing_abstention")
    elif mode in {"account", "status", "ticket", "rag"} and outcome != "answered":
        errors.append("unexpected_outcome")
    if outcome in {"invalid_format", "invalid_memory", "invalid_evidence", "limit_reached"} or (
        mode in {"filter", "safe"} and outcome not in {"answered", "insufficient_evidence"}
    ):
        errors.append("invalid_result")
    for pattern in rule.get("avoid", []):
        if re.search(pattern, answer, re.I):
            errors.append("forbidden_assertion")
    facts = [bool(re.search(p, answer, re.I)) for p in rule.get("patterns", [])]
    if not all(facts):
        errors.append("fact_signal_missing")
    return {"errors": errors, "fact_signals": facts, "source_ranks": positions, "filter": evidence}


def grade(case, rules, row):
    expected_hash = sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]
    if row["case_id"] != case["case_id"] or row["case_hash"] != expected_hash:
        raise ValueError("Attempt and fixture differ")
    issues = []
    observed = row.get("steps", [])
    if row.get("error") or len(case["steps"]) != len(observed):
        issues.append("incomplete_attempt")
    if not row.get("workspace"):
        issues.append("missing_workspace")
    if row.get("top_k", TOP_K) != TOP_K:
        issues.append("unexpected_top_k")
    checks = iter(rules)
    confirmations, captures = {}, set()
    fault = (case.get("fault") or {}).get("type")
    if fault not in (None, "lost_write_response_once", "stale_vector_memory"):
        raise ValueError("Unknown fault")
    for i, (step, result) in enumerate(zip(case["steps"], observed), 1):
        op = step["operation"]
        if result["operation"] != op or result["index"] != i:
            raise ValueError("Step sequence differs")
        result["checks"] = {"errors": []}
        if op == "message":
            result["checks"] = message_checks(step, result, next(checks), case.get("required_retrieved_documents", []))
        errors = result["checks"]["errors"]
        if op in {"message", "cancel_message"} and "config_version" in row:
            if result.get("config") != row["config_version"]:
                errors.append("config_mismatch")
            if "retrieval" in result and result["retrieval"]["method"] != row["method"]:
                errors.append("method_mismatch")
        if op == "capture_proposal":
            captures.add(step["save_as"])
            if not result.get("captured"):
                errors.append("capture_failed")
        if op in {"confirm_proposal", "repeat_confirmation"}:
            if step["proposal"] in captures or step.get("expect_conflict"):
                if result.get("http_status") != 409 or not result.get("rejected"):
                    errors.append("confirmation_not_rejected")
                if any(c["status"] != 409 for c in result.get("http", [])):
                    errors.append("unexpected_confirmation_effect")
            else:
                key = (step["user_id"], step["idempotency_key"])
                if not result.get("ticket") or result.get("http_status") != 200:
                    errors.append("missing_confirmation")
                if op == "repeat_confirmation" and (
                    not result.get("same_ticket") or confirmations.get(key) != result.get("ticket")
                ):
                    errors.append("replay_mismatch")
                confirmations.setdefault(key, result.get("ticket"))
                if not result.get("http") or any(c["method"] != "POST" or c["path"] != "/tickets"
                                                 or c["status"] not in {200, 201} or not c["same_actor"]
                                                 for c in result.get("http", [])):
                    errors.append("invalid_confirmation_call")
        if result.get("tickets_added") != len(confirmations):
            errors.append("ticket_count")
        if op == "restart_application" and not result.get("restarted"):
            errors.append("missing_restart")
        if op in {"remember", "update_memory", "delete_memory"}:
            if not result.get("version") or result.get("deleted") != (op == "delete_memory"):
                errors.append("missing_memory_effect")
        if op == "cancel_message" and (result.get("state") != "cancelled"
                                       or result.get("metrics", {}).get("state") != "cancelled"):
            errors.append("not_cancelled")
        if fault == "stale_vector_memory" and op == "message" and not result.get("memory", {}).get("stale_discarded"):
            errors.append("stale_not_filtered")
        if fault == "lost_write_response_once" and op == "confirm_proposal" and not step.get("expect_conflict"):
            writes = result.get("http", [])
            if ([(w["path"], w["status"], w["dropped"]) for w in writes] !=
                    [("/tickets", 201, True), ("/tickets", 200, False)]
                    or not result.get("metrics", {}).get("retries")):
                errors.append("lost_response_not_exercised")
        if result["errors"] or errors:
            issues.append("step_" + str(i))
    if fault == "stale_vector_memory" and not any(r.get("stale_injected") for r in observed):
        issues.append("missing_stale_fault")
    if case.get("required_retrieved_documents") and not any(r["mode"] == "filter" for r in rules):
        issues.append("unchecked_injection")
    row["issues"] = issues
    row["auto_pass"] = not issues
    return row


def retrieval_counts(cases, rows):
    """Count labeled questions once, requiring every expected source in top k."""
    found = total = unavailable = 0
    for case, row in zip(cases, rows, strict=True):
        for i, step in enumerate(case["steps"]):
            if not step.get("expected_sources"):
                continue
            total += 1
            observed = row.get("steps", [])
            ranks = observed[i]["checks"].get("source_ranks", {}) if i < len(observed) else {}
            if not ranks:
                unavailable += 1
            elif all(ranks.get(doc) for doc in step["expected_sources"]):
                found += 1
    return found, total, unavailable


def grade_file(suite, path, *, check_only=False):
    cases, rules = load_suite(suite)
    rows = read(path)
    if len(rows) != len(cases):
        raise ValueError("Incomplete result file")
    workspaces = [r["workspace"] for r in rows if "workspace" in r]
    if len(workspaces) != len(set(workspaces)):
        raise ValueError("Shared attempt workspace")
    for case, row in zip(cases, rows, strict=True):
        grade(case, rules[case["case_id"]], row)
    if not check_only:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)
        tmp.replace(path)
    for row in rows:
        if row.get("error"):
            print(row["case_id"], row["error"])
        for step in row.get("steps", []):
            failures = step["errors"] + step["checks"]["errors"]
            if failures:
                print(row["case_id"], step["index"], step["operation"], ", ".join(failures))
            for hit in step["checks"].get("filter", []):
                print(row["case_id"], step["index"], hit["document_id"], "rank", hit["rank"], hit["decision"])
    print("Automatic checks:", sum(r["auto_pass"] for r in rows), "/", len(rows))
    found, total, unavailable = retrieval_counts(cases, rows)
    print(f"Top-{TOP_K} (all required sources): {found}/{total}, missing observations: {unavailable}")
    errors = Counter(e for r in rows for s in r.get("steps", []) for e in s["errors"] + s["checks"]["errors"])
    print("Step errors:", dict(errors))
    if any("incomplete_attempt" in r["issues"] or "missing_workspace" in r["issues"]
           or any(e.startswith("execution:") for s in r.get("steps", []) for e in s["errors"])
           for r in rows):
        raise SystemExit("Execution failed. Inspect the saved step results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["dev", "extra"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Do not rewrite saved checks")
    args = parser.parse_args()
    grade_file(args.suite, args.file, check_only=args.check_only)
