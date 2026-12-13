"""Blind, one-turn local evaluation. Store usage separately, including failed calls."""

import argparse
import asyncio
import json
import os
from dataclasses import replace

import httpx

from app import rag, runtime
from app.model_api import Endpoint, ModelAPI, ModelResponseError
from .grade import read
from .quality import append, check_models, exclusive, folder, load_attempts, locked_snapshot
from .rubric import Rubric, digest, mask


def validate_verdict(verdict):
    if not isinstance(verdict, dict) or any(type(verdict.get(k)) is not int or verdict[k] not in (0, 1, 2)
                                            for k in ("completeness", "support")):
        raise ValueError("Scores must be integers in [0, 2]")
    if not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip():
        raise ValueError("Missing reason")
    return {"completeness": verdict["completeness"], "support": verdict["support"],
            "reason": mask(verdict["reason"].strip())}


def jobs(locked, rows):
    policy = locked["protocol"]["judge"]
    # Fixed order independent of the agent's execution order. Never pool duplicate answers.
    for turn, payload in sorted(Rubric().turns(rows), key=lambda item: digest(item[0])):
        yield {"turn": turn, "input_sha256": digest(payload), "policy_sha256": digest(policy),
               "model": policy["model"]}, payload


def review_inputs(tasks):
    """Group byte-equivalent evidence for independent review, never for model inference."""
    groups = {}
    for identity, payload in tasks:
        sha = identity["input_sha256"]
        group = groups.setdefault(sha, {"input_sha256": sha, "turns": [], "input": payload})
        group["turns"].append(identity["turn"])
    for group in groups.values():
        group["turns"].sort()
    return sorted(groups.values(), key=lambda g: g["turns"][0])


def validated(path, tasks, *, complete=True):
    done = read(path) if path.exists() else []
    if len(done) > len(tasks) or (complete and len(done) != len(tasks)):
        raise ValueError(f"Expected {len(tasks)} verdicts, found {len(done)}")
    for row, (identity, _) in zip(done, tasks):
        if any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("Judgment does not match the observed turn and frozen rubric")
        if not row.get("error"):
            validate_verdict(row["verdict"])
    return done


async def judge_one(api, policy, identity, payload):
    run = runtime.Run("judge")
    token = runtime.CURRENT.set(run)
    result = dict(identity)
    try:
        answer = await api.chat(
            [{"role": "system", "content": policy["prompt"]},
             {"role": "user", "content": rag.encode(payload)}],
            max_tokens=policy["max_tokens"], temperature=policy["temperature"],
            response_format={"type": policy["response_format"]},
        )
        result["verdict"] = validate_verdict(json.loads(answer["content"]))
        runtime.outcome("judged")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, ModelResponseError, runtime.Limit) as exc:
        result["error"] = type(exc).__name__
        runtime.outcome("failed", type(exc).__name__)
    finally:
        runtime.CURRENT.reset(token)
    record = run.result(502 if "error" in result else 200)
    result["metrics"] = {k: v for k, v in record.items() if k not in ("context", "spans")}
    return result


async def execute(directory, locked, rows):
    tasks = list(jobs(locked, rows))
    inputs = directory / "review-inputs.jsonl"
    groups = review_inputs(tasks)
    if not inputs.exists():
        temp = inputs.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for group in groups:
                append(stream, group)
        temp.replace(inputs)
    elif read(inputs) != groups:
        raise ValueError("Review inputs differ from the original turns")
    output = directory / "verdicts.jsonl"
    done = validated(output, tasks, complete=False)
    if len(done) < len(tasks):
        check_models(locked)
        policy = locked["protocol"]["judge"]
        endpoint = replace(Endpoint.from_env("LLM"), model=policy["model"])
        async with httpx.AsyncClient(timeout=float(os.environ["MODEL_TIMEOUT"]), trust_env=False) as client:
            api = ModelAPI(client, endpoint)
            with output.open("a", encoding="utf-8") as stream:
                for i, (identity, payload) in enumerate(tasks[len(done):], len(done) + 1):
                    print(f"Judge {i}/{len(tasks)}", identity["turn"], flush=True)
                    row = await judge_one(api, policy, identity, payload)
                    append(stream, row)
    verdicts = validated(output, tasks)
    print("Judgments:", len(verdicts), "errors:", sum("error" in v for v in verdicts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    directory = folder(args.run)
    with exclusive(directory):
        locked = locked_snapshot(directory)
        asyncio.run(execute(directory, locked, load_attempts(directory, locked)))
        print(f"Next: make sensitivity RUN={directory.name}")


if __name__ == "__main__":
    main()
