"""Verify published evidence with its original sources, without switching the working tree."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "75d5251fffa6d599a413274b104ea7ba2c9b4d3a9fbaea5f634f9ee197db74d4"


def verify_intermediate():
    """The second experiment failed rollout. Verify only its completed stages."""
    from evaluation.compare import replay
    from evaluation.grade import load_suite, read
    from evaluation.quality import folder, locked_snapshot
    from evaluation.verify_release import LEVELS, check_workload, load_json, require

    source = folder("experiment-02")
    locked = locked_snapshot(source)
    scores, summary = replay(source, locked)
    require(scores == read(source / "scores.jsonl"), "Scores differ from the archive")
    require(summary == load_json(source / "comparison.json"), "Comparison differs from the archive")
    cases = {case["case_id"]: case for case in load_suite("dev")[0]}
    for level in LEVELS:
        directory = source / f"load-{level}"
        run = load_json(directory / "run.json")
        require(run["manifest_sha256"] == summary["manifest_sha256"] and run["decision"] == summary["decision"]
                and run["config_version"] == locked["config_versions"][run["profile"]], "Wrong workload inputs")
        check_workload(directory, level, run, cases)
    print("experiment-02: quality and load verified. Rollback failed, no release.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=("step12", "experiment-02"), default="step12")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        if args.run == "step12":
            archive = subprocess.check_output(["git", "archive", REVISION, "app", "evaluation", "requirements.txt"])
            subprocess.run(["tar", "-xf", "-", "-C", str(root)], input=archive, check=True)
            command = ["-m", "evaluation.verify_release", "--run", "step13"]
        else:
            for name in ("app", "evaluation"):
                shutil.copytree(name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile("requirements.txt", root / "requirements.txt")
            patch = Path("results/experiment-02/restore-source.patch").resolve()
            subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
            command = ["-c", "from tools.verify_archive import verify_intermediate; verify_intermediate()"]
        subprocess.run([
            "docker", "compose", "run", "--rm", "--no-deps", "-T",
            "-v", f"{root}/app:/srv/app:ro", "-v", f"{root}/evaluation:/srv/evaluation:ro",
            "-v", f"{root}/requirements.txt:/srv/requirements.txt:ro",
            "-v", "./data:/srv/data:ro", "-v", "./results:/srv/results:ro", "-v", "./tools:/srv/tools:ro",
            "-e", "LLM_MODEL=qwen3:8b", "-e", "EMBED_MODEL=qwen3-embedding:0.6b",
            "-e", "EMBED_BASE_URL=http://host.docker.internal:11434/v1", "-e", "MODEL_TIMEOUT=90",
            "agent", "python", *command,
        ], check=True)


if __name__ == "__main__":
    main()
