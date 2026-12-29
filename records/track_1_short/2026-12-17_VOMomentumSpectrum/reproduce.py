#!/usr/bin/env python3
"""Run the locked Track 1 configuration, or an interleaved pair on one eight-GPU node."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

RECORD = Path(__file__).resolve().parent
CANDIDATE = RECORD.parents[2]
BASELINE_SHA = "270135475e3c8d55fe441ef89ba1e3ea906018e4"

def gpu_inventory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    if len(output) != 8 or any("NVIDIA H100" not in line for line in output):
        raise SystemExit("Expected eight H100 GPUs visible to nvidia-smi.")
    return output

def job(arm, seed, source, job_dir, data_path, config):
    label = f"{arm}_s{seed}"
    # Ignore inherited benchmark knobs while preserving CUDA, cache and loader paths.
    env = os.environ.copy()
    for key in (
        *config["config"], "NUM_SCHEDULED_ITERATIONS", "TRAIN_SEED", "EXACT_LEVERS",
        "SCREEN_SETTINGS", "SCREEN_SERIES", "TRACK1_OUTPUT_DIR", "SPEC_RECORD",
    ):
        env.pop(key, None)
    env.update({
        "DATA_PATH": str(data_path),
        "TRAIN_SEED": str(seed),
        "NUM_SCHEDULED_ITERATIONS": str(config["budget"] - 68 if arm == "candidate" else 981),
    })
    if arm == "candidate":
        env.update(config["config"])
        env.update({
            "SCREEN_SERIES": "paired",
            "SCREEN_SETTINGS": json.dumps([{"name": label, "gains": [0.25, 1]}]),
            "TRACK1_OUTPUT_DIR": str(job_dir),
        })
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8", "train_gpt.py"]
    saved_keys = set(config["config"]) | {
        "DATA_PATH", "TRAIN_SEED", "NUM_SCHEDULED_ITERATIONS", "SCREEN_SERIES",
        "SCREEN_SETTINGS", "TRACK1_OUTPUT_DIR", "CUDA_HOME", "LD_LIBRARY_PATH",
        "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "TIKTOKEN_CACHE_DIR", "HF_HUB_OFFLINE",
    }
    environment = {key: env[key] for key in sorted(saved_keys & env.keys())}
    print(f"[{label}] cd {shlex.quote(str(source))}", flush=True)
    print(shlex.join(["env", *(f"{k}={v}" for k, v in environment.items()), *command]), flush=True)
    return env, command, environment

def run(arm, seed, source, job_dir, data_path, config, hardware, dry_run):
    env, command, environment = job(arm, seed, source, job_dir, data_path, config)
    if dry_run:
        return
    if hardware != gpu_inventory():
        raise SystemExit("GPU allocation changed.")
    job_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "arm": arm, "seed": seed, "gpus": hardware, "source": str(source),
        "commit": git(source, "rev-parse", "HEAD"),
        "started": datetime.now(timezone.utc).isoformat(), "argv": command,
        "env": environment,
    }
    (job_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    logs = source / "logs"
    before = set(logs.glob("*.txt"))
    with (job_dir / "console.log").open("wb") as stream:
        status = subprocess.run(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    (job_dir / "exit").write_text(f"{status}\n")
    new = set(logs.glob("*.txt")) - before
    if len(new) == 1:
        import shutil
        shutil.copy2(next(iter(new)), job_dir / "original.txt")
    if status or len(new) != 1:
        raise SystemExit(f"{arm} seed {seed} exited {status}; inspect {job_dir}")

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["candidate", "pr416", "paired"], default="paired")
    parser.add_argument("--baseline", type=Path, help="separate, clean #416 checkout")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--seed", type=int, action="append")
    scope.add_argument("--all-pairs", action="store_true", help="use the recorded seeds 500–515")
    parser.add_argument("--data-path", type=Path, default=Path(os.environ.get("DATA_PATH", str(CANDIDATE))))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.arm != "candidate":
        if args.baseline is None:
            parser.error("--baseline is required for baseline or paired runs")
        args.baseline = args.baseline.resolve()
        if git(args.baseline, "rev-parse", "HEAD") != BASELINE_SHA or git(args.baseline, "status", "--porcelain", "--untracked-files=no"):
            parser.error("expected a clean #416 checkout at " + BASELINE_SHA)
    config = json.loads((RECORD / "locked.json").read_text())
    seeds = config["paired_seeds"] if args.all_pairs else args.seed or [500]
    if len(set(seeds)) != len(seeds):
        parser.error("duplicate seeds")
    data_path = args.data_path.resolve()
    marker = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.out or Path.cwd() / "logs" / ("track1-" + marker)).resolve()
    hardware = [] if args.dry_run else gpu_inventory()
    if not args.dry_run:
        shards = data_path / "data/fineweb10B"
        if not list(shards.glob("fineweb_train_*.bin")) or not list(shards.glob("fineweb_val_*.bin")):
            parser.error("--data-path must contain data/fineweb10B with training and validation shards")
    for seed in seeds:
        if args.arm == "paired":
            order = ("pr416", "candidate") if seed % 2 == 0 else ("candidate", "pr416")
        else:
            order = (args.arm,)
        for arm in order:
            source = CANDIDATE if arm == "candidate" else args.baseline
            run(arm, seed, source, out / f"seed-{seed}" / arm, data_path, config, hardware, args.dry_run)

if __name__ == "__main__":
    main()
