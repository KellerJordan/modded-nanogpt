# Derived from PR #459, records/track_1_short/2026-12-29_PackedShortWindows.
"""Reproduce the #453 paired Track 1 protocol. Requires sibling base/ and cand/ trees."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_hash(root):
    files = [
        root / "run.sh",
        root / "train_gpt.py",
        *sorted((root / "track_1_short").rglob("*.py")),
        *sorted((root / "track_1_short").rglob("*.npy")),
    ]
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def all_seeds():
    return [('base', [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407]), ('cand', [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407]), ('cand', [1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415]), ('base', [1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415])]


def gpu():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,power.limit", "--format=csv,noheader"],
        text=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    plan = all_seeds()
    machine = gpu()
    assert len(machine.splitlines()) == 8 and all("H100" in line for line in machine.splitlines())
    sources = {a: code_hash(root / a) for a, _ in plan}
    metadata = {"start": now(), "hostname": platform.node(), "gpu": machine, "code": sources, "blocks": plan}
    with (dest / "manifest.json").open("x") as file:
        json.dump(metadata, file, indent=2)
    with (dest / "runs.csv").open("x") as sheet:
        writer = csv.writer(sheet, lineterminator="\n")
        writer.writerow("block source seed steps tokens ms nll".split())
        for block, (arm, seeds) in enumerate(plan, 1):
            src = root / arm
            assert src.resolve().name == arm
            out = dest / f"block{block}"
            out.mkdir()
            assert gpu() == machine and code_hash(src) == sources[arm]
            settings = [dict(name=f"{arm}_s{s}", gains=[0.25, 1], seed=s) for s in seeds]
            series = "ps3_64_512w_merged"
            env = dict(
                os.environ,
                TRAIN_SEED=str(seeds[0]),
                NUM_SCHEDULED_ITERATIONS="1455",
                SCREEN_SETTINGS=json.dumps(settings),
                SCREEN_SERIES=series,
                NPROC_PER_NODE="8",
                TRACK1_OUTPUT_DIR=str(out),
            )
            print(now(), "BEGIN", block, arm, seeds, flush=True)
            logs = src / "logs"
            old = set(logs.glob("*.txt"))
            with (out / "stdout.txt").open("xb") as console:
                rc = subprocess.call(
                    ["sh", "run.sh"],
                    cwd=src,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=console,
                    stderr=subprocess.STDOUT,
                )
            (out / "exit").write_text(str(rc) + "\n")
            for log in set(logs.glob("*.txt")) - old:
                shutil.copy(log, out / log.name)
            if rc:
                raise SystemExit(rc)
            assert len(list(out.glob("*.txt"))) == 2
            assert code_hash(src) == sources[arm]
            for trial in settings:
                r = json.loads((out / (trial["name"] + ".json")).read_text())
                assert (
                    r["label"],
                    r["seed"],
                    r["source"],
                    r["steps"],
                    r["tokens"],
                    r["env"],
                    r["series"],
                ) == (trial["name"], trial["seed"], arm, 1495, 409993216, trial, series), r
                assert math.isfinite(r["nll"]) and r["ms"] > 0
                assert all((out / f"{trial['name']}.r{rank}.audit").stat().st_size for rank in range(8))
                writer.writerow([block, arm, r["seed"], 1495, 409993216, r["ms"], r["nll"]])
                sheet.flush()
                print(r, flush=True)
            print(now(), "END", block, arm, flush=True)
    assert gpu() == machine
    (dest / "complete").write_text(now() + "\n")


if __name__ == "__main__":
    main()
