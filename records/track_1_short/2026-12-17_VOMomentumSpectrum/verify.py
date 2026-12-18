#!/usr/bin/env python3
"""Verify every recorded pair against both original logs and regenerate statistics."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from stats_track1 import analyze_pairs

record = Path(__file__).resolve().parent
result = json.loads((record / "result.json").read_text())
locked = json.loads((record / "locked.json").read_text())
plan = json.loads((record / "plan.json").read_text())

def near(actual, expected):
    if isinstance(actual, list):
        return isinstance(expected, list) and len(actual) == len(expected) and all(
            near(x, y) for x, y in zip(actual, expected)
        )
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(near(actual[k], expected[k]) for k in actual)
    if isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
    return actual == expected

def check_run(row, hashes):
    for field in ("seed", "steps", "ms", "tokens"):
        row[field] = int(row[field])
    row["nll"] = float(row["nll"])
    arm, seed, steps = (row[k] for k in ("arm", "seed", "steps"))
    assert row["host"] == plan["host"]
    assert steps == (locked["budget"] if arm == "candidate" else 1049)
    assert row["tokens"] == (421003264 if arm == "candidate" else 288686080)
    command = json.loads((record / row["command"]).read_text())
    assert [command[k] for k in ("host","arm","seed","steps","replicas")] == [row["host"],arm,seed,steps,1]
    env = command["env"]
    assert env["TRAIN_SEED"] == str(seed) and env["NUM_SCHEDULED_ITERATIONS"] == str(steps - 68)
    if arm == "candidate":
        assert all(env[k] == v for k, v in locked["config"].items())
        assert json.loads(env["SCREEN_SETTINGS"])[0]["gains"] == [0.25, 1]
        console = (record / row["log"]).read_text()
        matches = re.findall(r"^SCREEN_RESULT (.+)$", console, re.M)
        assert len(matches) == 1 and json.loads(matches[0])["nll"] == row["nll"]
    pattern = rf"^step:{steps}/{steps} val_loss:(\S+) train_time:(\d+)ms"
    for field in ("log", "full_log"):
        log = record / row[field]
        data = log.read_bytes()
        assert hashlib.sha256(data).hexdigest() == hashes.pop(row[field])
        text = data.decode()
        assert f"seed {seed};" in text
        matches = re.findall(pattern, text, re.M)
        assert len(matches) == 1
        nll, ms = matches[0]
        assert abs(float(nll) - row["nll"]) <= 5.2e-8 and int(ms) == row["ms"]

def main():
    assert (record / "hardware.initial").read_bytes() == (record / "hardware.end").read_bytes()
    assert len({line.split(", ")[-1] for line in (record / "hardware.initial").read_text().splitlines()}) == 8
    hashes = {file: digest for digest, file in (line.split("  ", 1) for line in (record / "SHA256SUMS").read_text().splitlines())}
    with (record / "runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    for r in runs:
        check_run(r, hashes)
    assert not hashes
    assert [(r["seed"], r["arm"]) for r in runs] == [
        (seed, arm) for seed in locked["paired_seeds"] for arm in plan["pair_orders"][str(seed)]
    ]
    with (record / "paired_differences.csv").open(newline="") as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 16
    for index, pair in enumerate(pairs):
        first, second = runs[2*index:2*index+2]
        by_arm = {r["arm"]: r for r in (first,second)}
        ours, baseline = by_arm["candidate"], by_arm["pr416"]
        assert first["seed"] == second["seed"] == int(pair["seed"])
        assert first["arm"] == pair["first"]
        assert ours["ms"] == int(pair["candidate_ms"]) and baseline["ms"] == int(pair["pr416_ms"])
        assert baseline["ms"] - ours["ms"] == int(pair["saved_ms"])
        assert ours["nll"] == float(pair["candidate_nll"]) and baseline["nll"] == float(pair["pr416_nll"])
    recomputed = analyze_pairs(runs)
    assert near(recomputed | {"stage": "paired", "steps": locked["budget"]}, result)
    print("Verified 16 pairs and all 64 log files.")
    print(json.dumps(recomputed, indent=2))

if __name__ == "__main__":
    main()
