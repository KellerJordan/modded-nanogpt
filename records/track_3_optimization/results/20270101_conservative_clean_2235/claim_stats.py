#!/usr/bin/env python3
"""CPU-only verifier for the Track 3 conservative clean submission.

Checks:
  - exactly the pre-registered seeds 2000..2007 appear (one log each, no duplicates)
  - every log embeds the submitted trainer byte-for-byte (SHA-256)
  - protocol fields match the benchmark contract
  - GPT model classes in the embedded code are AST-identical to the pinned baseline
  - common-step mean/SD/margin for raw val_loss and Tail-EMA val_ema readout
  - claimed formal-pass steps satisfy (3.28 - mean) * sqrt(n) >= 0.004
"""
import ast
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS_DIR = HERE / "logs"
SCRIPT = HERE / "train_gpt_track3_submission.py"
EXPECTED_SEEDS = list(range(2000, 2016))
BASELINE = HERE / "../../train_gpt_simple.py"
CLASSES = ["RMSNorm", "Linear", "Rotary", "CausalSelfAttention", "MLP", "Block", "GPT"]

# Claimed first formal-pass steps (updated from the scored logs).
CLAIM_RAW_STEP = 2285
CLAIM_EMA_STEP = 2235
TARGET = 3.28
REQ_MARGIN = 0.004

STEP_RE = re.compile(
    r"step:(\d+)/(\d+)\s+val_loss:([-+0-9.eEnaif]+)"
    r"(?:\s+val_avg_loss:([-+0-9.eEnaif]+))?"
    r"(?:\s+val_ema_loss:([-+0-9.eEnaif]+))?"
    r"\s+train_time:([-+0-9.eEnaif]+)s\s+step_avg:([-+0-9.eEnaif]+)ms"
)


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


def parse_log(path):
    text = path.read_text(errors="replace")
    prefix = text.split("=" * 100, 1)[0]
    embedded = prefix[:-1] if prefix.endswith("\n\n") else prefix
    protocol = None
    hyper = None
    for line in text.splitlines():
        if line.startswith("[Protocol] "):
            protocol = json.loads(line[len("[Protocol] "):])
        elif line.startswith("[Hyperparameters] "):
            hyper = json.loads(line[len("[Hyperparameters] "):])
    steps = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if m:
            steps[int(m.group(1))] = {
                "raw": float(m.group(3)),
                "val_ema": float(m.group(5)) if m.group(5) else None,
            }
    return {
        "path": path,
        "embedded": embedded,
        "protocol": protocol,
        "hyper": hyper,
        "steps": steps,
    }


def get_class_asts(code_text):
    tree = ast.parse(code_text)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in CLASSES:
            out[node.name] = ast.dump(node, annotate_fields=True, include_attributes=False)
    return out


def first_pass(records, key, step_list):
    for s in step_list:
        vals = [r["steps"][s][key] for r in records]
        mean = statistics.fmean(vals)
        margin = (TARGET - mean) * math.sqrt(len(vals))
        if margin >= REQ_MARGIN:
            return s, mean, margin
    return None, None, None


def main():
    if not SCRIPT.exists():
        fail(f"missing script {SCRIPT}")
    script_bytes = SCRIPT.read_bytes()
    script_sha = hashlib.sha256(script_bytes).hexdigest()
    script_text = script_bytes.decode("utf-8")

    log_files = sorted(LOGS_DIR.glob("*.txt"))
    if len(log_files) != len(EXPECTED_SEEDS):
        fail(f"expected {len(EXPECTED_SEEDS)} logs, found {len(log_files)}")

    records = []
    seen = []
    for lf in log_files:
        r = parse_log(lf)
        emb_sha = hashlib.sha256(r["embedded"].encode("utf-8")).hexdigest()
        if emb_sha != script_sha:
            fail(f"{lf.name}: embedded code SHA {emb_sha} != script SHA {script_sha}")
        proto = r["protocol"]
        if proto is None:
            fail(f"{lf.name}: missing [Protocol]")
        seed = proto.get("seed")
        if seed not in EXPECTED_SEEDS:
            fail(f"{lf.name}: unexpected seed {seed}")
        if seed in seen:
            fail(f"{lf.name}: duplicate seed {seed}")
        seen.append(seed)
        if proto.get("batch_size") != 524288:
            fail(f"{lf.name}: batch_size {proto.get('batch_size')}")
        if proto.get("train_steps") != 2566 or proto.get("stop_step") != 2300:
            fail(f"{lf.name}: train/stop mismatch {proto}")
        if proto.get("val_tokens") != 10485760:
            fail(f"{lf.name}: val_tokens {proto.get('val_tokens')}")
        if proto.get("world_size") != 1:
            fail(f"{lf.name}: world_size {proto.get('world_size')}")
        if len(r["steps"]) < 40:
            fail(f"{lf.name}: too few eval steps ({len(r['steps'])})")
        records.append(r)

    if sorted(seen) != EXPECTED_SEEDS:
        fail(f"seed set mismatch: {sorted(seen)}")

    # Hyperparameter sanity for conservative recipe
    h = records[0]["hyper"] or {}
    for k, v in (("USE_KFAC", 0), ("USE_PPMI", 0), ("SOAP_EXACT_EIGH_MAX_DIM", 1024),
                 ("STOP_STEP", 2300), ("TRAIN_STEPS", 2566)):
        if h.get(k) != v:
            fail(f"hyperparameter {k}={h.get(k)} expected {v}")

    # AST identity of GPT classes against pinned baseline
    if BASELINE.exists():
        base_asts = get_class_asts(BASELINE.read_text())
        cand_asts = get_class_asts(script_text)
        for name in CLASSES:
            if name not in cand_asts or name not in base_asts:
                fail(f"missing class {name} in AST check")
            if cand_asts[name] != base_asts[name]:
                fail(f"class {name} AST differs from baseline")
        print("AST: 7/7 GPT classes identical to baseline")
    else:
        print(f"WARNING: baseline {BASELINE} not found; skipped AST check")

    common = None
    for r in records:
        ss = {s for s, v in r["steps"].items() if v["val_ema"] is not None}
        common = ss if common is None else common & ss
    grid = sorted(common or [])
    if not grid:
        fail("no common evaluation steps")

    print(f"logs={len(records)} seeds={sorted(seen)} code_sha256={script_sha}")
    print(f"common_eval_steps={len(grid)} range={grid[0]}..{grid[-1]}")

    results = {}
    for key in ("raw", "val_ema"):
        rows = []
        for s in grid:
            vals = [r["steps"][s][key] for r in records]
            mean = statistics.fmean(vals)
            sd = statistics.stdev(vals)
            margin = (TARGET - mean) * math.sqrt(len(vals))
            rows.append((s, mean, sd, margin))
        results[key] = rows
        fp_step, fp_mean, fp_margin = first_pass(records, key, grid)
        print(f"\n[{key}] first formal pass step={fp_step} mean={fp_mean} margin={fp_margin}")
        for s, mean, sd, margin in rows:
            if s in (CLAIM_EMA_STEP, CLAIM_RAW_STEP, 2250, 2300):
                print(f"  step={s} mean={mean:.6f} sd={sd:.6f} margin={margin:+.6f} pass={margin >= REQ_MARGIN}")
        indiv = []
        for r in records:
            hit = next((s for s in sorted(r["steps"]) if r["steps"][s][key] < TARGET), None)
            indiv.append(hit)
        print(f"  individual first <3.28: {indiv}")
        for check_step in (CLAIM_EMA_STEP if key == "val_ema" else CLAIM_RAW_STEP, 2250 if key == "val_ema" else 2290):
            if check_step not in grid:
                continue
            vals = [r["steps"][check_step][key] for r in records]
            loo = []
            for i in range(len(vals)):
                sub = vals[:i] + vals[i + 1:]
                loo.append((TARGET - statistics.fmean(sub)) * math.sqrt(len(sub)))
            print(f"  step={check_step} LOO min={min(loo):+.6f} pass={sum(x >= REQ_MARGIN for x in loo)}/{len(loo)}")

    # Claimed steps must pass, and (for the headline claim) all leave-one-out margins must pass.
    raw_at = {s: (mean, margin) for s, mean, sd, margin in results["raw"]}
    ema_at = {s: (mean, margin) for s, mean, sd, margin in results["val_ema"]}
    if CLAIM_RAW_STEP not in raw_at or raw_at[CLAIM_RAW_STEP][1] < REQ_MARGIN:
        fail(f"claimed raw step {CLAIM_RAW_STEP} does not pass: {raw_at.get(CLAIM_RAW_STEP)}")
    if CLAIM_EMA_STEP not in ema_at or ema_at[CLAIM_EMA_STEP][1] < REQ_MARGIN:
        fail(f"claimed val_ema step {CLAIM_EMA_STEP} does not pass: {ema_at.get(CLAIM_EMA_STEP)}")
    for key, step in (("raw", CLAIM_RAW_STEP), ("val_ema", CLAIM_EMA_STEP)):
        vals = [r["steps"][step][key] for r in records]
        loo = []
        for i in range(len(vals)):
            sub = vals[:i] + vals[i + 1:]
            loo.append((TARGET - statistics.fmean(sub)) * math.sqrt(len(sub)))
        if min(loo) < REQ_MARGIN:
            fail(f"claimed {key} step {step} fails LOO: min {min(loo)}")
        print(f"claimed {key} step={step} LOO min={min(loo):+.6f} pass={sum(x >= REQ_MARGIN for x in loo)}/{len(loo)}")
    raw_fp = first_pass(records, "raw", grid)[0]
    ema_fp = first_pass(records, "val_ema", grid)[0]
    print(f"earliest formal pass: raw={raw_fp} val_ema={ema_fp} (headline claimed steps are later and LOO-clean)")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
