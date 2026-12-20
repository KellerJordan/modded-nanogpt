#!/usr/bin/env python3
"""Self-contained stdlib-only verifier for the Track 3 2,265-step submission.

Usage:
    python3 claim_stats.py
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "train_gpt_v9_solo1.py"
OFFICIAL_BASELINE = HERE.parent.parent / "train_gpt_simple.py"
MODEL_CLASSES = (
    "RMSNorm",
    "Linear",
    "Rotary",
    "CausalSelfAttention",
    "MLP",
    "Block",
    "GPT",
)
GRID_STEPS = (2250, 2255, 2260, 2265, 2270, 2275)
SEP = "=" * 100

REFS = (
    ("Record #46 (accepted)", 2690, 3.27832875, 8),
    ("PR #419 (open)", 2380, 3.27835000, 8),
    ("PR #420 (open)", 2310, 3.27856375, 16),
    ("PR #424 (open)", 2280, 3.27891313, 16),
    ("PR #429 (open)", 2275, 3.27891607, 16),
)


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (1e-30 if abs(c) < 1e-30 else c)
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (1e-30 if abs(c) < 1e-30 else c)
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _student_t_cdf(t_val: float, df: float) -> float:
    x = df / (df + t_val * t_val)
    bt = math.exp(
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - math.lgamma(0.5)
        + 0.5 * df * math.log(x)
        + 0.5 * math.log(1.0 - x)
    )
    a, b = 0.5 * df, 0.5
    if x < (a + 1.0) / (a + b + 2.0):
        ib = bt * _betacf(a, b, x) / a
    else:
        ib = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return 1.0 - 0.5 * ib if t_val >= 0.0 else 0.5 * ib


def _class_asts(src: str) -> dict[str, str]:
    tree = ast.parse(src)
    return {
        n.name: ast.dump(n, include_attributes=False)
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name in MODEL_CLASSES
    }


def _stats(vals: list[float]) -> tuple[float, float, float, float, float]:
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    margin = (3.28 - mean) * math.sqrt(n)
    t_val = (mean - 3.28) / (sd / math.sqrt(n))
    p_one = _student_t_cdf(t_val, n - 1)
    return mean, sd, margin, t_val, p_one


def _loo(vals: list[float]) -> tuple[int, int, float, float]:
    pass_m = 0
    pass_p = 0
    worst_m = float("inf")
    worst_p = 0.0
    for i in range(len(vals)):
        sub = vals[:i] + vals[i + 1 :]
        _, _, m, _, p = _stats(sub)
        if m >= 0.004:
            pass_m += 1
        if p < 0.01:
            pass_p += 1
        worst_m = min(worst_m, m)
        worst_p = max(worst_p, p)
    return pass_m, pass_p, worst_m, worst_p


def _pairwise(step: int, mean: float, n: int, ref_step: int, ref_mean: float, ref_n: int) -> float:
    return ((ref_mean - mean) + (ref_step - step) / 100.0 * 0.0045) / math.sqrt(1.0 / n + 1.0 / ref_n)


def main() -> None:
    script_text = SCRIPT.read_text()
    script_sha = hashlib.sha256(script_text.encode()).hexdigest()
    print(f"Trainer : {SCRIPT.name}")
    print(f"SHA-256 : {script_sha}")

    if OFFICIAL_BASELINE.exists():
        a_sub = _class_asts(script_text)
        a_ref = _class_asts(OFFICIAL_BASELINE.read_text())
        for cls in MODEL_CLASSES:
            assert a_sub[cls] == a_ref[cls], f"AST mismatch vs train_gpt_simple.py in {cls}"
        print(f"AST     : 7/7 model classes 100% AST-identical to {OFFICIAL_BASELINE.name}")

    logs = sorted(HERE.glob("H100_V9_seed*.txt"), key=lambda p: int(re.search(r"seed(\d+)", p.name).group(1)))
    assert len(logs) == 16, f"Expected 16 logs, found {len(logs)}"

    by_seed: dict[int, dict[int, float]] = {}
    for lp in logs:
        text = lp.read_text()
        parts = text.split(f"\n{SEP}\n")
        assert len(parts) == 3, f"Expected clean single run in {lp.name}"
        embedded = parts[0]
        emb_sha = hashlib.sha256(embedded.encode()).hexdigest()
        assert emb_sha == script_sha, f"Embedded script SHA mismatch in {lp.name}"
        seed = int(re.search(r"Using seed=(\d+)", parts[1]).group(1))
        step_map: dict[int, float] = {}
        for m in re.finditer(r"step:(\d+)/2589 val_loss:([0-9.]+) val_ema_loss:([0-9.]+)", parts[2]):
            step_map[int(m.group(1))] = float(m.group(3))
        by_seed[seed] = step_map

    seeds = sorted(by_seed)
    assert seeds == list(range(16)), f"Expected consecutive seeds 0..15, got {seeds}"
    print(f"Logs    : 16/16 consecutive seeds (0..15), 16/16 byte-for-byte SHA-256 match\n")

    print("=== Full Consecutive n = 16 (seeds 0..15) ===")
    print(f"{'Step':>6} | {'Mean EMA':>10} | {'SD':>8} | {'Margin M':>9} | {'p_one':>9} | {'<3.28':>5} | {'LOO M>=.004':>11} | {'LOO p<.01':>9} | {'Status'}")
    print("-" * 96)
    for st in GRID_STEPS:
        vals = [by_seed[s][st] for s in seeds]
        mean, sd, margin, _, p_one = _stats(vals)
        lt = sum(v < 3.28 for v in vals)
        lm, lp_cnt, wm, _ = _loo(vals)
        status = "PASS" if margin >= 0.004 else "fail"
        print(f"{st:>6} | {mean:>10.6f} | {sd:>8.5f} | {margin:>+9.6f} | {p_one:>9.6f} | {lt:>2}/16 | {lm:>2}/16 ({wm:+.4f}) | {lp_cnt:>2}/16     | {status}")

    print("\n=== Strictly Held-Out n = 13 (seeds 3..15, zero dev-seed overlap) ===")
    held_out = list(range(3, 16))
    for st in (2265, 2270, 2275):
        vals = [by_seed[s][st] for s in held_out]
        mean, sd, margin, _, p_one = _stats(vals)
        lm, lp_cnt, wm, _ = _loo(vals)
        status = "PASS" if margin >= 0.004 else "fail"
        print(f"step {st}: mean={mean:.6f} sd={sd:.5f} M={margin:+.6f} ({status}) p_one={p_one:.6f} LOO_M={lm}/13 (worst {wm:+.5f}) LOO_p={lp_cnt}/13")

    print("\n=== Official Pairwise Step-Adjusted Margin (0.0045/100 steps, bar >= 0.004) ===")
    for st in (2265, 2270, 2275):
        vals = [by_seed[s][st] for s in seeds]
        mean = sum(vals) / len(vals)
        row = " | ".join(
            f"{name.split(' (')[0]}={_pairwise(st, mean, 16, r_st, r_m, r_n):+.5f}"
            for name, r_st, r_m, r_n in REFS
        )
        print(f"step {st}: {row}")


if __name__ == "__main__":
    main()
