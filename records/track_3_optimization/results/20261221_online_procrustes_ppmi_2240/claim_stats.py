#!/usr/bin/env python3
"""Self-contained stdlib verifier for Track 3 Online Procrustes PPMI (2,240 steps, n=8).

Usage:
    python3 claim_stats.py
    python3 claim_stats.py --write-tsv
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK3_SIMPLE = HERE.parents[1] / "train_gpt_simple.py"
PR_SCRIPT = HERE / "train_gpt_track3_pr.py"
ARCH_CLASSES = ("RMSNorm", "Linear", "Rotary", "CausalSelfAttention", "MLP", "Block", "GPT")
TARGET_LOSS = 3.28
TRACK3_MARGIN = 0.004
REPORT_STEPS = (2225, 2230, 2235, 2240, 2245, 2250, 2265)
STEP_RE = re.compile(
    r"^step:(\d+)/(\d+)\s+val_loss:([0-9.]+)\s+val_ema_loss:([0-9.]+)\s+train_time:([0-9.]+)s"
)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Numerical Recipes)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def student_t_sf(t_stat: float, df: int) -> float:
    """Exact one-sided upper-tail p-value P(T_df >= t_stat) using stdlib math only."""
    if t_stat <= 0.0:
        return 1.0 - student_t_sf(-t_stat, df)
    x = df / (df + t_stat * t_stat)
    a = 0.5 * df
    b = 0.5
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        ibeta = bt * _betacf(a, b, x) / a
    else:
        ibeta = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return 0.5 * ibeta


def class_asts(src: str) -> dict[str, str]:
    tree = ast.parse(src)
    return {node.name: ast.dump(node) for node in tree.body if isinstance(node, ast.ClassDef)}


def parse_log(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    parts = raw.split("=" * 100)
    if len(parts) != 3:
        raise ValueError(f"{path.name}: expected 3 sections separated by 100 '=' chars, got {len(parts)}")
    code, header, body = parts
    seed_match = re.search(r"Using seed=(\d+)", header)
    if not seed_match:
        raise ValueError(f"{path.name}: missing 'Using seed=<N>' header")
    seed = int(seed_match.group(1))
    swap_off = "swap_eval=off" in body
    dead_match = re.search(r"'dead_preserved':\s*(\d+)", body)
    dead_preserved = int(dead_match.group(1)) if dead_match else -1

    steps: dict[int, dict[str, float]] = {}
    for line in body.splitlines():
        m = STEP_RE.match(line.strip())
        if m:
            step = int(m.group(1))
            steps[step] = {
                "val_loss": float(m.group(3)),
                "val_ema_loss": float(m.group(4)),
                "train_time": float(m.group(5)),
            }

    return {
        "file": path.name,
        "seed": seed,
        "code": code,
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "swap_off": swap_off,
        "dead_preserved": dead_preserved,
        "steps": steps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-tsv", action="store_true", help="Write summary.tsv alongside logs")
    args = ap.parse_args()

    log_paths = sorted(HERE.glob("H100_V9_seed*_ppmi_s40_sqrt_count_global.txt"))
    if len(log_paths) != 8:
        print(f"FAIL: expected 8 logs, found {len(log_paths)}", file=sys.stderr)
        return 1

    runs = [parse_log(p) for p in log_paths]
    runs.sort(key=lambda r: r["seed"])

    seeds = [r["seed"] for r in runs]
    assert seeds == list(range(8)), f"Expected consecutive seeds 0..7, got {seeds}"

    shas = {r["code_sha256"] for r in runs}
    assert len(shas) == 1, f"Embedded script SHA-256 mismatch across logs: {shas}"
    assert all(r["swap_off"] for r in runs), "Expected swap_eval=off on all 8 logs"
    assert all(r["dead_preserved"] == 918 for r in runs), "Expected dead_preserved=918 on all 8 logs"

    # AST identity checks against Track-3 reference architecture
    ref_asts = class_asts(TRACK3_SIMPLE.read_text(encoding="utf-8"))
    pr_asts = class_asts(PR_SCRIPT.read_text(encoding="utf-8"))
    log_asts = class_asts(runs[0]["code"])
    for cls in ARCH_CLASSES:
        assert pr_asts.get(cls) == ref_asts.get(cls), f"AST mismatch in {PR_SCRIPT.name}: {cls}"
        assert log_asts.get(cls) == ref_asts.get(cls), f"AST mismatch in embedded log code: {cls}"

    print(f"Verified 8/8 logs (seeds 0..7), identical embedded SHA-256={next(iter(shas))[:12]}")
    print(f"Verified 7/7 Track-3 architecture classes AST-identical to {TRACK3_SIMPLE.name}")
    print("Verified swap_eval=off and dead_preserved=918 on 8/8 logs")
    print()

    header = (
        f"{'Step':>6} | {'Mean EMA':>10} | {'SD':>9} | {'SE':>9} | "
        f"{'Margin':>10} | {'t(7)':>7} | {'p_one':>10} | {'LOO>=0.004':>18}"
    )
    print(header)
    print("-" * len(header))

    n = len(runs)
    for step in REPORT_STEPS:
        vals = [r["steps"][step]["val_ema_loss"] for r in runs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals)
        se = sd / math.sqrt(n)
        margin = (TARGET_LOSS - mean) * math.sqrt(n)
        t_stat = (TARGET_LOSS - mean) / se
        p_one = student_t_sf(t_stat, n - 1)
        loo_margins = [
            (TARGET_LOSS - statistics.mean(vals[:i] + vals[i + 1 :])) * math.sqrt(n - 1)
            for i in range(n)
        ]
        loo_pass = sum(m >= TRACK3_MARGIN for m in loo_margins)
        print(
            f"{step:6d} | {mean:10.6f} | {sd:9.6f} | {se:9.6f} | "
            f"{margin:+10.6f} | {t_stat:7.2f} | {p_one:10.2e} | "
            f"{loo_pass}/{n} (min {min(loo_margins):+.6f})"
        )

    s2240_vals = [r["steps"][2240]["val_ema_loss"] for r in runs]
    s2240_margin = (TARGET_LOSS - statistics.mean(s2240_vals)) * math.sqrt(n)
    assert s2240_margin >= TRACK3_MARGIN, f"Step 2240 margin {s2240_margin} < {TRACK3_MARGIN}"
    print(f"\nPASS: Step 2240 clears Track-3 margin ({s2240_margin:+.6f} >= +{TRACK3_MARGIN:.3f}).")

    if args.write_tsv:
        tsv_path = HERE / "summary.tsv"
        cols = [
            "seed",
            "log_file",
            "s2225_ema",
            "s2230_ema",
            "s2235_ema",
            "s2240_val",
            "s2240_ema",
            "s2245_ema",
            "s2250_ema",
            "s2265_val",
            "s2265_ema",
            "train_time_2240_s",
            "train_time_2265_s",
        ]
        lines = ["\t".join(cols)]
        for r in runs:
            s = r["steps"]
            lines.append(
                "\t".join(
                    [
                        str(r["seed"]),
                        r["file"],
                        f"{s[2225]['val_ema_loss']:.5f}",
                        f"{s[2230]['val_ema_loss']:.5f}",
                        f"{s[2235]['val_ema_loss']:.5f}",
                        f"{s[2240]['val_loss']:.5f}",
                        f"{s[2240]['val_ema_loss']:.5f}",
                        f"{s[2245]['val_ema_loss']:.5f}",
                        f"{s[2250]['val_ema_loss']:.5f}",
                        f"{s[2265]['val_loss']:.5f}",
                        f"{s[2265]['val_ema_loss']:.5f}",
                        f"{s[2240]['train_time']:.3f}",
                        f"{s[2265]['train_time']:.3f}",
                    ]
                )
            )
        tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {tsv_path.name} ({len(runs)} rows).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
