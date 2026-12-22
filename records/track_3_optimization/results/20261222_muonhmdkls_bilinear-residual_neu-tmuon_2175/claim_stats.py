"""Verify embedded source, protocol uniformity, and Track 3 statistics (CPU, stdlib only).

For every logfile (``logs/xkfac_ppmi_2210_s*.txt``) in this directory, this script verifies that:
  1. The bytes before the first 100-``=`` separator match ``train_gpt_xkfac_ppmi_2210.py`` byte for byte.
  2. ``[Protocol]`` SHA-256, ``world_size`` (1), ``mbs`` (64), ``batch_size`` (524,288), ``val_tokens``,
     ``[Hyperparameters]``, and the PyTorch/CUDA runtime banner are identical across all runs.
  3. The seed set is the exact consecutive pre-registered ``0..15`` (``n = 16``) with no duplicates or gaps,
     every validation line is finite and strictly increasing in step, and ``[ONLINE_PPMI_SWAP step=40]`` succeeded.

It then prints the ``n = 16`` mean, standard deviation, one-sided ``t``-statistic, one-sided ``p``-value,
leave-one-out pass count, Track 3 margin ``(3.28 - mean) * sqrt(16)`` across ``2140..2210``, and pairwise
step-adjusted margins against published and open Track 3 results. Exits 1 on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINER = HERE / "train_gpt_xkfac_ppmi_2210.py"
LOGS_DIR = HERE / "logs"
SEPARATOR = "=" * 100

EXPECTED_SEEDS = set(range(0, 16))
VERIFY_STEP = 2175
STOP_STEP = 2210
STEPS = list(range(2140, STOP_STEP + 5, 5))
TARGET = 3.28
MIN_MARGIN = 0.004
LOSS_PER_STEP = 0.0045 / 100.0

PUBLISHED = (
    ("#439 (open)", 2240, 3.27823100, 8),
    ("#438 (open)", 2255, 3.27897400, 16),
    ("#434 (open)", 2265, 3.27887800, 16),
    ("#429 (open)", 2275, 3.27885600, 16),
    ("#424 (open)", 2280, 3.27891313, 16),
    ("#425 (open)", 2300, 3.27774918, 4),
    ("#420 (open)", 2310, 3.27856375, 16),
    ("#46 (accepted)", 2690, 3.27832875, 8),
)

VAL_RE = re.compile(r"^step:(\d+)/(\d+) val_loss:([0-9.]+) val_ema_loss:([0-9.]+) train_time:([0-9.]+)s ")
PPMI_RE = re.compile(r"^\[ONLINE_PPMI_SWAP step=40\] ")


def student_t_cdf(t_val: float, df: int) -> float:
    if t_val >= 0.0:
        return 1.0 - student_t_cdf(-t_val, df)
    c = math.exp(math.lgamma((df + 1) / 2.0) - 0.5 * math.log(df * math.pi) - math.lgamma(df / 2.0))
    n_grid = 4000
    h = 1.0 / n_grid
    acc = 0.0
    for i in range(1, n_grid):
        u = i * h
        x = t_val - (1.0 - u) / u
        f = c * ((1.0 + (x * x) / df) ** (-(df + 1) / 2.0)) / (u * u)
        acc += f * (4.0 if i % 2 == 1 else 2.0)
    acc += c * ((1.0 + (t_val * t_val) / df) ** (-(df + 1) / 2.0))
    return acc * h / 3.0


def parse_log(path: Path, ref_code: str, ref_sha: str) -> dict:
    text = path.read_text(encoding="utf-8")

    head, sep, rest = text.partition("\n" + SEPARATOR + "\n")
    if not sep:
        raise ValueError(f"{path.name}: missing opening separator")
    if head.rstrip("\n") != ref_code.rstrip("\n"):
        raise ValueError(f"{path.name}: embedded source differs from {TRAINER.name}")

    banner, sep2, body = rest.partition("\n" + SEPARATOR + "\n")
    if not sep2:
        raise ValueError(f"{path.name}: missing closing banner separator")

    env_m = re.search(r"^Running (PyTorch \S+ compiled for CUDA \S+ with world_size (\d+))$", banner, re.M)
    time_m = re.search(r"^Run UTC timestamp=(\S+)$", banner, re.M)
    seed_m = re.search(r"^Using seed=(\d+)$", banner, re.M)
    prot_m = re.search(r"^\[Protocol\] (\{.+\})$", banner, re.M)
    hpar_m = re.search(r"^\[Hyperparameters\] (\{.+\})$", banner, re.M)
    if not (env_m and time_m and seed_m and prot_m and hpar_m):
        raise ValueError(f"{path.name}: incomplete banner metadata")

    seed = int(seed_m.group(1))
    wsize = int(env_m.group(2))
    protocol = json.loads(prot_m.group(1))
    hparams = json.loads(hpar_m.group(1))
    if wsize != 1 or protocol.get("world_size") != 1:
        raise ValueError(f"{path.name}: expected 1 GPU per run (world_size=1), got {wsize}")
    if protocol.get("sha256") != ref_sha:
        raise ValueError(f"{path.name}: protocol sha256 mismatch")
    if protocol.get("seed") != seed:
        raise ValueError(f"{path.name}: protocol seed mismatch")

    ema_vals: dict[int, float] = {}
    raw_vals: dict[int, float] = {}
    train_s: dict[int, float] = {}
    saw_ppmi = False
    last = -1
    for line in body.splitlines():
        if not line.strip():
            continue
        if PPMI_RE.match(line):
            saw_ppmi = True
            continue
        m = VAL_RE.match(line)
        if not m:
            raise ValueError(f"{path.name}: unexpected or malformed line: {line!r}")
        step = int(m.group(1))
        raw_v, ema_v, tr_s = float(m.group(3)), float(m.group(4)), float(m.group(5))
        if not (math.isfinite(raw_v) and math.isfinite(ema_v)):
            raise ValueError(f"{path.name}: non-finite loss at step {step}")
        if step <= last:
            raise ValueError(f"{path.name}: repeated or out-of-order step {step}")
        raw_vals[step], ema_vals[step], train_s[step], last = raw_v, ema_v, tr_s, step

    if not saw_ppmi:
        raise ValueError(f"{path.name}: missing [ONLINE_PPMI_SWAP step=40] record")

    return {
        "name": f"logs/{path.name}",
        "seed": seed,
        "env": env_m.group(1),
        "started_utc": time_m.group(1),
        "protocol_invariant": {k: v for k, v in protocol.items() if k != "seed"},
        "hparams": hparams,
        "ema": ema_vals,
        "raw": raw_vals,
        "train_s": train_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--step", type=int, default=VERIFY_STEP)
    args = ap.parse_args()

    ref_code = TRAINER.read_text(encoding="utf-8")
    ref_sha = hashlib.sha256(ref_code.encode("utf-8")).hexdigest()

    paths = sorted(LOGS_DIR.glob("xkfac_ppmi_2210_s*.txt"))
    if not paths:
        raise FileNotFoundError(f"no logs found in {LOGS_DIR}")
    runs = sorted((parse_log(p, ref_code, ref_sha) for p in paths), key=lambda r: r["seed"])
    seeds = [r["seed"] for r in runs]
    if not args.partial and set(seeds) != EXPECTED_SEEDS:
        raise ValueError(f"expected seeds 0..15, got {seeds}")
    for r in runs[1:]:
        if r["env"] != runs[0]["env"] or r["protocol_invariant"] != runs[0]["protocol_invariant"] or r["hparams"] != runs[0]["hparams"]:
            raise ValueError(f"protocol/env mismatch in seed {r['seed']}")

    n = len(runs)
    print(f"Verified {n} single-GPU logs | SHA-256: {ref_sha} | Env: {runs[0]['env']}")
    print("step\tn\tmean_ema\tmean_raw\tsd\tsem\tmargin_M\tt_stat\tp_one\tloo_pass\ttrain_min\tpass")
    for st in STEPS:
        if not all(st in r["ema"] for r in runs):
            continue
        vals = [r["ema"][st] for r in runs]
        raws = [r["raw"][st] for r in runs]
        trns = [r["train_s"][st] / 60.0 for r in runs]
        mv, rv = statistics.mean(vals), statistics.mean(raws)
        sdv = statistics.stdev(vals) if n > 1 else 0.0
        sem = sdv / math.sqrt(n) if n > 0 else 0.0
        marg = (TARGET - mv) * math.sqrt(n)
        tv = (mv - TARGET) / sem if sem > 0 else 0.0
        pv = student_t_cdf(tv, n - 1) if n > 1 else 1.0
        loo = sum(1 for i in range(n) if (TARGET - statistics.mean(vals[:i] + vals[i + 1:])) * math.sqrt(n - 1) >= MIN_MARGIN) if n > 1 else 0
        ok = (marg >= MIN_MARGIN) and (pv < 0.01)
        mark = f" <-- @{args.step}" if st == args.step else ""
        print(f"{st}\t{n}\t{mv:.6f}\t{rv:.6f}\t{sdv:.6f}\t{sem:.6f}\t{marg:+.6f}\t{tv:+.3f}\t{pv:.6f}\t{loo}/{n}\t{statistics.mean(trns):.2f}\t{'yes' if ok else 'no'}{mark}")

    if all(args.step in r["ema"] for r in runs):
        mv_claim = statistics.mean(r["ema"][args.step] for r in runs)
        print(f"\nPairwise step-adjusted comparison at step {args.step}:")
        for label, ref_step, ref_mean, ref_n in PUBLISHED:
            d_step = args.step - ref_step
            pw = ((ref_mean - mv_claim) + LOSS_PER_STEP * (ref_step - args.step)) / math.sqrt(1.0 / n + 1.0 / ref_n)
            print(f"  vs {label:16s} (step={ref_step}, mean={ref_mean:.6f}, n={ref_n:2d}): step_delta={d_step:+4d}  pairwise={pw:+.5f}")

    if args.summary is not None and all(args.step in r["ema"] and STOP_STEP in r["ema"] for r in runs):
        lines = [f"seed\tlog_file\ts2170_ema\ts{args.step}_raw\ts{args.step}_ema\ts2180_ema\ts2190_ema\ts2200_ema\ts2210_ema\ttrain_time_{args.step}_s"]
        for r in runs:
            e, rw, ts = r["ema"], r["raw"], r["train_s"]
            lines.append(
                f"{r['seed']}\t{r['name']}\t{e[2170]:.8f}\t{rw[args.step]:.8f}\t{e[args.step]:.8f}\t"
                f"{e[2180]:.8f}\t{e[2190]:.8f}\t{e[2200]:.8f}\t{e[2210]:.8f}\t{ts[args.step]:.3f}"
            )
        args.summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not args.partial:
        m_claim = (TARGET - statistics.mean(r["ema"][args.step] for r in runs)) * math.sqrt(n)
        if m_claim < MIN_MARGIN:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
