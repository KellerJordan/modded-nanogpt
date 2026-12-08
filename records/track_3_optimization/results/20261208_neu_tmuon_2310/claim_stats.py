"""Recompute every number this record claims, straight from the logfiles next to this script.

Standard library and a CPU only; no GPU, no torch. It checks that

  * each logfile embeds the submitted trainer byte for byte,
  * each logfile stops at the submitted stop step of the same 2589-step schedule,
  * the seed set is exactly 9300..9315 with no duplicates,
  * every run was made on 8 x H20 (world_size 8),

and then recomputes the headline statistic and the pairwise comparisons. Exits non-zero, with
the reason on stderr, if any part of the claim does not hold.

    python3 claim_stats.py
"""

import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "train_gpt_neu_tmuon_2310.py")
LOGS = os.path.join(HERE, "logs")

SEEDS = range(9300, 9316)
STOP_STEP = 2310
PREV_STEP = 2300          # the previous evaluation point, which must fail
THRESHOLD = 3.28
MIN_STAT = 0.004
SLOPE_PER_100 = 0.0045    # the README's reference loss-per-100-steps slope

# (label, published mean val_ema, n, steps)
PUBLISHED = [
    ("#46, accepted record", 3.278329, 8, 2690),
    ("#408, open", 3.27875, 16, 2425),
    ("#419, lowest open submission", 3.278346, 8, 2380),
]

STEP_LINE = re.compile(r"^step:(\d+)/2589 val_loss:([\d.]+) val_ema_loss:([\d.]+)", re.M)

fail = []


def check(cond, msg):
    if not cond:
        fail.append(msg)
    return cond


def main():
    trainer = open(TRAINER).read()
    means = {}

    for seed in SEEDS:
        path = os.path.join(LOGS, f"neu_tmuon_2310_s{seed}.txt")
        if not check(os.path.exists(path), f"missing logfile {os.path.basename(path)}"):
            continue
        text = open(path, errors="replace").read()

        # the trainer logs itself before the banner, so the log pins the code that produced it
        head = text.split("=" * 100, 1)[0]
        check(head.rstrip("\n") == trainer.rstrip("\n"),
              f"seed {seed}: embedded trainer differs from {os.path.basename(TRAINER)}")

        hw = re.search(r"^Running PyTorch .* on (.+) with world_size (\d+)$", text, re.M)
        check(hw is not None and "H20" in hw.group(1) and hw.group(2) == "8",
              f"seed {seed}: not an 8 x H20 run ({hw.group(0) if hw else 'no hardware line'})")

        curve = {int(s): (float(vr), float(ve)) for s, vr, ve in STEP_LINE.findall(text)}
        check(max(curve, default=-1) == STOP_STEP, f"seed {seed}: last validation is not at step {STOP_STEP}")
        for step in (STOP_STEP, PREV_STEP):
            if check(step in curve, f"seed {seed}: no validation at step {step}"):
                means.setdefault(step, []).append(curve[step][1])

    if fail:
        for f in fail:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1

    n = len(means[STOP_STEP])
    check(n == len(list(SEEDS)), f"expected {len(list(SEEDS))} runs, found {n}")

    print(f"{n} runs, seeds {min(SEEDS)}..{max(SEEDS)}, trainer pinned by every log\n")
    print(f"{'step':>6} {'mean val_ema':>13} {'std':>9} {'sem':>9} {'min':>9} "
          f"{'(3.28-mean)*sqrt(n)':>21}  pass")
    for step in (STOP_STEP, PREV_STEP):
        v = means[step]
        mean, sd = st.mean(v), st.stdev(v)
        stat = (THRESHOLD - mean) * math.sqrt(len(v))
        ok = stat >= MIN_STAT
        print(f"{step:>6} {mean:>13.6f} {sd:>9.5f} {sd / math.sqrt(len(v)):>9.5f} "
              f"{min(v):>9.5f} {stat:>21.5f}  {'yes' if ok else 'no'}")
        check(ok if step == STOP_STEP else not ok,
              f"step {step}: statistic {stat:.5f} {'below' if step == STOP_STEP else 'at or above'}"
              f" {MIN_STAT}")

    ours = st.mean(means[STOP_STEP])
    print(f"\npairwise against published results (README rule, {SLOPE_PER_100}/100 steps):")
    for label, mean, nref, steps in PUBLISHED:
        stat = ((mean - ours) + (steps - STOP_STEP) / 100 * SLOPE_PER_100) \
            / math.sqrt(1 / n + 1 / nref)
        print(f"  {label:<32} {steps} steps, {steps - STOP_STEP:>4} more than ours: {stat:.4f}")
        check(stat >= MIN_STAT, f"{label}: pairwise statistic {stat:.4f} below {MIN_STAT}")

    for f in fail:
        print(f"FAIL: {f}", file=sys.stderr)
    if not fail:
        print("\nevery claim in the README holds.")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
