"""Verify embedded source integrity and recompute Track 3 statistics from raw logs."""
import hashlib
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "train_gpt_rownorm_embeig_kfac_eigh_2300.py"
SEEDS = (1, 2, 3, 4)
TARGET = 3.28
LIMIT = 0.004
SLOPE = 0.000045
ROW = re.compile(r"step:(\d+)/(\d+)\s+val_loss:([0-9.]+)\s+val_ema_loss:([0-9.]+)")


def main():
    ref_code = SCRIPT.read_text(encoding="utf-8")
    ref_sha = hashlib.sha256(ref_code.encode()).hexdigest()
    print(f"Trainer SHA-256: {ref_sha}")

    per_step = {2250: [], 2275: [], 2300: []}
    raw_2300 = []
    for seed in SEEDS:
        path = HERE / f"H100_seed{seed}.txt"
        text = path.read_text(encoding="utf-8")
        sep = "\n" + "=" * 100 + "\n"
        assert sep in text, f"{path.name}: missing source separator"
        embedded, body = text.split(sep, 1)
        assert embedded.rstrip("\n") == ref_code.rstrip("\n"), f"{path.name}: embedded source mismatch"
        assert f"seed={seed} stop_step=2300" in body, f"{path.name}: seed/stop_step header mismatch"
        assert f'"sha256": "{ref_sha}"' in body, f"{path.name}: protocol sha256 mismatch"
        parsed = {int(m.group(1)): (float(m.group(3)), float(m.group(4))) for m in ROW.finditer(body)}
        for st in per_step:
            per_step[st].append(parsed[st][1])
        raw_2300.append(parsed[2300][0])
        print(f"  seed={seed}: step2275_ema={parsed[2275][1]:.8f}  step2300_raw={parsed[2300][0]:.8f}  step2300_ema={parsed[2300][1]:.8f}  [source OK]")

    n = len(SEEDS)
    print("\nStep summary (n=4 consecutive independent seeds 1..4):")
    for st in (2250, 2275, 2300):
        vals = per_step[st]
        mean = sum(vals) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1))
        margin = (TARGET - mean) * math.sqrt(n)
        status = "PASS" if margin >= LIMIT else "fail"
        print(f"  step {st}: mean={mean:.8f}  sd={sd:.6f}  margin={margin:.8f}  (req {LIMIT:.6f}) -> {status}")

    mean2300 = sum(per_step[2300]) / n
    sd2300 = math.sqrt(sum((x - mean2300) ** 2 for x in per_step[2300]) / (n - 1))
    t_stat = (mean2300 - TARGET) / (sd2300 / math.sqrt(n))
    print(f"\nStep 2300 raw mean: {sum(raw_2300)/n:.8f}")
    print(f"Step 2300 one-sided t (df={n-1}): t = {t_stat:.4f}")

    # Pairwise checks against accepted Record #46 and open PRs
    refs = [
        ("Record #46 (accepted, 2690, n=8)", 2690, 3.27833, 8),
        ("PR #419 (open, 2380, n=8)", 2380, 3.27835, 8),
        ("PR #420 (open, 2310, n=16)", 2310, 3.27856375, 16),
    ]
    print("\nPairwise step-adjusted margins at step 2300 (0.0045 / 100 steps, threshold 0.004):")
    for name, r_step, r_mean, r_n in refs:
        saved = r_step - 2300
        pw = ((r_mean - mean2300) + saved * SLOPE) / math.sqrt(1.0 / n + 1.0 / r_n)
        print(f"  vs {name}: saved={saved} steps, pairwise={pw:.6f} ({'PASS' if pw >= LIMIT else 'below 0.004'})")


if __name__ == "__main__":
    main()
