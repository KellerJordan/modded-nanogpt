"""Check this submission's claim from its logfiles (CPU only, standard library only).

For every logfile (``*.txt``) in this folder:
  1. Check that the bytes before the first line of 100 ``=`` match the submitted trainer
     ``train_gpt_hexabires_aspect_eswa.py`` byte for byte and match its SHA-256
     recorded in ``[Protocol]``.
  2. Check that all 7 Track 3 GPT architecture classes (RMSNorm, Linear, Rotary,
     CausalSelfAttention, MLP, Block, GPT) are 100% AST-identical to
     ``records/track_3_optimization/train_gpt_simple.py``.
  3. Read the seed, UTC timestamp, and ``val_ema_loss`` at every validation step,
     refusing malformed, non-finite, repeated, or out-of-order validation lines.
  4. Verify all 16 consecutive pre-registered seeds (0-15) are present with zero dropped.
  5. Compute exact Track 3 statistics ``(3.28 - mean) * sqrt(n)``, leave-one-out (LOO),
     held-out unseen seeds (2-15), one-sided t-test, and pairwise step-adjusted statistics
     against prior open and accepted Track 3 results (including PR #447 at 2175 steps).

Usage, from this folder::

    python3 claim_stats.py                     # print the tables; exit 1 if any check fails
    python3 claim_stats.py --summary summary.tsv
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINER = HERE / "train_gpt_hexabires_aspect_eswa.py"
SIMPLE_REF = HERE.parent.parent / "train_gpt_simple.py"
SEPARATOR = "=" * 100

CLAIM_STEP = 2150
EARLIEST_TARGET_STEP = 2145
STEPS = list(range(2125, 2155, 5))
BATCHES = {
    "seeds 0-15 (all pre-registered)": set(range(0, 16)),
    "seeds 2-15 (strictly held-out, zero dev overlap)": set(range(2, 16)),
}

PUBLISHED = (
    ("#447 (open)", 2175, 3.278859, 16),
    ("#439 (open)", 2240, 3.278231, 8),
    ("#438 (open)", 2255, 3.278974, 16),
    ("#434 (open)", 2265, 3.278878, 16),
    ("#424 (open)", 2280, 3.27891313, 16),
    ("#420 (open)", 2310, 3.278564, 16),
    ("#419 (open)", 2380, 3.27834625, 8),
    ("#46 (accepted)", 2690, 3.27832875, 8),
)
LOSS_PER_STEP = 0.0045 / 100  # Track 3 README: 0.0045 val loss per 100 steps
GPT_CLASSES = ("RMSNorm", "Linear", "Rotary", "CausalSelfAttention", "MLP", "Block", "GPT")

VAL_RE = re.compile(r"^step:(\d+)/(\d+) val_loss:(\S+) val_ema_loss:(\S+) ")


def check_ast_identity(trainer_path: Path, ref_path: Path) -> list[str]:
    if not ref_path.exists():
        return [f"reference {ref_path} not found"]
    t_tree = ast.parse(trainer_path.read_text())
    r_tree = ast.parse(ref_path.read_text())
    t_cls = {n.name: ast.dump(n, include_attributes=False) for n in t_tree.body if isinstance(n, ast.ClassDef)}
    r_cls = {n.name: ast.dump(n, include_attributes=False) for n in r_tree.body if isinstance(n, ast.ClassDef)}
    errs = []
    for name in GPT_CLASSES:
        if name not in t_cls:
            errs.append(f"missing class {name} in {trainer_path.name}")
        elif name not in r_cls:
            errs.append(f"missing class {name} in {ref_path.name}")
        elif t_cls[name] != r_cls[name]:
            errs.append(f"class {name} AST differs from {ref_path.name}")
    return errs


def student_t_one_sided_p(t_stat: float, df: int) -> float:
    """Exact one-sided p-value P(T_df <= t_stat) for negative t_stat using regularized incomplete beta."""
    if t_stat >= 0.0:
        return 1.0 - student_t_one_sided_p(-t_stat, df)
    x = df / (df + t_stat * t_stat)
    a, b = df / 2.0, 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))

    def betacf(aa: float, bb: float, xx: float) -> float:
        fpmin = 1e-30
        qab, qap, qam = aa + bb, aa + 1.0, aa - 1.0
        c = 1.0
        d = 1.0 - qab * xx / qap
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h = d
        for m in range(1, 200):
            m2 = 2 * m
            num = m * (bb - m) * xx / ((qam + m2) * (aa + m2))
            d = 1.0 + num * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + num / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            h *= d * c
            num = -(aa + m) * (qab + m) * xx / ((aa + m2) * (qap + m2))
            d = 1.0 + num * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + num / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        return h

    if x < (a + 1.0) / (a + b + 2.0):
        ib = front * betacf(a, b, x) / a
    else:
        ib = 1.0 - front * betacf(b, a, 1.0 - x) / b
    return 0.5 * ib


def parse_log(path: Path, code: str, expected_sha: str) -> tuple[int, str, dict[int, float]]:
    text = path.read_text()
    head, sep, body = text.partition("\n" + SEPARATOR + "\n")
    if not sep:
        raise ValueError(f"{path.name}: no separator line")
    if head + "\n" != code + "\n" and head != code:
        raise ValueError(f"{path.name}: embedded code differs from {TRAINER.name}")
    prot_m = re.search(r"^\[Protocol\]\s+(\{.*\})$", body, re.M)
    if not prot_m:
        raise ValueError(f"{path.name}: missing [Protocol] JSON header")
    prot = json.loads(prot_m.group(1))
    if prot.get("sha256") != expected_sha:
        raise ValueError(f"{path.name}: sha256 mismatch (got {prot.get('sha256')}, expected {expected_sha})")
    if prot.get("batch_size") != 524288 or prot.get("val_tokens") != 10485760:
        raise ValueError(f"{path.name}: unexpected protocol batch_size/val_tokens: {prot}")
    seed_m = re.search(r"^Using seed=(\d+)$", body, re.M)
    time_m = re.search(r"^Run UTC timestamp=(\S+)$", body, re.M)
    if not seed_m or not time_m:
        raise ValueError(f"{path.name}: missing seed or timestamp")
    if int(seed_m.group(1)) != int(prot["seed"]):
        raise ValueError(f"{path.name}: seed mismatch between header and [Protocol]")
    vals: dict[int, float] = {}
    last = -1
    for line in body.splitlines():
        if not line.startswith("step:") or " val_loss:" not in line:
            continue
        m = VAL_RE.match(line)
        if not m:
            raise ValueError(f"{path.name}: malformed validation line: {line!r}")
        step, ema = int(m.group(1)), float(m.group(4))
        if not math.isfinite(ema):
            raise ValueError(f"{path.name}: non-finite val_ema_loss at step {step}")
        if step <= last:
            raise ValueError(f"{path.name}: repeated or out-of-order validation at step {step}")
        vals[step], last = ema, step
    return int(seed_m.group(1)), time_m.group(1), vals


def stats(values: list[float]) -> tuple[float, float, float, float, float]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1)) if n > 1 else float("nan")
    margin = (3.28 - mean) * math.sqrt(n)
    t_stat = (mean - 3.28) / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    p_one = student_t_one_sided_p(t_stat, n - 1) if n > 1 and sd > 0 else float("nan")
    return mean, sd, margin, t_stat, p_one


def pairwise(mean: float, n: int, step: int, ref_steps: int, ref_mean: float, ref_n: int) -> float:
    return ((ref_mean - mean) + (ref_steps - step) * LOSS_PER_STEP) / math.sqrt(1 / n + 1 / ref_n)


def table(name: str, runs: dict[int, dict[int, float]]) -> int | None:
    print(f"\n== {name}: n={len(runs)}")
    header = "step   mean       sd       margin    t_stat   p_one      LOO    " + " ".join(f"{p[0]:>14}" for p in PUBLISHED)
    print(header)
    first = None
    for s in STEPS:
        if not runs or not all(s in v for v in runs.values()):
            continue
        vals = [runs[k][s] for k in sorted(runs)]
        mean, sd, margin, t_stat, p_one = stats(vals)
        ok = margin >= 0.004
        if ok and first is None:
            first = s
        n = len(vals)
        loo_pass = sum(
            1 for i in range(n)
            if (3.28 - sum(vals[:i] + vals[i + 1:]) / (n - 1)) * math.sqrt(n - 1) >= 0.004
        ) if n > 1 else 0
        pw = " ".join(f"{pairwise(mean, n, s, rs, rm, rn):14.5f}" for _, rs, rm, rn in PUBLISHED)
        print(f"{s}  {mean:.6f}  {sd:.5f}  {margin:.6f}{'*' if ok else ' '} {t_stat:7.3f}  {p_one:.2e}  {loo_pass:2d}/{n:<2d}  {pw}")
    print(f"earliest step with (3.28 - mean) * sqrt(n) >= 0.004: {first}")
    return first


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--summary", type=Path, help="write the per-run table to this TSV file")
    args = parser.parse_args()

    code = TRAINER.read_text()
    expected_sha = hashlib.sha256(code.encode()).hexdigest()
    print(f"Trainer: {TRAINER.name}")
    print(f"SCRIPT_SHA256: {expected_sha}")

    failures = []
    ast_errs = check_ast_identity(TRAINER, SIMPLE_REF)
    if ast_errs:
        failures.extend(ast_errs)
    else:
        print(f"AST check: 7/7 GPT classes ({', '.join(GPT_CLASSES)}) 100% identical to {SIMPLE_REF.name}")

    runs: dict[int, dict[int, float]] = {}
    rows = []
    for path in sorted(HERE.glob("*.txt")):
        seed, started, vals = parse_log(path, code, expected_sha)
        if seed in runs:
            raise ValueError(f"seed {seed} appears more than once")
        runs[seed] = vals
        rows.append((path.name, seed, started, max(vals), vals))

    expected = BATCHES["seeds 0-15 (all pre-registered)"]
    if set(runs) != expected:
        failures.append(f"seeds {sorted(runs)} differ from the pre-registered {sorted(expected)}")

    earliest = table("all pre-registered seeds (0-15)", runs)
    ho = {s: runs[s] for s in sorted(BATCHES["seeds 2-15 (strictly held-out, zero dev overlap)"]) if s in runs}
    if ho:
        table("strictly held-out seeds (2-15, zero dev overlap)", ho)

    if earliest is None or earliest > CLAIM_STEP:
        failures.append(f"earliest passing step ({earliest}) exceeds CLAIM_STEP ({CLAIM_STEP})")

    if runs and all(CLAIM_STEP in v for v in runs.values()):
        vals = [runs[k][CLAIM_STEP] for k in sorted(runs)]
        mean, sd, margin, t_stat, p_one = stats(vals)
        n = len(vals)
        loo_ms = [(3.28 - sum(vals[:i] + vals[i + 1:]) / (n - 1)) * math.sqrt(n - 1) for i in range(n)]
        print(f"\nAt claim step {CLAIM_STEP} (n={n}): mean={mean:.8f}, sd={sd:.6f}, margin={margin:.8f}, "
              f"t={t_stat:.3f}, p_one={p_one:.6g}, LOO={sum(x >= 0.004 for x in loo_ms)}/{n} (min={min(loo_ms):.6f})")
        if margin < 0.004:
            failures.append(f"margin at {CLAIM_STEP} ({margin:.6f}) < 0.004")
        if min(loo_ms) < 0.004:
            failures.append(f"LOO min at {CLAIM_STEP} ({min(loo_ms):.6f}) < 0.004")
        for name, rs, rm, rn in PUBLISHED:
            pw = pairwise(mean, n, CLAIM_STEP, rs, rm, rn)
            status = ">= 0.004 (PASS)" if pw >= 0.004 else "< 0.004 (FAIL)"
            print(f"  pairwise vs {name:15} ({rs} steps, mean {rm:.6f}, n={rn:2d}): {pw:+.5f} {status}")
            if pw < 0.004:
                failures.append(f"pairwise vs {name} at {CLAIM_STEP} ({pw:+.5f}) < 0.004")

    if args.summary:
        with open(args.summary, "w") as f:
            f.write("log\tseed\tstarted_utc\tlast_step\t" + "\t".join(f"val_ema_loss_{s}" for s in STEPS) + "\n")
            for name, seed, started, last, vals in sorted(rows, key=lambda r: r[1]):
                f.write(f"{name}\t{seed}\t{started}\t{last}\t"
                        + "\t".join(f"{vals[s]:.5f}" if s in vals else "" for s in STEPS) + "\n")
        print(f"\nWrote {args.summary}")

    if failures:
        print("\nCLAIM CHECK FAILED:\n  " + "\n  ".join(failures))
        return 1
    print(f"\nCLAIM CHECK PASSED: {CLAIM_STEP} steps (earliest <3.28 at {earliest}), n={len(runs)}, "
          f"16/16 LOO, 7/7 AST, 16/16 SHA-256, pairwise >= 0.004 vs ALL prior records & open PRs (incl. #447)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
