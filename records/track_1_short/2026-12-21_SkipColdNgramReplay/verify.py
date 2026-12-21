"""Verify the #435 paired runs and recompute statistics. Python 3.10+, stdlib only.

Run python verify.py from any directory. This never executes code from the logs.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
# Byte count and SHA-256 of read_source() plus the newline written by print0.
# Both trees use the same offline FA3 loader on top of dd61f53.
SOURCE = {
    "base": (922078, "a46eb02dbbf2768d8ed61615b04e67d65d3665868a315f20864d62a705427532"),
    "replay": (922320, "bb6c85878071e4a58dd119affac9636b63f81d9497e1c16f65a7def8b1281b02"),
}
PLAN = {
    "v7": [("before", "base", 612, 2), ("candidate", "replay", 612, 4), ("after", "base", 614, 2)],
    "v9": [("before", "replay", 620, 2), ("middle", "base", 620, 4), ("after", "replay", 622, 2)],
    "v12": [("a1", "base", 650, 8), ("b1", "replay", 650, 8),
            ("b2", "replay", 658, 8), ("a2", "base", 658, 8)],
}
RESET = "CUDA graphs sealed: 24 step, 4 optimizer, 5 fp8 refresh; addresses unchanged across the reset"
KERNELS = ("[kernels] dense G3 (Gluon fused linear-relu-square) True, G3 forward ping-pong 1, "
           "grouped MoE G3 True, CPLM LUT cross-entropy True")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def manifest():
    checked = set()
    sums = ROOT / "SHA256SUMS"
    for line in sums.read_text().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        check(m, f"Malformed SHA256SUMS entry: {line!r}")
        path = ROOT / m[2]
        check(not Path(m[2]).is_absolute() and path.resolve() == path and path.is_relative_to(ROOT)
              and path != sums and path not in checked, f"Unsafe or duplicate path: {path}")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == m[1], f"Hash mismatch: {path}")
        checked.add(path)
    files = {f for f in ROOT.rglob("*") if f.is_file() and f != sums
             and "__pycache__" not in f.parts and not f.name.startswith(".")}
    check(checked == files, "Missing or unexpected files in SHA256SUMS")
    return checked


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def verify_block(study, block, arm, first, count, checked, uuids, datasets):
    folder = ROOT / "records" / study / block
    logs = list(folder.glob("*.txt"))
    check(len(logs) == 1 and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", logs[0].stem)
          and logs[0].stem not in uuids, f"Expected one unique UUID log: {folder}")
    uuids.add(logs[0].stem)
    seeds = range(first, first + count)
    files = [folder / f"{arm}_s{s}.json" for s in seeds]
    check(set(logs + files) <= checked and set(files) == set(folder.glob("*.json")),
          f"Unchecked, missing or extra records: {folder}")
    raw = logs[0].read_bytes()
    size, digest = SOURCE[arm]
    check(hashlib.sha256(raw[:size]).hexdigest() == digest, f"Embedded {arm} source mismatch: {folder}")
    tail = raw[size:].decode()
    check(tail.startswith("=" * 100 + "\nRunning Python "), f"Invalid source boundary: {folder}")
    config = f"[config] steps 1455 scheduled + 24 growth + 20 extension = 1499; seed {first}; train files "
    lines = [s for s in tail.splitlines() if s.startswith(("[config] steps", "[kernels]", "SCREEN_",
             "CUDA graphs sealed:")) or (s.startswith("step:") and "val_loss:" in s)]
    check(len(lines) == 2 + 3 * count and lines[0].startswith(config) and lines[1] == KERNELS,
          f"Wrong configuration or trial count: {folder}")
    data = lines[0].removeprefix(config)
    datasets.add(data)
    check(data.endswith("/fineweb10B/fineweb_train_*.bin") and len(datasets) == 1,
          f"Wrong or inconsistent training data path: {folder}")
    series = "pr435_balance" if study == "v12" else "pr435_replay"
    for i, (seed, path) in enumerate(zip(seeds, files)):
        start, reset, val = lines[2 + 3*i:5 + 3*i]
        env = dict(name=path.stem, seed=seed, gains=[0.25, 1])
        check(start.startswith("SCREEN_BEGIN ") and reset == RESET
              and same(json.loads(start.removeprefix("SCREEN_BEGIN "), object_pairs_hook=unique), env),
              f"Wrong order, settings or reset: {path}")
        row = json.loads(path.read_text(), object_pairs_hook=unique)
        ms, nll = row["ms"], row["nll"]
        expected = dict(label=path.stem, series=series, source=arm, env=env, steps=1499,
                        seed=seed, tokens=411566080, nll=nll, ms=ms)
        check(type(ms) is int and ms > 0 and type(nll) is float and 0 < nll < math.inf
              and same(row, expected), f"Invalid result: {path}")
        prefix = f"step:1499/1499 val_loss:{nll:.7f} train_time:{ms}ms step_avg:"
        avg = re.fullmatch(re.escape(prefix) + r"(\d+\.\d{2})ms", val)
        # The trainer rounds elapsed time and the average independently.
        check(avg and abs(float(avg[1]) - ms / 1499) < 0.00534, f"Validation mismatch: {path}")
        yield row


def nll_p(values):
    """One-sample Student t test for mean NLL < 3.28. Null is equality at the boundary."""
    sd = stdev(values)
    if sd == 0:
        return None
    df = len(values) - 1
    t = (mean(values) - 3.28) * math.sqrt(len(values)) / sd
    # Substitute x = sqrt(df) * cot(theta) in the smaller tail. Simpson quadrature
    # on [0, atan2(sqrt(df), |t|)] avoids subtracting a small p-value from 1.
    n = 4096
    h = math.atan2(math.sqrt(df), abs(t)) / n
    area = h / 3 * math.fsum((1 if i in (0, n) else 2 if i % 2 == 0 else 4)
                              * math.sin(i * h) ** (df - 1) for i in range(n + 1))
    p = area * math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    return p if t < 0 else 1 - p


def summary(rows, seeds):
    n = len(seeds)
    saved = [rows["base", s]["ms"] - rows["replay", s]["ms"] for s in seeds]
    # Two-sided paired t interval, t(.975, n - 1). Descriptive only: adjacent
    # trials share a process, and block-order drift may affect their timings.
    half = {4: 3.1824463053, 8: 2.3646242516, 16: 2.1314495456}[n] * stdev(saved) / math.sqrt(n)
    center = mean(saved)
    result = dict(pairs=n, wins=sum(x > 0 for x in saved), mean_saved_ms=center,
                  paired_ci95_ms=[center - half, center + half])
    for arm in SOURCE:
        nll = [rows[arm, s]["nll"] for s in seeds]
        result[arm] = dict(mean_ms=mean(rows[arm, s]["ms"] for s in seeds),
                           mean_nll=mean(nll), nll_sd=stdev(nll), p_less_3_28=nll_p(nll))
    return result


def main():
    checked, uuids, report = manifest(), set(), {}
    records = ROOT / "records"
    with (ROOT / "pairs.csv").open(newline="") as f:
        pairs = list(csv.DictReader(f))
    check(len(pairs) == 24, "Missing or extra rows in pairs.csv")
    diag = json.loads((ROOT / "diagnostics.json").read_text(), object_pairs_hook=unique)
    proof = diag["proof"]
    check(diag["diagnostic_only"] and proof["passed"] and proof["final_table_equal"]
          and proof["ranks"] == 8 and proof["steps"] == 1499 and proof["mismatches"] == 0
          and proof["merge_per_rank"] == proof["prefetch_per_rank"] == 458, "Shadow report")
    check({p.name for p in records.iterdir() if p.is_dir()} == set(PLAN), "Unexpected study inventory")
    for study, plan in PLAN.items():
        check({p.name for p in (records / study).iterdir() if p.is_dir()} == {b[0] for b in plan},
              f"Unexpected blocks in {study}")
        rows, datasets = {}, set()
        for block in plan:
            for row in verify_block(study, *block, checked, uuids, datasets):
                key = row["source"], row["seed"]
                check(key not in rows, f"Duplicate run: {study} {key}")
                rows[key] = row
        seeds = sorted({seed for _, seed in rows})
        for seed in seeds:
            p = pairs.pop(0)
            check((p["study"], int(p["seed"])) == (study, seed), "Pair order")
            for arm in ("base", "replay"):
                row = rows[arm,seed]
                check(int(p[arm + "_ms"]) == row["ms"] and float(p[arm + "_nll"]) == row["nll"],
                      f"Pair mismatch: {study} {seed} {arm}")
            a, b = rows["base", seed], rows["replay", seed]
            check(int(p["saved_ms"]) == a["ms"] - b["ms"]
                  and float(p["nll_gain"]) == a["nll"] - b["nll"]
                  and float(p["saved_pct"]) == 100 * (1 - b["ms"] / a["ms"]), "Pair deltas")
        report[study] = summary(rows, seeds)
        if study == "v12":
            report[study]["base_first"] = summary(rows, seeds[:8])
            report[study]["replay_first"] = summary(rows, seeds[8:])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
