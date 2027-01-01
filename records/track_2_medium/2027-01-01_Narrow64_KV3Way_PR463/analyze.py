"""Standalone zero-dependency verification & statistical analysis for 2027-01-01_Narrow64_KV3Way_PR463."""
from __future__ import annotations
import csv, hashlib, json, math, re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / max(abs(1.0 - qab * x / qap), 1e-300)
    if (1.0 - qab * x / qap) < 0:
        d = -d
    h = d
    for m in range(1, 301):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
            c = 1.0 + aa / (c if abs(c) >= 1e-300 else 1e-300)
            c = c if abs(c) >= 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1.0) < 3e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t_val: float, df: float) -> float:
    ib = _betainc(0.5 * df, 0.5, df / (df + t_val * t_val))
    return 0.5 * ib if t_val < 0.0 else 1.0 - 0.5 * ib


def t_ppf(p: float, df: float) -> float:
    lo, hi = -100.0, 100.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_sd(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def one_sample_t_less(xs: list[float], popmean: float) -> dict:
    n = len(xs)
    m, sd = mean_sd(xs)
    se = sd / math.sqrt(n)
    t_stat = (m - popmean) / se
    t95 = t_ppf(0.975, n - 1)
    return {
        "n": n, "mean": m, "sd": sd, "se": se, "popmean": popmean,
        "t_stat": t_stat, "df": n - 1, "p_one_sided_less": t_cdf(t_stat, n - 1),
        "ci95": [m - t95 * se, m + t95 * se],
    }


def paired_t_two_sided(xs: list[float]) -> dict:
    n = len(xs)
    m, sd = mean_sd(xs)
    se = sd / math.sqrt(n)
    t_stat = m / se
    p_two = 2.0 * min(t_cdf(t_stat, n - 1), 1.0 - t_cdf(t_stat, n - 1))
    t95 = t_ppf(0.975, n - 1)
    return {
        "n": n, "mean": m, "sd": sd, "se": se, "t_stat": t_stat, "df": n - 1,
        "p_two_sided": p_two, "ci95": [m - t95 * se, m + t95 * se],
    }


def welch_two_sided(a: list[float], b: list[float]) -> dict:
    ma, sda = mean_sd(a)
    mb, sdb = mean_sd(b)
    va, vb = (sda ** 2) / len(a), (sdb ** 2) / len(b)
    se = math.sqrt(va + vb)
    diff = ma - mb
    t_stat = diff / se
    df = ((va + vb) ** 2) / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1))
    p_two = 2.0 * min(t_cdf(t_stat, df), 1.0 - t_cdf(t_stat, df))
    t95 = t_ppf(0.975, df)
    return {
        "diff_a_minus_b": diff, "se": se, "t_stat": t_stat, "df": df,
        "p_two_sided": p_two, "ci95": [diff - t95 * se, diff + t95 * se],
    }


def _assert_close_obj(got, exp, tol=1e-9, path=""):
    if isinstance(exp, dict):
        assert set(got.keys()) == set(exp.keys()), f"Key mismatch at {path}"
        for k in exp:
            _assert_close_obj(got[k], exp[k], tol, f"{path}.{k}")
    elif isinstance(exp, list):
        assert len(got) == len(exp), f"Len mismatch at {path}"
        for i, (g, e) in enumerate(zip(got, exp)):
            _assert_close_obj(g, e, tol, f"{path}[{i}]")
    elif isinstance(exp, float):
        assert abs(got - exp) <= tol, f"Value mismatch at {path}: got={got} exp={exp}"
    else:
        assert got == exp, f"Exact mismatch at {path}: got={got} exp={exp}"


def main():
    # 1. Bijective SHA256SUMS verification (zero missing, zero extra unhashed files)
    sums_file = HERE / "SHA256SUMS"
    listed = set()
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split("  ", 1)
        listed.add(rel)
        got = hashlib.sha256((HERE / rel).read_bytes()).hexdigest()
        assert got == exp, f"SHA256 mismatch for {rel}: {got} != {exp}"
    actual = {
        f.relative_to(HERE).as_posix()
        for f in HERE.rglob("*")
        if f.is_file() and f.name != "SHA256SUMS" and "__pycache__" not in f.parts
    }
    assert listed == actual, f"SHA256SUMS mismatch vs disk! extra={actual - listed} missing={listed - actual}"
    print(f"[OK] Verified bijective SHA256SUMS ({len(listed)}/{len(actual)} files, 0 extra, 0 missing).")

    # 2. Verify pre-registered plan.json == results.csv == sessions.csv
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    with (HERE / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (HERE / "sessions.csv").open(encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    with (HERE / "intervals.csv").open(encoding="utf-8") as f:
        irows = list(csv.DictReader(f))
    with (HERE / "pairs.csv").open(encoding="utf-8") as f:
        prows = list(csv.DictReader(f))
    assert len(plan["schedule"]) == len(rows) == len(srows) == 12, "Expected exactly 12 pre-registered runs"

    pkg_train_src = (HERE / "train_gpt_medium.py").read_text(encoding="utf-8")
    pkg_rope_src = (HERE / "shifted_rope.py").read_text(encoding="utf-8")

    # 3. Re-parse every raw native log from scratch & cross-check every CSV row
    base_by_seed, trial_by_seed = {}, {}
    interval_idx = 0
    for p_item, r, sr in zip(plan["schedule"], rows, srows):
        assert int(r["order"]) == p_item["order"] == int(sr["sequence"])
        assert r["run_name"] == p_item["run_name"] == sr["run_name"]
        assert r["arm"] == p_item["arm"] == sr["arm"]
        assert int(r["seed"]) == p_item["seed"] == int(sr["seed"])
        assert r["pair_tag"] == p_item["pair_tag"] == sr["pair_tag"]
        assert int(sr["rc"]) == 0 and sr["native_log"] == r["native_log"] and sr["native_log_sha256"] == r["native_log_sha256"]

        lp = HERE / "logs" / r["native_log"]
        assert hashlib.sha256(lp.read_bytes()).hexdigest() == r["native_log_sha256"]
        txt = lp.read_text(encoding="utf-8", errors="replace")
        arm, seed = r["arm"], int(r["seed"])
        exp_steps = 4150 if arm == "base" else 4250
        exp_mt, exp_ot = (17, 36) if arm == "base" else (18, 39)
        assert int(r["train_steps"]) == exp_steps
        assert "val_tokens: int = 10485760" in txt, f"Missing 10,485,760 val_tokens in {r['native_log']}"
        if arm == "trial":
            assert pkg_train_src in txt, f"Embedded train_gpt_medium.py mismatch in {r['native_log']}"
            assert pkg_rope_src in txt, f"Embedded shifted_rope.py mismatch in {r['native_log']}"

        vals = re.findall(r"^step:(\d+)/(\d+) val_loss:([0-9.]+) train_time:([0-9.]+)ms step_avg:([0-9.]+)ms$", txt, re.M)
        assert len(vals) == 18 and int(vals[0][0]) == 0 and int(vals[-1][0]) == int(vals[-1][1]) == exp_steps
        assert re.search(rf"^warmup_reset_verified model_tensors={exp_mt} optimizer_tensors={exp_ot} yarn=True sparse_mask=True$", txt, re.M)
        assert re.search(rf"^run_seed={seed} arm={arm} sha256_kernels=5ad45f3466502cd9d3d60f42a09f7277eb5983d5aa1c13e72aad85f9ed07f857$", txt, re.M)
        pk_m = re.search(r"^formal_peak_bytes allocated=(\d+) reserved=(\d+) world_size=8$", txt, re.M)
        assert pk_m, f"Missing formal_peak_bytes in {r['native_log']}"
        init_fl, fl = float(vals[0][2]), float(vals[-1][2])
        ts = float(vals[-1][3]) / 1000.0
        gib = int(pk_m.group(1)) / (1024 ** 3)
        assert abs(init_fl - float(r["initial_val_loss"])) < 1e-8
        assert abs(fl - float(r["final_val_loss"])) < 1e-9 and abs(ts - float(r["train_time_s"])) < 1e-6
        assert abs(fl - float(sr["final_val_loss"])) < 1e-9 and abs(ts - float(sr["train_time_s"])) < 1e-6
        assert abs(gib - float(r["formal_peak_allocated_gib"])) < 1e-5

        for step_s, tot_s, vl_s, tt_ms_s, sa_ms_s in vals:
            ir = irows[interval_idx]
            assert ir["run_name"] == r["run_name"] and int(ir["step"]) == int(step_s) and int(ir["total_steps"]) == int(tot_s)
            assert abs(float(ir["val_loss"]) - float(vl_s)) < 1e-8
            assert abs(float(ir["train_time_s"]) - float(tt_ms_s) / 1000.0) < 1e-3
            interval_idx += 1

        (base_by_seed if arm == "base" else trial_by_seed)[seed] = (fl, ts, gib)

    assert interval_idx == len(irows) == 216, f"Expected 216 interval rows, got {len(irows)}"

    # 4. Cross-check pairs.csv and every field of statistics.json
    paired_seeds = sorted(set(base_by_seed) & set(trial_by_seed))
    assert len(prows) == len(paired_seeds) == 4
    for pr, s in zip(prows, paired_seeds):
        assert int(pr["seed"]) == s
        bl, bt, bg = base_by_seed[s]
        tl, tt, tg = trial_by_seed[s]
        assert abs(float(pr["saved_s"]) - (bt - tt)) < 1e-3
        assert abs(float(pr["loss_change"]) - (tl - bl)) < 1e-8
        assert abs(float(pr["vram_saved_GiB"]) - (bg - tg)) < 1e-5

    base_losses = [base_by_seed[s][0] for s in sorted(base_by_seed)]
    trial_losses = [trial_by_seed[s][0] for s in sorted(trial_by_seed)]
    base_times = [base_by_seed[s][1] for s in sorted(base_by_seed)]
    trial_times = [trial_by_seed[s][1] for s in sorted(trial_by_seed)]
    base_gibs = [base_by_seed[s][2] for s in sorted(base_by_seed)]
    trial_gibs = [trial_by_seed[s][2] for s in sorted(trial_by_seed)]
    paired_dt = [trial_by_seed[s][1] - base_by_seed[s][1] for s in paired_seeds]
    paired_pct = [100.0 * (trial_by_seed[s][1] - base_by_seed[s][1]) / base_by_seed[s][1] for s in paired_seeds]
    paired_dl = [trial_by_seed[s][0] - base_by_seed[s][0] for s in paired_seeds]

    recomputed = {
        "base_loss_vs_292": one_sample_t_less(base_losses, 2.92),
        "trial_loss_vs_292": one_sample_t_less(trial_losses, 2.92),
        "base_time_s": {"mean": mean_sd(base_times)[0], "sd": mean_sd(base_times)[1]},
        "trial_time_s": {"mean": mean_sd(trial_times)[0], "sd": mean_sd(trial_times)[1]},
        "base_peak_gib": {"mean": mean_sd(base_gibs)[0], "sd": mean_sd(base_gibs)[1]},
        "trial_peak_gib": {"mean": mean_sd(trial_gibs)[0], "sd": mean_sd(trial_gibs)[1]},
        "paired_time_delta_s": paired_t_two_sided(paired_dt),
        "paired_time_delta_pct": paired_t_two_sided(paired_pct),
        "paired_loss_delta": paired_t_two_sided(paired_dl),
        "welch_loss_trial_minus_base": welch_two_sided(trial_losses, base_losses),
        "trial_seeds_below_292": sum(1 for x in trial_losses if x < 2.92),
    }
    stats = json.loads((HERE / "statistics.json").read_text(encoding="utf-8"))
    for k, v in recomputed.items():
        _assert_close_obj(v, stats[k], tol=1e-7, path=k)

    tl_s, bl_s = recomputed["trial_loss_vs_292"], recomputed["base_loss_vs_292"]
    pdt_s, ppct_s = recomputed["paired_time_delta_s"], recomputed["paired_time_delta_pct"]
    print(f"[OK] Verified 12/12 raw logs (embedded trial source byte-exact, 216/216 intervals, 4/4 pairs, all statistics.json fields).")
    print(f"[OK] Base  (n={bl_s['n']}): val={bl_s['mean']:.6f} +/- {bl_s['sd']:.6f} (p={bl_s['p_one_sided_less']:.6f}) | time={recomputed['base_time_s']['mean']:.3f} +/- {recomputed['base_time_s']['sd']:.3f}s")
    print(f"[OK] Trial (n={tl_s['n']}): val={tl_s['mean']:.6f} +/- {tl_s['sd']:.6f} (t={tl_s['t_stat']:.4f}, p={tl_s['p_one_sided_less']:.6f}) | time={recomputed['trial_time_s']['mean']:.3f} +/- {recomputed['trial_time_s']['sd']:.3f}s")
    print(f"[OK] Paired (4v4): dt={pdt_s['mean']:.3f} +/- {pdt_s['sd']:.3f}s ({ppct_s['mean']:.3f}%) | 95% CI [{pdt_s['ci95'][0]:.3f}, {pdt_s['ci95'][1]:.3f}]s")
    assert tl_s["p_one_sided_less"] < 0.01, f"FAILED Track 2 p < 0.01 gate: p={tl_s['p_one_sided_less']}"
    assert pdt_s["mean"] < 0.0, f"FAILED speedup gate: dt={pdt_s['mean']}"
    print("[PASS] ALL TRACK 2 VERIFICATION & STATISTICAL SIGNIFICANCE GATES PASSED!")


if __name__ == "__main__":
    main()
