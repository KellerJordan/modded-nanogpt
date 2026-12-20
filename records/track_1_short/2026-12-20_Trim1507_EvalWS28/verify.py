"""Verify checksums, raw JSONs and the Track 1 statistics of this record (stdlib only)."""
import csv, hashlib, json, math, statistics
from pathlib import Path

rec = Path(__file__).resolve().parent
# 1. Checksums
for line in (rec / "SHA256SUMS").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    actual = hashlib.sha256((rec / rel).read_bytes()).hexdigest()
    assert actual == digest, f"SHA-256 mismatch for {rel}: {actual} != {digest}"

# 2. runs.csv matches the raw JSONs
rows = list(csv.DictReader((rec / "runs.csv").open()))
cand = [r for r in rows if r["arm"] == "candidate"]
base = [r for r in rows if r["arm"] == "pr433_samenode"]
assert len(cand) == 32 and [int(r["seed"]) for r in cand] == list(range(500, 532))
assert len(base) == 4 and [int(r["seed"]) for r in base] == [500, 501, 502, 503]
for r, sub in [(r, "candidate_n32") for r in cand] + [(r, "pr433_samenode") for r in base]:
    raw = json.loads((rec / "raw_logs" / sub / f"{r['label']}.json").read_text())
    assert int(r["ms"]) == int(raw["ms"]) and abs(float(r["nll"]) - float(raw["nll"])) < 1e-12
    assert int(r["steps"]) == int(raw["steps"]) == (1507 if sub == "candidate_n32" else 1523)

# 3. Statistics
def t_upper_tail(t, df, n=200000, hi=80.0):
    """P(T > t) for Student's t, by Simpson's rule."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    h = (hi - t) / n
    return (f(t) + f(hi) + sum((4 if i % 2 else 2) * f(t + i * h) for i in range(1, n))) * h / 3

nlls = [float(r["nll"]) for r in cand]
mss = [int(r["ms"]) for r in cand]
m_nll, s_nll = statistics.mean(nlls), statistics.stdev(nlls)
t = (m_nll - 3.28) / (s_nll / math.sqrt(len(nlls)))
p = t_upper_tail(-t, len(nlls) - 1)
m_ms, s_ms = statistics.mean(mss), statistics.stdev(mss)
b_ms = statistics.mean(int(r["ms"]) for r in base)
res = json.loads((rec / "result.json").read_text())
assert abs(m_nll - res["stats"]["nll_mean"]) < 1e-12
assert abs(m_ms - res["stats"]["ms_mean"]) < 1e-9
assert abs(t - res["stats"]["t_stat_vs_328"]) < 1e-9
assert abs(p - res["stats"]["p_one_sided_vs_328"]) < 1e-9 and p < 0.01
assert abs(b_ms - res["comparison_vs_samenode_pr433"]["pr433_samenode_ms_mean"]) < 1e-9
print(f"SHA256SUMS OK | n={len(cand)} | val_loss={m_nll:.7f} +/- {s_nll:.7f} (t={t:.4f}, p={p:.3e}), "
      f"{sum(x > 3.28 for x in nlls)} runs above 3.28")
print(f"train_time={m_ms:.1f} +/- {s_ms:.1f} ms vs PR #433 same-node {b_ms:.1f} ms (n={len(base)}): "
      f"{m_ms - b_ms:+.1f} ms, {100 * (b_ms - m_ms) / b_ms:.2f}% faster")
