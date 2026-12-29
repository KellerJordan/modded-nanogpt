"""Verify checksums, raw JSONs, and Track 1 Rule 1 & Rule 4 statistics (stdlib only)."""
import csv, hashlib, json, math, statistics
from pathlib import Path

rec = Path(__file__).resolve().parent
# 1. Verify SHA256SUMS
for line in (rec / "SHA256SUMS").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    actual = hashlib.sha256((rec / rel).read_bytes()).hexdigest()
    assert actual == digest, f"SHA-256 mismatch for {rel}: {actual} != {digest}"

# 2. Verify CSV matches raw JSONs
rows = list(csv.DictReader((rec / "runs.csv").open()))
cand = [r for r in rows if r["arm"] == "candidate"]
base = [r for r in rows if r["arm"] == "pr430_samenode"]
assert len(cand) == 16 and len(base) == 1
for r in cand:
    raw = json.loads((rec / "raw_logs/mog_v4_official_n16" / f"{r['label']}.json").read_text())
    assert int(r["ms"]) == int(raw["ms"]) and abs(float(r["nll"]) - float(raw["nll"])) < 1e-12
raw_b = json.loads((rec / "raw_logs/pr430_samenode_nvme/pr430_samenode_s500.json").read_text())
assert int(base[0]["ms"]) == int(raw_b["ms"])

nlls = [float(r["nll"]) for r in cand]
mss = [int(r["ms"]) for r in cand]
m_nll, s_nll = statistics.mean(nlls), statistics.stdev(nlls)
t = (m_nll - 3.28) / (s_nll / math.sqrt(len(nlls)))
m_ms, s_ms, med_ms = statistics.mean(mss), statistics.stdev(mss), statistics.median(mss)
b_ms = int(base[0]["ms"])
res = json.loads((rec / "result.json").read_text())
assert abs(m_nll - res["stats"]["nll_mean"]) < 1e-12
assert abs(m_ms - res["stats"]["ms_mean"]) < 1e-9
assert abs(t - res["stats"]["t_stat_vs_328"]) < 1e-9
print(f"SHA256SUMS OK | n={len(cand)} | val_loss={m_nll:.7f} +/- {s_nll:.7f} (t={t:.4f}, p={res['stats']['p_one_sided_vs_328']:.3e})")
print(f"train_time={m_ms:.1f} +/- {s_ms:.1f} ms (median {med_ms:.1f}) vs PR #430 same-node {b_ms} ms ({m_ms - b_ms:+.1f} ms, {100*(b_ms-m_ms)/b_ms:.2f}% faster)")
print(f"Scaled to PR #430 published 27.604 s node: {27.604 * (m_ms / b_ms):.3f} s")
