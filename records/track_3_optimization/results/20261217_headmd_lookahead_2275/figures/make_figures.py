#!/usr/bin/env python3
"""Regenerate all three submission figures directly from the submitted logfiles
(plus hardcoded published summary values from PR #420 and PR #424).

Requires: matplotlib, numpy. Run from anywhere:
    python3 figures/make_figures.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
})

FIG_DIR = Path(__file__).resolve().parent
SUB_DIR = FIG_DIR.parent
ROW_RE = re.compile(r"^step:(\d+)/\d+\s+val_loss:([0-9.]+)\s+val_ema_loss:([0-9.]+)")

# Published per-seed values from PR #420 (seeds 9300..9315 at 2310) and PR #424 summary.tsv (seeds 0..15)
PR420_2310 = [
    3.27960, 3.27770, 3.28067, 3.27809, 3.28014, 3.27911, 3.27940, 3.27886,
    3.27847, 3.27711, 3.27800, 3.27816, 3.27774, 3.27884, 3.27850, 3.27663,
]
PR424_2275 = [
    3.28130, 3.27873, 3.27998, 3.27986, 3.27946, 3.27966, 3.27936, 3.27917,
    3.28112, 3.27818, 3.27910, 3.27664, 3.27816, 3.27802, 3.27969, 3.28022,
]
PR424_2280 = [
    3.28090, 3.27837, 3.27961, 3.27950, 3.27907, 3.27928, 3.27901, 3.27879,
    3.28072, 3.27781, 3.27872, 3.27626, 3.27778, 3.27764, 3.27931, 3.27983,
]
# 2250..2270: exact 16-seed means of PR #424 summary.tsv (5-decimal logs);
# 2275..2290: 8-decimal means published in PR #424 README.md.
PR424_TAIL_STEPS = [2250, 2255, 2260, 2265, 2270, 2275, 2280, 2285, 2290]
PR424_TAIL_MEAN = np.array([
    3.28116188, 3.28078688, 3.28041063, 3.28003250, 3.27965375,
    3.27929063, 3.27891313, 3.27855188, 3.27820125,
])
PR424_TAIL_SD = np.array([
    0.001180, 0.001182, 0.001181, 0.001179, 0.001178,
    0.001180, 0.001175, 0.001179, 0.001177,
])

# Exploratory single-seed negative ablation (headmd_gn2300_s1 - headmd2300_s1 EMA, available on request)
GN2300_STEPS = [1000, 1125, 1250, 1375, 1500, 1625, 1750, 1875, 2000, 2125, 2200, 2250, 2275, 2290]
GN2300_DIFF = np.array([
    -0.000456, 0.000695, -0.001992, -0.001432, -0.000800, -0.001430, -0.001237,
    -0.001126, -0.000432, -0.000188, -0.000054, 0.000012, 0.000049, 0.000086,
])


def parse_log(path: Path) -> tuple[dict[int, float], dict[int, float]]:
    raw, ema = {}, {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = ROW_RE.match(ln.strip())
        if m:
            st = int(m.group(1))
            raw[st] = float(m.group(2))
            ema[st] = float(m.group(3))
    return raw, ema


def load_all():
    formal = {s: parse_log(SUB_DIR / f"H100_seed{s}.txt") for s in range(5, 21)}
    dev = {s: parse_log(SUB_DIR / "dev_ablation_logs" / f"H100_seed{s}.txt") for s in (2, 3, 4)}
    ctrl = {s: parse_log(SUB_DIR / "controls_headmd2300" / f"H100_seed{s}.txt") for s in range(7)}
    return formal, dev, ctrl


def make_fig1(formal):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})

    steps_o = [2245, 2250, 2255, 2260, 2265, 2270, 2275, 2280, 2285, 2290]
    mu_o = np.array([np.mean([formal[s][1][t] for s in range(5, 21)]) for t in steps_o])
    se_o = np.array([np.std([formal[s][1][t] for s in range(5, 21)], ddof=1) / 4.0 for t in steps_o])
    se_4 = PR424_TAIL_SD / 4.0

    ax1.axhline(3.2800, color="#64748B", ls="--", lw=1.1, label="Target loss (3.2800)")
    ax1.axhline(3.2790, color="#DC2626", ls=":", lw=1.4, label="Official n=16 pass threshold (3.2790)")
    ax1.fill_between(PR424_TAIL_STEPS, PR424_TAIL_MEAN - se_4, PR424_TAIL_MEAN + se_4, color="#F59E0B", alpha=0.14)
    ax1.plot(PR424_TAIL_STEPS, PR424_TAIL_MEAN, "s--", color="#D97706", lw=1.9, ms=4.8, label="PR #424 (n=16, seeds 0–15) ± 1 SEM")
    ax1.fill_between(steps_o, mu_o - se_o, mu_o + se_o, color="#2563EB", alpha=0.16)
    ax1.plot(steps_o, mu_o, "o-", color="#1D4ED8", lw=2.3, ms=5.2, label="Ours (n=16, seeds 5–20) ± 1 SEM")

    i2275, i2285 = steps_o.index(2275), steps_o.index(2285)
    i4_2280 = PR424_TAIL_STEPS.index(2280)
    ax1.scatter([2275], [mu_o[i2275]], s=110, color="#1D4ED8", zorder=6, edgecolor="white", lw=1.5)
    ax1.annotate("Ours PASS @ 2275\n3.27892 (+0.00434)\n(exact ×25 multiple)",
                 xy=(2275, mu_o[i2275]), xytext=(2249, 3.27792),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
                 fontsize=8.5, color="#1E3A8A", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD", lw=0.8))

    ax1.scatter([2280], [PR424_TAIL_MEAN[i4_2280]], s=95, color="#D97706", marker="s", zorder=6, edgecolor="white", lw=1.5)
    ax1.annotate("PR #424 PASS @ 2280\n3.27891 (+0.00435)",
                 xy=(2280, PR424_TAIL_MEAN[i4_2280]), xytext=(2275.5, 3.28045),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1),
                 fontsize=8.3, color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#FCD34D", lw=0.8))

    ax1.scatter([2285], [mu_o[i2285]], s=85, color="#059669", zorder=6, edgecolor="white", lw=1.4)
    ax1.annotate("vs #420 PW ✓ @ 2285\n(+0.00423 ≥ 0.004)",
                 xy=(2285, mu_o[i2285]), xytext=(2270.5, 3.27722),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
                 fontsize=8.2, color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.8))

    ax1.set_title("A. Tail Validation EMA Loss (n=16 Mean ± SEM)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Validation EMA Cross-Entropy Loss")
    ax1.set_xlim(2243, 2292)
    ax1.set_ylim(3.2769, 3.2820)
    ax1.set_xticks([2250, 2260, 2270, 2275, 2280, 2285, 2290])
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    rng = np.random.default_rng(42)
    groups = [
        ("Ours\n@ 2275\n(n=16)", [formal[s][1][2275] for s in range(5, 21)], "#1D4ED8"),
        ("PR #424\n@ 2275\n(n=16)", PR424_2275, "#D97706"),
        ("Ours\n@ 2280\n(n=16)", [formal[s][1][2280] for s in range(5, 21)], "#2563EB"),
        ("PR #424\n@ 2280\n(n=16)", PR424_2280, "#F59E0B"),
        ("PR #420\n@ 2310\n(n=16)", PR420_2310, "#475569"),
    ]
    ax2.axhline(3.2800, color="#64748B", ls="--", lw=1.0)
    ax2.axhline(3.2790, color="#DC2626", ls=":", lw=1.35)
    bp = ax2.boxplot([g[1] for g in groups], positions=range(len(groups)), widths=0.46,
                     patch_artist=True, showfliers=False,
                     medianprops=dict(color="#0F172A", lw=1.4),
                     whiskerprops=dict(color="#94A3B8", lw=1.1),
                     capprops=dict(color="#94A3B8", lw=1.1))
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(g[2])
        patch.set_alpha(0.18)
        patch.set_edgecolor(g[2])
        patch.set_linewidth(1.2)
    for i, (_, vals, col) in enumerate(groups):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=col, s=26, alpha=0.82, edgecolor="white", lw=0.4, zorder=4)
        m = np.mean(vals)
        ax2.scatter([i], [m], marker="D", s=62, color="white", edgecolor=col, lw=2.0, zorder=6)
        status = "PASS" if (3.28 - m) * 4 >= 0.004 else "fail"
        ax2.text(i, max(vals) + 0.00020, f"{m:.5f}\n({status})", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=col)

    ax2.set_title("B. Per-Seed Distribution (All 16 Seeds)")
    ax2.set_ylabel("Validation EMA Loss")
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax2.set_ylim(3.2755, 3.28235)
    ax2.grid(True, axis="y")
    ax2.text(0.02, 0.02, "Diamond = mean, bar = median, box = IQR",
             transform=ax2.transAxes, fontsize=7.1, color="#475569",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.9, lw=0.6))

    plt.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "seed_distribution_2275.png", dpi=150)
    plt.close(fig)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Ordered by acceptance; #9 uses its log-folder date 2026-05-01 (PR opened 2026-04-29) to stay monotonic.
    merged = [
        ("2026-04-30", 3325), ("2026-05-01", 3250), ("2026-05-01", 3225),
        ("2026-05-04", 3210), ("2026-05-04", 3150), ("2026-05-05", 3125),
        ("2026-05-09", 3030), ("2026-05-11", 2990), ("2026-05-14", 2930),
        ("2026-05-20", 2925), ("2026-05-20", 2900), ("2026-05-22", 2890),
        ("2026-05-23", 2875), ("2026-05-25", 2860), ("2026-05-29", 2850),
        ("2026-06-10", 2750), ("2026-06-12", 2720), ("2026-06-19", 2690),
    ]
    m_dates = [datetime.strptime(d, "%Y-%m-%d") for d, _ in merged]
    m_steps = [s for _, s in merged]
    open_wr = [
        ("2026-06-22", 2660), ("2026-07-14", 2645), ("2026-07-14", 2635),
        ("2026-07-17", 2600), ("2026-10-01", 2580), ("2026-10-09", 2540),
        ("2026-10-28", 2450), ("2026-11-24", 2425), ("2026-12-07", 2380),
        ("2026-12-08", 2310), ("2026-12-14", 2280),
    ]
    o_dates = [datetime.strptime(d, "%Y-%m-%d") for d, _ in open_wr]
    o_steps = [s for _, s in open_wr]

    ax1.axhline(3250, color="#94A3B8", ls="--", lw=1.0, label="Tuned Muon baseline #36 (3250)")
    ax1.plot(m_dates, m_steps, "o-", color="#475569", lw=1.8, ms=4.5, label="Accepted WR (#5–#46)")
    ax1.plot([m_dates[-1]] + o_dates, [m_steps[-1]] + o_steps, "s--", color="#D97706", lw=1.7, ms=4.8, label="Open PR frontier (#331–#424)")
    ours_date = datetime(2026, 12, 17)
    ax1.scatter([ours_date], [2275], s=145, color="#1D4ED8", marker="*", zorder=8, edgecolor="white", lw=0.6, label="Ours: 2275 (n=16, -30.0% vs #36)")

    for dt, st, txt, (dx, dy) in [
        (datetime(2026, 4, 30), 3325, "#5 (3325)", (6, 4)),
        (datetime(2026, 6, 10), 2750, "#44 (2750)", (-46, -12)),
        (datetime(2026, 6, 19), 2690, "#46 (2690)\nlast merged", (6, 8)),
        (datetime(2026, 10, 28), 2450, "PR #395\n(2450)", (-48, -16)),
    ]:
        ax1.annotate(txt, xy=(dt, st), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#334155")
    ax1.annotate("PR #420 (2310)", xy=(datetime(2026, 12, 8), 2310),
                 xytext=(-52, 62), textcoords="offset points", ha="center",
                 arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7), fontsize=7.5, color="#334155")
    ax1.annotate("PR #424 (2280)\nOurs: 2275 ★", xy=(ours_date, 2275),
                 xytext=(-132, -8), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1),
                 fontsize=8.2, fontweight="bold", color="#1E3A8A",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.8))

    ax1.set_title("A. Track 3 World Record Progression (2026)")
    ax1.set_ylabel("Official Steps to < 3.28 Val Loss")
    ax1.set_ylim(2130, 3420)
    ax1.set_xlim(datetime(2026, 4, 20), datetime(2026, 12, 28))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    labels = [
        "Ours (2275)\n1× H100 (n=16)\nPT 2.14.1",
        "headmd2300 ctrl\n1× H100 (n=7)\nPT 2.14.1",
        "v2 ablation\n(dense eigh + polar)\n1× H100 (n=3)",
        "PR #424 (2280)*\n1× H200 (seed 0)\nPT 2.11.0",
    ]
    full_avg = [2.161, 2.166, 2.497, 2.920]
    cool_avg = [2.525, 2.527, 3.229, 4.408]  # uniform 1250..2290 window (1,040 steps)
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, full_avg, w, color="#2563EB", alpha=0.88, label="Full-run avg (s/step)")
    b2 = ax2.bar(x + w / 2, cool_avg, w, color="#0EA5E9", alpha=0.72, label="Cooldown 1250..2290 (s/step)")
    b1[2].set_color("#64748B")
    b2[2].set_color("#94A3B8")
    b1[3].set_color("#D97706")
    b2[3].set_color("#F59E0B")
    ax2.axvline(2.5, color="#94A3B8", ls="--", lw=1.0)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h + 1e-9:.2f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for i, mtxt in enumerate(["81.9 min\n(to 2275)", "82.1 min\n(to 2275)", "94.7 min\n(to 2275)", "110.9 min\n(to 2280)"]):
        ax2.text(i, -0.92, mtxt, ha="center", va="top", fontsize=7.3, color="#475569")

    ax2.set_title("B. Single-GPU Step Cost (train_time)")
    ax2.set_ylabel("Seconds / Optimizer Step")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.3)
    ax2.set_ylim(0, 5.15)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white")
    ax2.text(0.5, -0.29, "*PR #424 ran on 1× H200 / PyTorch 2.11.0 (different stack; left 3 are same-GPU 1× H100 / PT 2.14.1, mbs=64).\n"
                         "train_time excludes step:0 eval compile & validations; includes step 0..124 train-graph compile (~16–46 s).",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.9, color="#64748B", style="italic")

    plt.tight_layout(pad=1.6)
    fig.subplots_adjust(bottom=0.26)
    fig.savefig(FIG_DIR / "pareto_steps_vs_speed.png", dpi=150)
    plt.close(fig)


def make_fig3(formal, dev, ctrl):
    """Panel A: 5-seed paired (lookahead2290 - headmd2300) showing identical-prefix GPU jitter
    for step <= 1732, handoff transient at 1750/1875, and endpoint EMA separation.
    Panel B: Cautionary negative ablation (headmd_gn2300_s1 vs headmd2300_s1) + Tail-EMA
    initial-snapshot spike / weight profile.
    """
    pooled = {**dev, **formal}
    seeds = [2, 3, 4, 5, 6]
    steps = [1000, 1125, 1250, 1375, 1500, 1625, 1750, 1875, 2000, 2125, 2200, 2250, 2275, 2290]

    raw_diffs = np.array([[pooled[s][0][t] - ctrl[s][0][t] for t in steps] for s in seeds])
    ema_diffs = np.array([[pooled[s][1][t] - ctrl[s][1][t] for t in steps] for s in seeds])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ax1.axvspan(1000, 1733, color="#E2E8F0", alpha=0.45, label="Identical code prefix (step ≤ 1732)")
    ax1.axvline(1733, color="#64748B", ls=":", lw=1.1)
    ax1.axvline(1840, color="#059669", ls=":", lw=1.1)
    ax1.axvline(2060, color="#7C3AED", ls=":", lw=1.0)
    ax1.axhline(0.0, color="#0F172A", lw=0.9)

    for i, s in enumerate(seeds):
        style = "--" if s <= 4 else "-"
        col = "#93C5FD" if s <= 4 else "#60A5FA"
        lbl = "Individual raw (dash=dev s2–4)" if s == 2 else ("Individual raw (solid=s5–6)" if s == 5 else None)
        ax1.plot(steps, raw_diffs[i] * 1000, style, color=col, lw=1.0, alpha=0.72, label=lbl)

    ax1.plot(steps, raw_diffs.mean(axis=0) * 1000, "o-", color="#1D4ED8", lw=2.2, ms=4.5, label="Mean raw Δ (n=5, s2–s6)")
    tail_idx = [i for i, t in enumerate(steps) if t >= 2200]
    ax1.plot([steps[i] for i in tail_idx], ema_diffs.mean(axis=0)[tail_idx] * 1000, "D-", color="#DC2626", lw=2.2, ms=5.0, label="Mean EMA Δ (TAIL 2060 vs 2134)")
    ax1.plot(GN2300_STEPS, GN2300_DIFF * 1000, "x:", color="#D97706", lw=1.5, ms=5.0, label="Pruned gn2300 (s1): mid-run mirage")

    ax1.text(1360, 2.88, "Pure GPU jitter\n(σ_run ≈ 0.92e-3 @ 1625)", ha="center", va="top", fontsize=7.6, color="#475569")
    ax1.text(1733, -2.72, "1733", ha="center", va="bottom", fontsize=7.0, color="#475569")
    ax1.text(1840, -2.72, "1840\nhandoff", ha="center", va="bottom", fontsize=7.0, color="#065F46")
    ax1.text(2060, -2.72, "2060\ntail", ha="center", va="bottom", fontsize=7.0, color="#5B21B6")
    ax1.annotate("−0.39e-3 EMA\n(t = −1.25)", xy=(2275, ema_diffs[:, steps.index(2275)].mean() * 1000),
                 xytext=(2095, -1.75), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
                 fontsize=7.7, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec="#FCA5A5", lw=0.7))

    ax1.set_title("A. Same-Seed Δ vs headmd2300 (×10⁻³ nats)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Loss Δ = candidate − control (×10⁻³)")
    ax1.set_xlim(980, 2310)
    ax1.set_ylim(-2.82, 3.05)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Exact Tail-EMA weight distribution at eval step 2275
    def weights(start, tau, ev=2275):
        a = 1.0 / tau
        k = ev - start + 1
        t = np.arange(start, ev + 1)
        w = np.array([((1 - a) ** (k - 1)) if i == 0 else (a * (1 - a) ** (k - 1 - i)) for i in range(k)])
        return t, w

    t_old, w_old = weights(2134, 75.0, 2275)
    t_new, w_new = weights(2060, 65.0, 2275)
    ax2.plot(t_old[1:], w_old[1:] * 100, "--", color="#D97706", lw=2.0, label="headmd2300 (start=2134, τ=75): N_eff=34.2")
    ax2.stem([t_old[0]], [w_old[0] * 100], linefmt="#D97706", markerfmt="s", basefmt=" ")
    ax2.plot(t_new[1:], w_new[1:] * 100, "-", color="#1D4ED8", lw=2.2, label="Ours (start=2060, τ=65): N_eff=110.9 (3.25×)")
    ax2.stem([t_new[0]], [w_new[0] * 100], linefmt="#1D4ED8", markerfmt="o", basefmt=" ")

    ax2.annotate("Init spike: 15.07%\non single step 2134", xy=(2134, w_old[0] * 100),
                 xytext=(2146, 13.0), arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0),
                 fontsize=7.9, color="#92400E", bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#FCD34D", lw=0.7))
    ax2.annotate("Init spike: 3.57%\non step 2060", xy=(2060, w_new[0] * 100),
                 xytext=(2068, 5.8), arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
                 fontsize=7.9, color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.7))
    ax2.axvline(2212.1, color="#D97706", ls=":", lw=1.0)
    ax2.axvline(2213.3, color="#1D4ED8", ls=":", lw=1.0)
    ax2.text(2213, 8.8, "Nearly identical\ncenter of mass:\n2212.1 vs 2213.3", ha="center", va="center",
             fontsize=7.6, color="#334155", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.7))

    ax2.set_title("B. Exact Tail-EMA Snapshot Weights at Step 2275")
    ax2.set_xlabel("Snapshot Optimizer Step")
    ax2.set_ylabel("Weight in tail_ema (%)")
    ax2.set_xlim(2050, 2282)
    ax2.set_ylim(0, 18.6)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "ablation_and_jitter.png", dpi=150)
    plt.close(fig)


def main():
    formal, dev, ctrl = load_all()
    make_fig1(formal)
    make_fig2()
    make_fig3(formal, dev, ctrl)
    for fn in ("seed_distribution_2275.png", "pareto_steps_vs_speed.png", "ablation_and_jitter.png"):
        p = FIG_DIR / fn
        print(f"Wrote {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
