# Derived from PR #459, records/track_1_short/2026-12-29_PackedShortWindows.
"""Read the archived paired raw records, check the experimental contract and reproduce all statistics."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

from scipy.stats import binomtest, t, ttest_ind, ttest_rel, ttest_1samp

SEEDS = [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415]
ORDER = [('base', [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407]), ('cand', [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407]), ('cand', [1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415]), ('base', [1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415])]
DIRECTIONS = dict(zip(SEEDS, ['AB', 'AB', 'AB', 'AB', 'AB', 'AB', 'AB', 'AB', 'BA', 'BA', 'BA', 'BA', 'BA', 'BA', 'BA', 'BA']))
ARMS = {"base": "baseline", "cand": "this_pr"}


def audit(root):
    records = {}
    for block, (arm, seeds) in enumerate(ORDER, 1):
        folder = root / ARMS[arm]
        text = (folder / f"{arm}_block{block}.stdout.txt").read_text()
        results = [json.loads(s) for s in re.findall(r"^SCREEN_RESULT (\{.*?\})\s*$", text, re.M)]
        assert [r["seed"] for r in results] == seeds
        for seed, r in zip(seeds, results):
            key = f"{arm}_s{seed}"
            assert (r["seed"], r["label"], r["steps"], r["tokens"], r["source"]) == (
                seed,
                key,
                1495,
                409993216,
                arm,
            )
            assert r["env"] == dict(name=key, gains=[0.25, 1], seed=seed)
            assert r["series"] == "ps3_64_512w_merged" and math.isfinite(r["nll"]) and r["ms"] > 0
            assert json.loads((folder / f"{key}.json").read_text()) == r
            log = (folder / f"{key}.log").read_text()
            assert log in text
            assert json.loads(re.search(r"SCREEN_BEGIN (\{.*\})", log)[1]) == r["env"]
            assert json.loads(re.search(r"SCREEN_RESULT (\{.*\})", log)[1]) == r
            score = re.findall(r"step:1495/1495 val_loss:([\d.]+) train_time:(\d+)ms", log)
            assert (
                len(score) == 1
                and abs(float(score[0][0]) - r["nll"]) < 5.1e-8
                and int(score[0][1]) == r["ms"]
            )
            records[arm, seed] = r
    assert len(records) == 2 * len(SEEDS)
    return records


def analyze(records):
    report = {}
    for arm in ARMS:
        runs = [records[arm, s] for s in SEEDS]
        losses = [r["nll"] for r in runs]
        times = [r["ms"] for r in runs]
        loss = ttest_1samp(losses, 3.28, alternative="less")
        report[arm] = dict(
            n=len(runs),
            mean_ms=statistics.mean(times),
            sd_ms=statistics.stdev(times),
            median_ms=statistics.median(times),
            mean_loss=statistics.mean(losses),
            sd_loss=statistics.stdev(losses),
            min_loss=min(losses),
            max_loss=max(losses),
            above=sum(x > 3.28 for x in losses),
            loss_t=float(loss.statistic),
            loss_p=float(loss.pvalue),
        )
    a, b = [[records[arm, s]["ms"] for s in SEEDS] for arm in ARMS]
    delta = [y - x for x, y in zip(a, b)]
    dnll = [records["cand", s]["nll"] - records["base", s]["nll"] for s in SEEDS]
    paired = ttest_rel(b, a, alternative="less")
    welch = ttest_ind(b, a, equal_var=False, alternative="two-sided")
    mean, sd = statistics.mean(delta), statistics.stdev(delta)
    half = float(t.ppf(0.975, len(SEEDS) - 1)) * sd / math.sqrt(len(SEEDS))
    wins, losses = sum(d < 0 for d in delta), sum(d > 0 for d in delta)
    report["paired"] = dict(
        mean_ms=mean,
        sd_ms=sd,
        ci95_ms=[mean - half, mean + half],
        median_ms=statistics.median(delta),
        percent=100 * mean / statistics.mean(a),
        wins=wins,
        ties=len(SEEDS) - wins - losses,
        t=float(paired.statistic),
        p=float(paired.pvalue),
        welch_t=float(welch.statistic),
        welch_p=float(welch.pvalue),
        sign_p=float(binomtest(wins, wins + losses, alternative="greater").pvalue) if wins + losses else 1,
        ab_ms=statistics.mean(d for s,d in zip(SEEDS, delta) if DIRECTIONS[s] == "AB"),
        ba_ms=statistics.mean(d for s,d in zip(SEEDS, delta) if DIRECTIONS[s] == "BA"),
        block_pair_delta_ms=[statistics.mean(records["cand",s]["ms"] - records["base",s]["ms"] for s in cluster) for _,cluster in ORDER[::2]],
        mean_loss_diff=statistics.mean(dnll),
        equal_losses=dnll.count(0.0),
    )
    return report


def run(root, save=False):
    records = audit(root)
    report = analyze(records)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(payload, end="")
    if save:
        (root / "statistics.json").write_text(payload)
        with (root / "pairs.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("seed order base_ms cand_ms delta_ms base_nll cand_nll delta_nll".split())
            for s in SEEDS:
                a, b = records["base", s], records["cand", s]
                w.writerow(
                    [
                        s,
                        DIRECTIONS[s],
                        a["ms"],
                        b["ms"],
                        b["ms"] - a["ms"],
                        a["nll"],
                        b["nll"],
                        b["nll"] - a["nll"],
                    ]
                )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.save)
