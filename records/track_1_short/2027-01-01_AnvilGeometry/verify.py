"""Check all held-out launches and recompute the paired results from the logs."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t, ttest_1samp, ttest_rel

root = Path(__file__).resolve().parent
lock = json.loads((root / "lock.json").read_text())
summary = json.loads((root / "summary.json").read_text())


def load(group):
    folder = root / group
    plan = (folder / "plan.json").read_bytes()
    assert hashlib.sha256(plan).hexdigest() == lock["plans"][group]
    rows = {}
    for i, block in enumerate(json.loads(plan)):
        log = (folder / (block.get("label", f"solo{i}") + ".log")).read_text()
        entries = re.findall(
            r"^SCREEN_BEGIN .*?^SCREEN_RESULT [^\n]+\n", log, re.DOTALL | re.MULTILINE
        )
        assert "".join(entries) == log
        trials = block.get("settings", [block])
        for text, trial in zip(entries, trials, strict=True):
            row = json.loads(text.splitlines()[-1].split(" ", 1)[1])
            assert row["env"] == json.loads(text.splitlines()[0].split(" ", 1)[1])
            if group != "solo":
                assert row["env"] == trial
            steps = block["steps"]
            assert row["source"] == block["source"] and row["steps"] == steps
            assert row["seed"] == trial["seed"]
            assert row["tokens"] == {1495: 409993216, 1463: 401342464}[steps]
            assert (
                f"step:{steps}/{steps} val_loss:{row['nll']:.7f} train_time:{row['ms']}ms"
                in text
            )
            key = row["source"], row["seed"]
            assert key not in rows
            rows[key] = row
    return rows


def check(name, baseline, geo, source="native"):
    seeds = list(range(19101, 19105) if name == "solo" else range(19001, 19017))
    with (root / (name + ".csv")).open() as f:
        pairs = list(csv.DictReader(f))
    assert [int(p["seed"]) for p in pairs] == seeds
    stats = summary[name]
    times = []
    for arm, prefix, rows, label in [
        ("ref", "base", baseline, source),
        ("geo", "geo", geo, "candidate"),
    ]:
        logs = [rows[label, seed] for seed in seeds]
        ms = [r["ms"] for r in logs]
        loss = [r["nll"] for r in logs]
        assert ms == [int(p[prefix + "_ms"]) for p in pairs]
        assert loss == [float(p[prefix + "_loss"]) for p in pairs]
        pval = ttest_1samp(loss, 3.28, alternative="less").pvalue
        assert math.isclose(pval, stats[arm]["p"], abs_tol=1e-12)
        assert mean(loss) == stats[arm]["loss"] and mean(ms) == stats[arm]["ms"]
        times.append(ms)
    saved = [a - b for a, b in zip(*times)]
    assert saved == [int(p["saved_ms"]) for p in pairs]
    margin = t.ppf(0.975, len(saved) - 1) * stdev(saved) / math.sqrt(len(saved))
    assert mean(saved) == stats["saved_ms"]["mean"]
    for x, y in zip(
        stats["saved_ms"]["ci95"], [mean(saved) - margin, mean(saved) + margin]
    ):
        assert math.isclose(x, y, abs_tol=1e-8)
    ptime = ttest_rel(*times, alternative="greater").pvalue
    assert math.isclose(ptime, stats["p_faster"], rel_tol=1e-6)
    print(
        f"{name}: {len(seeds)} pairs, {mean(saved):+.3f} ms saved, candidate NLL {mean(loss):.7f}, p={pval:.6g}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    primary, controls, solo = map(load, ("primary", "controls", "solo"))
    assert (len(primary), len(controls), len(solo)) == (32, 32, 8)
    check("primary", primary, primary)
    check("step", controls, primary)
    check("rate", controls, primary, "rates")
    check("solo", solo, solo)
