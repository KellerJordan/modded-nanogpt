# Delayed attention windows for GPT-2 Medium

On eight H100s, the candidate averaged 843.121 seconds and
2.91750461 validation loss over eight confirmation runs. A one-sided one-sample
t-test against 2.92 gave p = 1.02315e-06. The one-sided 99% upper
confidence bound on mean loss was 2.91803168. We used all eight
preselected seeds (820–827) and alternated run order.

The paired control (#261 with the #335 fix) averaged 857.805 seconds and
2.91637418 loss. The mean time reduction was 1.712%.
The candidate saved 14.684 seconds on average and was faster in 8 of 8 pairs.
The paired 95% confidence interval for mean time saved was [14.090, 15.278] seconds.
The change in mean loss relative to that control was +0.00113043.

## Method and attribution

We build on [MUDD Medium #261](https://github.com/KellerJordan/modded-nanogpt/pull/261),
including its Triton kernels, and apply [#335](https://github.com/KellerJordan/modded-nanogpt/pull/335)
to avoid overlapping key assignments in both MUDD arms.
Inspired by [#427](https://github.com/KellerJordan/modded-nanogpt/pull/427), we delay the window
expansions while preserving the 3, 7, 11, 13 YaRN path. The twelve long-window sizes are
3, 3, 3, 3, 7, 7, 7, 11, 11, 13, 19, 27. The final 368 training steps use the evaluation
windows of 11 and 27 blocks. Warmup covers batch and MTP transitions even when the
attention span stays fixed. Both 4,150-step arms use 1,905,262,592 training targets
and the usual 10,485,760 validation targets. The upstream training timer excludes validation.

## Additional controls

On a single host, seeds 802 and 803 ran the four arms in opposite orders.
Our rerun of Record 18 used the trainer from the two [archived logs](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-12-31_BulkSmallTrackTransfer)
with the same staged FA3 build, an explicit seed and extra logging precision. It
averaged 1049.163 s and 2.91671777 loss.
The delayed schedule on that host averaged 848.969 s and
2.91744709. The 19.08% time reduction includes
the prior work in #261. The paired comparison above isolates the schedule change.

At a similar time budget, rescheduling the control to
4,084 steps gave 850.708 s and 2.91801894.
These eight exploratory logs were excluded from the confirmation test.
The short run is an approximate equal-time comparison.

## Reproduction

Follow the repository CUDA 13 and PyTorch 2.10 cu128 setup. From the repository root run

```sh
python data/cached_fineweb10B.py 28
T2_SEED=820 torchrun --standalone --nproc_per_node=8 train_gpt_medium.py
```

Use seeds 820 through 827. Apply [safe_base.patch](safe_base.patch) with `git apply`
in a separate checkout for the paired control. Run the control first on even seeds
and the candidate first on odd seeds, on the same host within each pair.
For the two exploratory runs use seeds 802 and 803. Apply [short.patch](short.patch)
directly to a fresh candidate checkout for the 4,084-step control.
To reproduce the archived Record 18 comparison from the root of this branch, run

```sh
python - <<'PY'
from pathlib import Path
log = Path("records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/354be270-7d41-44b7-8064-f040923f024f.txt").read_bytes()
Path("record18.py").write_bytes(log.split(b"=" * 100, 1)[0])
PY
git apply records/track_2_medium/2026-12-22_DelayedWindowsMedium/record18.patch
T2_SEED=802 torchrun --standalone --nproc_per_node=8 record18.py
```

Each log starts with the executed source.
Measured scripts used a locally staged FA3 package. The public entry point loads the same
pinned build via kernels and checks the same binary digest. It supplies defaults for
the seed and logging label. The training and validation loops are unchanged.

Run this analysis in the record directory with SciPy installed to recompute the
confirmation result directly from the final validation lines.

```python
from pathlib import Path
import re
from statistics import mean, stdev
from scipy.stats import sem, t, ttest_1samp

def read(arm):
    values = []
    for seed in range(820, 828):
        text = Path(f"{seed}_{arm}.txt").read_text()
        (loss, ms), = re.findall(r"^step:4150/4150 val_loss:([0-9.]+) train_time:(\d+)ms", text, re.M)
        values.append((float(loss), int(ms) / 1000))
    return zip(*values)

control_loss, control_s = read("safe_base")
loss, seconds = read("safe_candidate")
print("control", mean(control_loss), mean(control_s))
print("candidate", mean(loss), stdev(loss), mean(seconds), stdev(seconds))
print("fraction saved", 1 - mean(seconds) / mean(control_s))
saved = [b - c for b, c in zip(control_s, seconds, strict=True)]
print("paired seconds saved", mean(saved), t.interval(.95, len(saved)-1, loc=mean(saved), scale=sem(saved)))
print("loss upper 99%", mean(loss) + t.ppf(.99, len(loss)-1) * sem(loss))
print("p", ttest_1samp(loss, 2.92, alternative="less").pvalue)
```

We developed and tested this schedule as part of the *Convex and Nonlinear Optimization*
(凸优化与非线性优化) course at the Shanghai Innovation Institute (SII, 上海创智学院).
Codex assisted with implementation and analysis.

| Seed | Arm | Steps | Seconds | Validation loss | Evidence |
|---|---|---:|---:|---:|---|
| 802 | safe_base | 4150 | 864.950 | 2.91645098 | [log](802_safe_base.txt) |
| 802 | safe_candidate | 4150 | 848.495 | 2.91803217 | [log](802_safe_candidate.txt) |
| 802 | short | 4084 | 850.402 | 2.91804981 | [log](802_short.txt) |
| 802 | record18 | 4740 | 1048.708 | 2.91799331 | [log](802_record18.txt) |
| 803 | record18 | 4740 | 1049.618 | 2.91544223 | [log](803_record18.txt) |
| 803 | short | 4084 | 851.015 | 2.91798806 | [log](803_short.txt) |
| 803 | safe_candidate | 4150 | 849.443 | 2.91686201 | [log](803_safe_candidate.txt) |
| 803 | safe_base | 4150 | 864.109 | 2.91590786 | [log](803_safe_base.txt) |
| 820 | safe_base | 4150 | 856.966 | 2.91566133 | [log](820_safe_base.txt) |
| 820 | safe_candidate | 4150 | 841.569 | 2.91687131 | [log](820_safe_candidate.txt) |
| 821 | safe_candidate | 4150 | 841.782 | 2.91739893 | [log](821_safe_candidate.txt) |
| 821 | safe_base | 4150 | 855.337 | 2.91719389 | [log](821_safe_base.txt) |
| 822 | safe_base | 4150 | 864.805 | 2.91594911 | [log](822_safe_base.txt) |
| 822 | safe_candidate | 4150 | 849.213 | 2.91709161 | [log](822_safe_candidate.txt) |
| 823 | safe_candidate | 4150 | 850.178 | 2.91789007 | [log](823_safe_candidate.txt) |
| 823 | safe_base | 4150 | 865.021 | 2.91644883 | [log](823_safe_base.txt) |
| 824 | safe_base | 4150 | 856.868 | 2.91612005 | [log](824_safe_base.txt) |
| 824 | safe_candidate | 4150 | 841.778 | 2.91777563 | [log](824_safe_candidate.txt) |
| 825 | safe_candidate | 4150 | 842.323 | 2.91841102 | [log](825_safe_candidate.txt) |
| 825 | safe_base | 4150 | 856.280 | 2.91687036 | [log](825_safe_base.txt) |
| 826 | safe_base | 4150 | 853.551 | 2.91636920 | [log](826_safe_base.txt) |
| 826 | safe_candidate | 4150 | 839.310 | 2.91719890 | [log](826_safe_candidate.txt) |
| 827 | safe_candidate | 4150 | 838.814 | 2.91739941 | [log](827_safe_candidate.txt) |
| 827 | safe_base | 4150 | 853.609 | 2.91638064 | [log](827_safe_base.txt) |
