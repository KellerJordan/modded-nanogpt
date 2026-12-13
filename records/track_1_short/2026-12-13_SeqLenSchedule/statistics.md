# Statistics

One 8xH100 80GB HBM3 node (driver 595.112.07), PyTorch 2.10.0+cu128, one session (2026-12-12 22:24 UTC to 2026-12-13 01:41 UTC).
12 rounds; round r runs the three arms with `TRAIN_SEED=r`, and the arm order rotates each round. All 36 runs count; none diverged.

| folder | code | steps | n | val loss (mean ± sd) | one-sided p (mean < 3.28) | time s (mean ± sd) |
|---|---|---:|---:|---|---:|---|
| `this_pr/` | this PR (code defaults) | 1175 | 12 | 3.27717 ± 0.00237 | 8.1e-04 | 40.207 ± 0.030 |
| `baseline/` | record #92 @ 4ea6b93 | 1194 | 12 | 3.27637 ± 0.00129 | 4.9e-07 | 41.049 ± 0.070 |
| `step_cut/` | record #92, `NUM_SCHEDULED_ITERATIONS=1103` | 1175 | 12 | 3.28078 ± 0.00273 | 8.3e-01 | 40.392 ± 0.030 |

Paired by seed (12 pairs, one-sided paired t-test):

| comparison | Δ time (s) | faster in | p | Δ val loss | lower in | p |
|---|---:|---:|---:|---:|---:|---:|
| this PR − record #92 | −0.842 (−2.05 %) | 12/12 | 1.2e-13 | +0.00079 | 5/12 | 0.94 (not lower) |
| this PR − step cut (both 1175 steps) | −0.185 | 12/12 | 3.9e-08 | −0.00361 | 12/12 | 4.6e-09 |

## Per run

| seed | record #92 log | loss | time (s) | this PR log | loss | time (s) | step cut log | loss | time (s) |
|---:|---|---:|---:|---|---:|---:|---|---:|---:|
| 1 | `bc115277` | 3.2758 | 41.090 | `7a286d65` | 3.2756 | 40.272 | `cc5f8b57` | 3.2801 | 40.343 |
| 2 | `192af39c` | 3.2771 | 41.038 | `ee814c06` | 3.2773 | 40.252 | `e87f28d9` | 3.2805 | 40.414 |
| 3 | `2cb100ae` | 3.2763 | 41.002 | `4cdae14a` | 3.2761 | 40.205 | `33016cd8` | 3.2802 | 40.373 |
| 4 | `7425956b` | 3.2761 | 41.048 | `2fe1ab9e` | 3.2757 | 40.190 | `9eaff494` | 3.279 | 40.363 |
| 5 | `218b1463` | 3.2735 | 41.012 | `890c6e18` | 3.2736 | 40.194 | `2a7e6823` | 3.2774 | 40.424 |
| 6 | `a12127c3` | 3.2771 | 41.021 | `12fc0efe` | 3.2787 | 40.181 | `92160186` | 3.281 | 40.406 |
| 7 | `ad9f24bf` | 3.2759 | 41.005 | `3962d75b` | 3.2777 | 40.197 | `777270f2` | 3.2808 | 40.385 |
| 8 | `326d2df6` | 3.2756 | 41.056 | `4ef9e145` | 3.2755 | 40.221 | `2e0ddf95` | 3.2785 | 40.380 |
| 9 | `0d76250e` | 3.2767 | 41.051 | `31384b35` | 3.2781 | 40.171 | `bd2fa950` | 3.2814 | 40.450 |
| 10 | `71ec73b2` | 3.2787 | 40.991 | `dca10562` | 3.2782 | 40.185 | `c13adbc9` | 3.2828 | 40.376 |
| 11 | `7fda8ccc` | 3.2778 | 41.254 | `add981a1` | 3.2831 | 40.200 | `5f0255d6` | 3.2882 | 40.418 |
| 12 | `afad1296` | 3.2759 | 41.020 | `61232726` | 3.2764 | 40.215 | `4b462fa4` | 3.2794 | 40.372 |

```python
import scipy.stats
import torch

losses = [3.2756, 3.2773, 3.2761, 3.2757, 3.2736, 3.2787, 3.2777, 3.2755, 3.2781, 3.2782, 3.2831, 3.2764]
times = [40.272, 40.252, 40.205, 40.19, 40.194, 40.181, 40.197, 40.221, 40.171, 40.185, 40.2, 40.215]
baseline_times = [41.09, 41.038, 41.002, 41.048, 41.012, 41.021, 41.005, 41.056, 41.051, 40.991, 41.254, 41.02]  # record #92, same node, same seeds

print("p=%.4f" % scipy.stats.ttest_1samp(losses, 3.28, alternative="less").pvalue)
# p=0.0008
print("losses:", torch.std_mean(torch.tensor(losses)))
print("time:", torch.std_mean(torch.tensor(times)))
print("paired time p=%.1e" % scipy.stats.ttest_rel(times, baseline_times, alternative="less").pvalue)
# paired time p=1.2e-13
```
