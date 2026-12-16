# Statistics

8 nodes of 8xH100 80GB HBM3 (SXM, driver 580.178.04), PyTorch 2.10.0+cu128 (`requirements.txt`).
8 rounds; round `r` ran `baseline/` and `this_pr/` once each on one exclusive node, with the arm order alternating each round (odd rounds: baseline first; even rounds: this PR first). All runs are unseeded, like record #18. All 16 runs count; none diverged.

| folder | code | steps | n | val loss (mean ± sd) | one-sided p (mean < 2.92) | time s (mean ± sd) |
|---|---|---:|---:|---|---:|---|
| `this_pr/` | this PR (`train_gpt.py`, no env vars) | 4740 | 8 | 2.91855 ± 0.00054 | 6.5e-05 | 1027.593 ± 5.302 |
| `baseline/` | record #18 (#188) + pinned FA3 loader | 4740 | 8 | 2.91721 ± 0.00079 | 1.1e-05 | 1054.115 ± 3.429 |

Paired by node (8 pairs, one-sided paired t-test for time):

| comparison | Δ time (s) | faster in | p | Δ val loss | lower in | p |
|---|---:|---:|---:|---:|---:|---:|
| this PR − record #18 (all 8 nodes) | −26.523 (−2.52 %) | 8/8 | 1.3e-08 | +0.00134 | 1/8 | 1.00 (not lower) |
| sensitivity: exclude round 6 (n = 7) | −27.492 | 7/7 | 1.5e-11 | — | — | — |
| sensitivity: subtract 9.97 s stall in round 6 (n = 8) | −27.769 | 8/8 | 6.2e-12 | — | — | — |

## Per run

| round | node | order | record #18 log | loss | time (s) | this PR log | loss | time (s) | Δ time (s) |
|---:|---|---|---|---:|---:|---|---:|---:|---:|
| 1 | `node-1` | baseline, PR | `cac97e2b` | 2.9181 | 1057.100 | `a8be4095` | 2.9179 | 1029.207 | −27.893 |
| 2 | `node-6` | PR, baseline | `e293f063` | 2.9161 | 1049.969 | `40be6757` | 2.9185 | 1023.109 | −26.860 |
| 3 | `node-7` | baseline, PR | `91a5e1a4` | 2.9170 | 1053.068 | `257240dc` | 2.9184 | 1026.746 | −26.322 |
| 4 | `node-2` | PR, baseline | `73b3747d` | 2.9179 | 1054.158 | `a0e72deb` | 2.9187 | 1026.342 | −27.816 |
| 5 | `node-4` | baseline, PR | `8808e098` | 2.9165 | 1051.954 | `4278d851` | 2.9179 | 1024.125 | −27.829 |
| 6 | `node-8` | PR, baseline | `ea72f0be` | 2.9166 | 1058.591 | `8621e303` | 2.9192 | 1038.857 | −19.734 (stall) |
| 7 | `node-3` | baseline, PR | `0d3df5d7` | 2.9182 | 1057.939 | `383ca94c` | 2.9184 | 1029.977 | −27.962 |
| 8 | `node-5` | PR, baseline | `3049a3cf` | 2.9173 | 1050.142 | `2cabcd80` | 2.9194 | 1022.377 | −27.765 |

```python
import scipy.stats
import torch

losses = [2.9179, 2.9185, 2.9184, 2.9187, 2.9179, 2.9192, 2.9184, 2.9194]
times = [1029.207, 1023.109, 1026.746, 1026.342, 1024.125, 1038.857, 1029.977, 1022.377]
baseline_times = [1057.100, 1049.969, 1053.068, 1054.158, 1051.954, 1058.591, 1057.939, 1050.142]  # record #18, same nodes, same order

print("p=%.2e" % scipy.stats.ttest_1samp(losses, 2.92, alternative="less").pvalue)
# p=6.53e-05
print("losses:", torch.std_mean(torch.tensor(losses)))
print("time:", torch.std_mean(torch.tensor(times)))
print("paired time p=%.1e" % scipy.stats.ttest_rel(times, baseline_times, alternative="less").pvalue)
# paired time p=1.3e-08
```
