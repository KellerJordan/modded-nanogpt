# Baseline Statistics

## Summary

Warm-cache `master` (`4ea6b93`) baseline runs on the same 8xH100 SXM node for the
Tight-A cascade, fused equalizer-decay, sharded tail shipping, and fused
sampled-softmax gather comparison.

(An initial cold-cache seed-0 run on the fresh node recorded `val_loss=3.2791`,
`train_time=40.807s` and is excluded from the warm-cache timing baseline below so
the baseline-vs-PR timing comparison is strictly warm-to-warm.)

- GPUs: 8x H100 SXM (80GB HBM3, NVSwitch)
- PyTorch: `2.10.0+cu128`
- Triton: `3.6.0`
- CUDA: `12.8`
- runs: `3` (warm cache, seeds 1, 2, 3)

## Statistics

| metric | value |
| --- | ---: |
| mean val loss | 3.2761666667 |
| val loss sample std | 0.0009291573 |
| one-sided p vs 3.28 | 0.0095134854 |
| mean train time | 40.386667 s |
| train time sample std | 0.011060 s |
| median train time | 40.388 s |
| train time range | 40.375-40.397 s |

Losses:

```python
[3.2754, 3.2772, 3.2759]
```

Times:

```python
[40.388, 40.375, 40.397]
```

Calculation snippet:

```python
import scipy.stats
import torch

losses = [3.2754, 3.2772, 3.2759]
times = [40.388, 40.375, 40.397]

print("p=%.10f" % scipy.stats.ttest_1samp(losses, 3.28, alternative="less").pvalue)
print("losses:", torch.std_mean(torch.tensor(losses, dtype=torch.float64)))
print("time:", torch.std_mean(torch.tensor(times, dtype=torch.float64)))
```
