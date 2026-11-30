# Tight-A Cascade, Fused Equalizer-Decay, Sharded Tail Shipping, and Fused Sampled-Softmax Gather Statistics

## Summary

Discovered and verified via autoresearch at [Numaro.tech](https://numaro.tech).

This PR combines four minimal changes on top of Track 1 `master` (`4ea6b93`):

1. **Tight-A 4-step / 3-step ANVIL whitening cascade (`anvil.py`).** Replaces
   the 6-step Frobenius-bounded ANVIL cascade (18 BF16 matmuls) with a 4-step
   Tight-A cascade (12 matmuls, `-33%`) on `vo_bank` and `mlp_bank`, and a
   3-step Tight-A cascade (9 matmuls, `-50%`) on `qk_bank`, using the tighter
   spectral bound `1.01 * sqrt(min(||A||_F, ||A||_inf))` computed directly on
   the already-formed Gram matrix `A` (zero extra matmuls).
2. **Fused FP32 equalizer + cautious decay update (`anvil.py`).** Fuses
   `_rail_equalizer` and `_sign_aligned_decay_update` into a single compiled
   FP32 kernel (`_fused_rail_eq_decay_update`), eliminating one full HBM
   round-trip of `v_chunk`.
3. **Sharded pre-gather tail decontraction & pipelined async shipping (`tail_average.py`).**
   Computes pre- and post-ship squared Frobenius norms on each rank's `1/8`
   shard via a single small `all_reduce`, rescales each `1/8` shard in place,
   and launches all `all_gather_into_tensor` calls asynchronously in parallel
   (`~-135ms`, bit-equivalent math).
4. **Fused dual-FP8 sampled-softmax gather+transpose (`sampled_softmax.py`)**
   plus **1,112 scheduled iterations** (`config.py`, `-10` steps).

- GPUs: 8x H100 SXM (80GB HBM3, NVSwitch)
- PyTorch: `2.10.0+cu128`
- Triton: `3.6.0`
- CUDA: `12.8`
- runs: `6` (seeds 0..5)

## Statistics

| metric | value |
| --- | ---: |
| mean val loss | 3.2780333333 |
| val loss sample std | 0.0012094076 |
| one-sided p vs 3.28 | 0.0052485426 |
| mean train time | 39.841500 s |
| train time sample std | 0.032036 s |
| median train time | 39.834 s |
| train time range | 39.804-39.894 s |

Losses:

```python
[3.2773, 3.2779, 3.2799, 3.2790, 3.2766, 3.2775]
```

Times:

```python
[39.862, 39.822, 39.838, 39.894, 39.804, 39.829]
```

Calculation snippet:

```python
import scipy.stats
import torch

losses = [3.2773, 3.2779, 3.2799, 3.2790, 3.2766, 3.2775]
times = [39.862, 39.822, 39.838, 39.894, 39.804, 39.829]

print("p=%.10f" % scipy.stats.ttest_1samp(losses, 3.28, alternative="less").pvalue)
print("losses:", torch.std_mean(torch.tensor(losses, dtype=torch.float64)))
print("time:", torch.std_mean(torch.tensor(times, dtype=torch.float64)))
```

## Vs Baseline

Baseline (warm cache, `n=3`, 1,122 scheduled steps):

- mean val loss: `3.2761666667`
- one-sided p vs `3.28`: `0.0095134854`
- mean train time: `40.386667 s`

This PR (`n=6`, 1,112 scheduled steps):

- mean val loss: `3.2780333333`
- one-sided p vs `3.28`: `0.0052485426`
- mean train time: `39.841500 s`

Delta:

- train time: `-0.545167 s`
- relative train time: `-1.349868%`
- speedup: `1.01368339x`
- val loss: `+0.0018666667`

Statistical comparison:

- Welch p-value candidate loss vs baseline loss: `0.0479577`
- Welch t-statistic candidate time vs baseline time: `37.457`
- Welch p-value candidate time vs baseline time: `4.76e-09`
- slowest candidate run: `39.894 s`
- fastest baseline run: `40.375 s`

### Equivalent-Loss / Zero-Step-Cut Ablation (Rule #2 Verification)

Before reducing `num_scheduled_iterations` from `1122` to `1112`, the
optimizer + systems changes alone save `~0.30 s` at equal or better validation
loss on the same 8xH100 node (and independently verified across 3 paired seeds
on 8xH200 SXM: `3.27667 ± 0.00102` vs baseline `3.27710 ± 0.00200` at 1,122 steps):

- `TightA4 (vo/mlp) + TightA3 (qk) + FusedEq` (1,122 steps, seed 0): `val_loss=3.27540` (vs seed-0 baseline `3.27910`), `-0.166 s` pure loop time.
- Sharded pre-gather `TailAverages.ship()` (1,122 steps, zero ML change): `-0.136 s` post-loop time (`445 ms` vs `581 ms`).
- Fused dual-FP8 sampled-softmax gather (zero ML change): `-0.015 ms/step` (`~-15 ms` over run).
