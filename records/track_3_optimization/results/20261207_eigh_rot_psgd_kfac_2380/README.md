# Exact-eigh SOAP + PSGD-Kron + token K-FAC + head polar, 2380 steps

## Result

Eight consecutive fixed H200 seeds (`0–7`) pass Track 3 at **2380 optimizer steps**.

The score is:

`margin = (3.28 - mean_loss) * sqrt(number_of_seeds)`

| Step | Seeds | Mean loss | Margin | Required margin | Result |
|---:|---:|---:|---:|---:|:---|
| 2375 | 8 | 3.27871750 | 0.00362746 | 0.00400000 | fail |
| 2380 | 8 | 3.27834625 | 0.00467751 | 0.00400000 | pass |

The maximum passing mean for 8 seeds is `3.27858579`, so the measured
mean clears it by `0.00023954` (`sd = 0.00139`; at step 2400, mean is
`3.27691750`, margin `0.00871863`).

Per-seed results are in `summary.tsv`. Raw logs are `H200_seed0.txt` through
`H200_seed7.txt`. These are consecutive seeds 0–7, evaluated on the same
five-step validation grid from step 2370 through 2420. All 8 runs are included.
`python3 claim_stats.py` recomputes every statistic directly from the logs and
verifies that each log embeds `train_gpt_eigh_rot_psgd_kfac_2380.py` byte for
byte.

Against prior open and accepted Track 3 results using the pairwise step-adjusted
rule (`0.0045` val loss per 100 steps, threshold `0.004`):

- vs [PR #408](https://github.com/KellerJordan/modded-nanogpt/pull/408) (open, 2425 steps, `mean = 3.27875`, `n = 16`): `0.00561` (`-45` steps)
- vs PR #408 v1 (open, 2430 steps, `mean = 3.27895`, `n = 16`): `0.00659` (`-50` steps)
- vs [PR #395](https://github.com/KellerJordan/modded-nanogpt/pull/395) (open, 2450 steps, `mean = 3.27888`, `n = 39`): `0.00949` (`-70` steps)
- vs [PR #384](https://github.com/KellerJordan/modded-nanogpt/pull/384) (open, 2540 steps, `mean = 3.27880`, `n = 14`): `0.01727` (`-160` steps)
- vs [PR #398](https://github.com/KellerJordan/modded-nanogpt/pull/398) (open, 2635 steps, `mean = 3.27888`, `n = 16`): `0.02773` (`-255` steps)
- vs Record #46 (accepted, 2690 steps, `mean = 3.27833`, `n = 8`): `0.02786` (`-310` steps)

## Method

The trainer builds on the 2425-step ESS-memory + isotropic-init setup in
PR #408. All five changes activate only in the cooldown phase (`step >= 1400`),
leaving steps `0..1399`, the dataloader, and the `GPT` model definition
unchanged.

**Exact-`eigh` SOAP basis + doubly-stochastic second-moment transport.** From
step 1400, replace SOAP's 1-step QR power iteration (`soap_basis_qr`, which
only permuted `exp_avg_sq`) with an exact `eigh` basis refresh every 2 steps
(`soap_eigenbasis`). At each refresh, let `R_r = Qr_old.T @ Qr_new` and
`R_c = Qc_old.T @ Qc_new`, and transport the second moment via
`exp_avg_sq <- (R_r * R_r).T @ exp_avg_sq @ (R_c * R_c)`.

**Three-stage curvature cascade (`SOAP -> PSGD-Kron -> Shampoo`).** From step
1400, insert an upper-triangular Lie-group Kronecker whitener `(Q_L, Q_R)`
(`PSGD_LR = 0.05`) between SOAP and coupled-Newton-Schulz Shampoo, updated on
the temporal residual and applied to both the update direction and residual
before `shampoo_update`.

**Basis-consistent token-level K-FAC.** From step 1400, attach a lightweight
`autograd.Function` (`_KFACLinearFn`, via `types.MethodType` so `GPT` stays
untouched, with `all_reduce` across ranks when `world_size > 1`) that
accumulates token-subsampled (`stride = 4`) input covariances `X.T @ X` and
backprop covariances `G.T @ G` across microbatches, trace-matches them, and
blends `0.70` into raw-basis SOAP (`row_gg`, `col_gg`) and `0.20` into
post-PSGD Shampoo (`shp_left`, `shp_right`).

**Output-head polar conditioning + step-1 eigenbasis refresh.** From step 1400,
`HeadEigenAdam` refreshes its `768x768` right-covariance eigenbasis every step
(down from every 8 steps) and blends the rotated head update `U` (`0.75`)
toward its exact right-polar factor `U (U.T @ U)^{-1/2}`, restoring Frobenius
norm.

**Phase-aligned Tail-EMA and anchor window.** Shift `TAILEMA_START`
(`2040 -> 1960`) and `ANCHOR_START` (`2100 -> 2020`) by `-80` steps to align
with PR #408's phase advance, with `TAILEMA_TAU = 75`, `ANCHOR_GAMMA = 0.80`,
and `TAILEMA_LAMBDA_EMBED = 0.35`.

The submitted trainer SHA-256 is
`910e48d51515c192a51e0ecc469e210cc44d614d3508272ed84441b59ca6b6ce`.
Each raw log embeds this exact source. Runs used one NVIDIA H200 with PyTorch
`2.11.0+cu128`, batch size 524,288 tokens, and one forward-backward pass per
step.

## Reproduce

```bash
STOP_STEP=2420 torchrun --standalone --nproc_per_node=1 \
  records/track_3_optimization/results/20261207_eigh_rot_psgd_kfac_2380/train_gpt_eigh_rot_psgd_kfac_2380.py \
  --seed 0
```
