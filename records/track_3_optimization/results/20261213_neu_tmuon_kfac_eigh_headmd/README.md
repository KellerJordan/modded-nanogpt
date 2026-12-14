# Exact-eigh SOAP + D-space token K-FAC + lm_head MD decoupling, 2280 steps

## Result

Sixteen consecutive fixed H200 seeds (`0–15`) pass Track 3 at **2280 optimizer steps**.

The score is:

`margin = (3.28 - mean_loss) * sqrt(number_of_seeds)`

| Step | Seeds | Mean loss | Margin | Required margin | Result |
|---:|---:|---:|---:|---:|:---|
| 2275 | 16 | 3.27929063 | 0.00283750 | 0.00400000 | fail |
| 2280 | 16 | 3.27891313 | 0.00434750 | 0.00400000 | pass |
| 2285 | 16 | 3.27855188 | 0.00579250 | 0.00400000 | pass |
| 2290 | 16 | 3.27820125 | 0.00719500 | 0.00400000 | pass |

The maximum passing mean for 16 seeds is `3.27900000`, so the measured
mean at step 2280 clears it by `0.00008688` (`sd = 0.00118`, one-sided
`t = -3.701`, `p = 0.0011`; at step 2285, mean is `3.27855188`, margin
`0.00579250`, and at step 2290, mean is `3.27820125`, margin `0.00719500`).

Per-seed results are in `summary.tsv`. Raw logs are `H200_seed0.txt` through
`H200_seed15.txt`. These are consecutive seeds 0–15, evaluated on the same
five-step validation grid from step 2250 through 2290. All 16 runs are included.
`python3 claim_stats.py` recomputes every statistic directly from the logs and
verifies that each log embeds `train_gpt_neu_tmuon_kfac_eigh_headmd.py` byte for
byte.

Against prior open and accepted Track 3 results using the pairwise step-adjusted
rule (`0.0045` val loss per 100 steps, threshold `0.004`):

- vs [PR #420](https://github.com/KellerJordan/modded-nanogpt/pull/420) (open, 2310 steps, `mean = 3.27856`, `n = 16`): `0.00283` (`-30` steps; `0.00321` at 2285, `0.00357` at 2290)
- vs [PR #419](https://github.com/KellerJordan/modded-nanogpt/pull/419) (open, 2380 steps, `mean = 3.27835`, `n = 8`): `0.00908` (`-100` steps)
- vs [PR #408](https://github.com/KellerJordan/modded-nanogpt/pull/408) (open, 2425 steps, `mean = 3.27875`, `n = 16`): `0.01800` (`-145` steps)
- vs [PR #395](https://github.com/KellerJordan/modded-nanogpt/pull/395) (open, 2450 steps, `mean = 3.27888`, `n = 39`): `0.02566` (`-170` steps)
- vs [PR #384](https://github.com/KellerJordan/modded-nanogpt/pull/384) (open, 2540 steps, `mean = 3.27880`, `n = 14`): `0.03166` (`-260` steps)
- vs [PR #398](https://github.com/KellerJordan/modded-nanogpt/pull/398) (open, 2635 steps, `mean = 3.27888`, `n = 16`): `0.04509` (`-355` steps)
- vs Record #46 (accepted, 2690 steps, `mean = 3.27833`, `n = 8`): `0.04126` (`-410` steps)

## Method

The trainer builds on the 2310-step `MuonHMDKLS` + `AuxAdamW` stack in
PR #420. All changes activate only in the cooldown phase (`step >= 1200`),
leaving steps `0..1199`, the dataloader, and the `GPT` model definition
unchanged.

**Exact-`eigh` SOAP basis + doubly-stochastic second-moment transport.** From
step 1200, replace SOAP's 1-step QR power iteration with a symmetrized exact
`eigh` basis refresh every 2 steps (`_soap_eigh`, with `1e-6 * mean_diag * I`
regularization and `float64` fallback). At each refresh, let
`R_l = Q_l_old.T @ Q_l_new` and `R_r = Q_r_old.T @ Q_r_new`, and transport the
second moment via `soap_v <- ((R_l * R_l).T @ soap_v @ (R_r * R_r)).clamp_min_(0)`.

**D-space token-level K-FAC + longer cooldown curvature memory.** From step
1200, attach a lightweight `autograd.Function` (`_KFACLinearFn`, via
`types.MethodType` so `GPT` stays untouched, with `all_reduce` across ranks when
`world_size > 1`) that accumulates token-subsampled (`stride = 4`) input
covariances `X.T @ X` and backprop covariances `G.T @ G` across microbatches,
maps them into the MD direction space (`g_r * S * g_r^T`, `g_c * A * g_c^T`),
trace-matches them, and blends `0.70` into SOAP (`soap_l`, `soap_r`) and `0.25`
into KL-Shampoo (`sa`, `sb`), while raising both curvature EMA betas from `0.90`
to `0.95`.

**Output-head (`lm_head`) two-sided MD decoupling + activation K-FAC + polar
conditioning.** From step 1200, factor `model.proj.weight` (`50304 x 768`) as
`W = diag(g_r) D diag(g_c)` with split softplus gain learning rates
(`HEAD_MD_GLR_R = 0.020` for the 50k sparse vocabulary rows, `HEAD_MD_GLR_C =
0.055` for the 768 dense hidden columns), blend token activation K-FAC
(`0.70`, `all_reduce` synced across ranks) into the right covariance, refresh
its `768 x 768` eigenbasis every step (down from every 8 steps), and blend the
update (`0.75`) toward its exact right-polar factor.

**Token-embedding eigen-Adam + polar conditioning.** From step 1200, run
`model.embed.weight` in its `768 x 768` right-covariance eigenbasis (refreshed
every 2 steps), blend updates (`0.75`) toward the right-polar factor, and read
the FP32 embedding master directly into `tail_ema` and `anchor_ema`.

**Sharper tail readout.** Advance `TAIL_START` (`2143 -> 2060`), tighten
`TAIL_TAU` (`75 -> 65`), and shift reference extrapolation to `REFX_STEP = 2040`,
`REFX_GAMMA = -0.08`.

The submitted trainer SHA-256 is
`fcc536afddf84babc050f18488c2370e3e4799108c1edcf79f5cd81ae40f5a15`.
Each raw log embeds this exact source. Runs used one NVIDIA H200 with PyTorch
`2.11.0+cu128`, batch size 524,288 tokens, and one forward-backward pass per
step.

## Reproduce

```bash
torchrun --standalone --nproc_per_node=1 \
  records/track_3_optimization/results/20261213_neu_tmuon_kfac_eigh_headmd/train_gpt_neu_tmuon_kfac_eigh_headmd.py \
  --seed 0
```
