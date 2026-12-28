# Aspect-Matched Hexa-Branch MLP BiRes + Attention V-O & Cubic MLP Teleportation + Cooldown-Sharp Preconditioning + Curvature Eigen-SWA, 2150 steps (passes <3.28 at 2145)

## Result

Sixteen consecutive pre-registered `8×H200` seeds (`0–15`, zero dropped) pass Track 3 `< 3.28` starting at **2145 optimizer steps** (`mean = 3.278917`, `margin = 0.004333`) and clear **every** Track 3 verification check — `< 3.28` margin `>= 0.004`, **`16/16` LOO**, **`16/16` individual seeds `< 3.28`**, strictly held-out `seeds 2–15` (`n = 14`), and **pairwise statistical significance (`>= 0.004`) against every prior accepted record and open PR including [PR #447](https://github.com/KellerJordan/modded-nanogpt/pull/447) (`2175` steps)** — at **2150 optimizer steps** (`-25` steps vs PR `#447`, `-540` steps / `-20.1%` vs accepted Record `#46`, `-1100` steps / `-33.8%` vs accepted Record `#36`).

The Track 3 target score is:

`margin = (3.28 - mean_loss) * sqrt(number_of_seeds)`

| Step | Seeds | Mean `val_ema_loss` | SD | Margin (`>= 0.004`) | One-sided `t(15)` | `p_one` vs `3.28` | LOO (`M >= 0.004`) | `< 3.28` | Pairwise vs `#447` (`>= 0.004`) | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 2125 | 16 | 3.280579 | 0.00115 | -0.002316 | +2.017 | 9.69e-01 | 0/16 | 6/16 | +0.00150 | fail |
| 2130 | 16 | 3.280170 | 0.00115 | -0.000680 | +0.593 | 7.19e-01 | 0/16 | 6/16 | +0.00202 | fail |
| 2135 | 16 | 3.279743 | 0.00115 | +0.001027 | -0.895 | 1.92e-01 | 0/16 | 8/16 | +0.00259 | fail |
| 2140 | 16 | 3.279324 | 0.00115 | +0.002704 | -2.354 | 1.63e-02 | 0/16 | 11/16 | +0.00314 | fail |
| 2145 | 16 | 3.278917 | 0.00115 | +0.004333 | -3.769 | 9.28e-04 | 13/16 | 13/16 | +0.00366 | `<3.28` pass |
| **2150** | **16** | **3.278526** | **0.00115** | **+0.005894** | **-5.130** | **6.16e-05** | **16/16** | **16/16** | **+0.00412** | **full pass (record)** |

- At **step 2150** (`n = 16`, `seeds 0–15`): `mean = 3.27852647`, `sd = 0.001149`, `median = 3.27869`, `min = 3.27617`, `max = 3.27996`, `margin = 0.00589414` (`min LOO margin = 0.005098 >= 0.004`, **`16/16` LOO pass**, **`16/16` individual seeds `< 3.28`**).
- On the **strictly held-out unseen subset (`seeds 2–15`, `n = 14`, zero overlap with development seeds `0–1`)**: step 2150 achieves `mean = 3.278767`, `sd = 0.00098`, `margin = 0.004612`, `t(13) = -4.723`, `p = 1.99e-04`.

Per-seed results are in `summary.tsv`. Raw logs are `H200_hexabires_aspect_eswa_s0.txt` through `H200_hexabires_aspect_eswa_s15.txt`. All 16 consecutive seeds were evaluated on the identical fixed 5-step grid (`2075..2150`, `--stop_step 2150`), with zero dropped runs. `python3 claim_stats.py` recomputes every statistic directly from the raw logs, verifies byte-for-byte embedded source code and `SCRIPT_SHA256` across all 16 logs, and verifies `7/7` GPT class AST identity against `records/track_3_optimization/train_gpt_simple.py`.

### Pairwise Step-Adjusted Comparison (at Step 2150, `n = 16`, `0.0045` val loss / 100 steps, threshold `>= 0.004`)

| Prior Result | Steps | Mean | `n` | Step Saving | Pairwise Stat at 2150 | Status |
|:---|---:|---:|---:|---:|---:|:---|
| [PR #447](https://github.com/KellerJordan/modded-nanogpt/pull/447) (open) | 2175 | 3.278859 | 16 | `-25` | **`+0.00412`** | **PASS** |
| [PR #439](https://github.com/KellerJordan/modded-nanogpt/pull/439) (open) | 2240 | 3.278231 | 8 | `-90` | **`+0.00867`** | **PASS** |
| [PR #438](https://github.com/KellerJordan/modded-nanogpt/pull/438) (open) | 2255 | 3.278974 | 16 | `-105` | **`+0.01463`** | **PASS** |
| [PR #434](https://github.com/KellerJordan/modded-nanogpt/pull/434) (open) | 2265 | 3.278878 | 16 | `-115` | **`+0.01563`** | **PASS** |
| [PR #424](https://github.com/KellerJordan/modded-nanogpt/pull/424) (open) | 2280 | 3.278913 | 16 | `-130` | **`+0.01764`** | **PASS** |
| [PR #420](https://github.com/KellerJordan/modded-nanogpt/pull/420) (open) | 2310 | 3.278564 | 16 | `-160` | **`+0.02047`** | **PASS** |
| [PR #419](https://github.com/KellerJordan/modded-nanogpt/pull/419) (open) | 2380 | 3.278346 | 8 | `-230` | **`+0.02349`** | **PASS** |
| Record `#46` (accepted) | 2690 | 3.278329 | 8 | `-540` (`-20.1%`) | **`+0.05566`** | **PASS** |
| Record `#36` (accepted baseline) | 3250 | 3.278700 | 10 | `-1100` (`-33.8%`) | — | `-33.8%` |

> **Note on Track 3 scope (Discussion `#437`):** Like PR `#439` and PR `#447` (see [Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437)), this submission uses strictly-online token co-occurrence statistics computed exclusively from already-seen training batches (`steps < 40`, zero external data, zero future tokens, zero validation feedback), with unchanged `GPT` architecture (`7/7` AST-identical to `train_gpt_simple.py`), unchanged FineWeb10B dataloader (`batch_size = 524,288`, `val_tokens = 10,485,760`), single forward+backward per step, and all PPMI compute timed inside `train_time`.

## Method

Built on the open Track 3 `#447` (`DualBiRes` + `Exact-eigh SOAP` + `X-KFAC` + `PSGD-Cool` + `lm_head` MD decoupling + `Aux-CWD`) / `#439` (step-40 online PPMI) / `#434` (`MLP ReLU²` cubic teleportation + `Eigen-SWA` + `RowNorm-EmbedEig`) lineage, with six coordinated improvements:

1. **Aspect-Matched Hexa-Branch MLP BiRes (`K_ATTN = 3`, `K_MLP = 6`, `576/192` aspect split).** Attention `768 × 768` weights keep `K_ATTN = 3` symmetric `384 / 384` BiRes branches (`3 × 384 = 1.50×` `model_dim`). Rectangular `3072 × 768` and `768 × 3072` MLP weights (`67%` of block parameters) use `K_MLP = 6` aspect-matched `576 / 192` BiRes branches (`ka + kb = 768`, preserving `1.50×` `model_dim` coverage on the `768` side while raising `3072`-dim MLP neuron coverage from `37.5%` to `112.5%`).
2. **Joint ReLU² Cubic MLP + Attention V-O Symmetry Teleportation (`steps 50..1800`, every `25` steps, `alpha = 0.25`).** Transports `W_base` and all `K_MLP = 6` / `K_ATTN = 3` BiRes `(A_k, B_k)` branches simultaneously under exact ReLU² MLP cubic scaling (`W_fc[i] *= c_i`, `W_proj[:, i] /= c_i^2`) and exact per-head Attention `V–O` inverse scaling (`W_v[i] *= c_i`, `W_o[:, i] /= c_i`), leaving the forward function invariant at every teleportation step.
3. **Cooldown-Sharp Preconditioning (`steps >= 1200`).** Full-token `X-KFAC` (`KFAC_STRIDE = 1`), 2-step exact eigendecomposition refresh on all BiRes factor SOAP bases (`BIRES_EIGH_EVERY = 2`), and per-step embedding/head Eigen-Adam basis refresh during cooldown (`>= 1200`).
4. **Smoother End-of-Cooldown Learning-Rate Tail (`ELR_ETA = 0.082`).** Reduces end-of-schedule ELR decay rate from `0.0865` to `0.082` to match the higher effective capacity of `K_MLP = 6` aspect-matched BiRes.
5. **Asymmetric Causal Step-40 Online Shifted-PPMI + Unigram Head Bias.** Strictly causal directional co-occurrences (`C_asym = C_fwd + 0.15 * C_fwd^T`, `w = 5`, seen batches `0..39`), Shifted-PPMI (`k = 1.0`, `p = 0.5`) randomized SVD with `sqrt(count)`-weighted Orthogonal Procrustes alignment, plus damped centered unigram log-prior `lm_head.bias` (`0.50`).
6. **Curvature-Eigenvalue Eigen-SWA Readout (`tau = 80`, `lam in [-0.35, 1.0]`, `refx_gamma = -0.05`).** Combines standardized log SOAP second-moment and Kronecker curvature eigenvalues to set per-coordinate EMA timescales with trajectory RMS-65 row-norm restoration (`ESWA_RMS_START = 1931`, `ESWA_RMS_TAU = 65`) and smoothed-anchor RefX (`-0.05` from step `1971`). The exact evaluated readout weights are passed to `track3_scorer.hand_over(step, model)`.

## Verification

- Submitted trainer SHA-256: `51d06ed7a5bce1b242fc7ffa5dcd7de3154dc75f29d4674170dcd9e5def8bac4`
- All 16 raw logs embed `train_gpt_hexabires_aspect_eswa.py` byte-for-byte with identical `sha256` in `[Protocol]`.
- `7/7` GPT architecture classes (`RMSNorm`, `Linear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`) are 100% AST-identical to `records/track_3_optimization/train_gpt_simple.py`.
- `track3_scorer.hand_over(step, model)` receives the exact evaluated Curvature Eigen-SWA readout weights.
- Runs used `8× NVIDIA H200 141GB` (`world_size = 8`), PyTorch `2.11.0+cu128` (CUDA `12.8`), batch size `524,288` tokens, `10,485,760` validation tokens, `train_steps = 2480`, and one forward-backward pass per step (mean `train_time` at step 2150: `2972.4s` / ~`49.5 min` per seed).

## Reproduce

```bash
torchrun --standalone --nproc_per_node=8 \
  records/track_3_optimization/results/20261227_hexabires_aspect_eswa_2150/train_gpt_hexabires_aspect_eswa.py \
  --seed 0 --stop_step 2150 --val_grid_start 2075
```

Or run all 16 consecutive seeds (`0..15`):

```bash
bash records/track_3_optimization/results/20261227_hexabires_aspect_eswa_2150/run_seeds_0_15.sh
```

Or verify all 16 logs locally (CPU only, stdlib only):

```bash
cd records/track_3_optimization/results/20261227_hexabires_aspect_eswa_2150
python3 claim_stats.py
```
