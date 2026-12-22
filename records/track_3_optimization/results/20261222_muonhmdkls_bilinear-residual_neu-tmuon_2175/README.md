# Track 3: MuonHMDKLS + Bilinear Residual Preconditioning + Coupled Neu-TMuon — 2175 steps (n=16, -65 vs #439, -80 vs #438, -90 vs #434, -135 vs #420)

## Summary

Adds a Track 3 result built on the `MuonHMDKLS` + `AuxAdamW` backbone of PR [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420), combining selective community advances ([#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#425](https://github.com/KellerJordan/modded-nanogpt/pull/425), [#429](https://github.com/KellerJordan/modded-nanogpt/pull/429), [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434), [#438](https://github.com/KellerJordan/modded-nanogpt/pull/438), [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439)) with **Bilinear Residual Preconditioning**, **Coupled** `Neu-TMuon`, cooldown Lie-group `PSGD` whitening, and isometric reader QR initialization. It reaches `val_loss <= 3.28` in **2175 steps** (`n = 16` consecutive single-GPU seeds `0..15`, `mean = 3.278859`, `(3.28 - mean) * sqrt(16) = +0.00456 >= 0.004`, one-sided `t = -4.54`, `p = 0.00020`, `16/16` leave-one-out), **515 steps below accepted record [#46](https://github.com/KellerJordan/modded-nanogpt/pull/328) (2690)** and **65, 80, 90, and 135 steps below open PRs [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439) (2240), [#438](https://github.com/KellerJordan/modded-nanogpt/pull/438) (2255), [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434) (2265), and [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420) (2310)**, clearing the `0.004` pairwise significance threshold against every published and open result.

![val_ema descent against #46, #420, and #439](figures/loss_curve.png)

Architecture (`GPT(50304, 12, 768)`), FineWeb10B token order, global batch (`524,288` tokens), and single forward/backward pass per step are unchanged (`7/7` model classes AST-identical to `train_gpt_simple.py`). All modifications act inside optimizer state, step-0 reader conditioning, step-40 stream alignment, factor-space `EMANesterov`, and outer schedule alignment:

| Direction                       | New here (orthogonal to open PRs)                                                                                                                                                                | Retained / adapted from prior records, PRs, or literature                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| :------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hidden-matrix state & curvature | **Bilinear Residual Preconditioning** (`W = W_base + 0.28 A B` + centered innovation covariance `E_t = G_t - M_{t-1}`); cooldown triangular Lie-group `PSGD` whitening                           | Multiplicative MD ([arXiv:2606.25971](https://arxiv.org/abs/2606.25971)), `SOAP` + CANS `KL-Shampoo` ([#420](https://github.com/KellerJordan/modded-nanogpt/pull/420), [arXiv:2506.10935](https://arxiv.org/abs/2506.10935)), ESS-matched KLS beta ([#408](https://github.com/KellerJordan/modded-nanogpt/pull/408)), exact `eigh` ([#424](https://github.com/KellerJordan/modded-nanogpt/pull/424)), `X-KFAC` ([#434](https://github.com/KellerJordan/modded-nanogpt/pull/434)), PSGD ([arXiv:1512.04202](https://arxiv.org/abs/1512.04202)) |
| Tangent geometry & reader init  | **Coupled** `Neu-TMuon` (`0.035 / 0.065` pre/post split, two-sided cautious fusion, exact slice-tangent retraction, joint `ELR` calibration); isometric `float64` QR init on `(q, k, v, mlp.fc)` | Single-branch `Neu-TMuon` / TMuon slice geometry ([#420](https://github.com/KellerJordan/modded-nanogpt/pull/420), Mano [arXiv:2601.23000](https://arxiv.org/abs/2601.23000)), cautious gating ([arXiv:2411.16085](https://arxiv.org/abs/2411.16085); CWD [#46](https://github.com/KellerJordan/modded-nanogpt/pull/328))                                                                                                                                                                                                                     |
| Embeddings, `lm_head` & readout | Selective pruning of `#434/#439` (`Eigen-SWA`, `MLP teleport`, and early `B-HeadMD@800` omitted in favor of `0.25` embed polar + `tail_ema` + smoothed `refx`)                                   | Online `s40` PPMI Procrustes ([#439](https://github.com/KellerJordan/modded-nanogpt/pull/439)), `AuxAdamW` Nesterov + `2.0x` CWD ([#438](https://github.com/KellerJordan/modded-nanogpt/pull/438)), `RowNorm-EmbedEig` ([#425](https://github.com/KellerJordan/modded-nanogpt/pull/425)), `lm_head` MD/polar & `FP32` anchor `refx` ([#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#429](https://github.com/KellerJordan/modded-nanogpt/pull/429))                                                                        |

---

## New Orthogonal Method and Changes

### 1. Bilinear Residual Preconditioning

![Bilinear Residual Preconditioning & Coupled Tangent-Space Fusion](figures/bires_mechanism.png)

A single 2D matrix under `SOAP + KL-Shampoo` preconditions gradients only along fixed input and output axes, missing coupled cross-channel curvature unless the forward graph itself is widened. **Bilinear Residual Preconditioning** lifts this bottleneck purely inside optimizer state (`0` extra forward/backward passes; Panel **(a)**):

- **Latent cross-curvature path (`W = W_base + gamma A B`).** Base `MuonHMDKLS` parameterize each 2D weight $W \in \mathbb{R}^{m \times n}$ as `W_base = diag(g_r) D diag(g_c)`; with **Bilinear Residual**, we extend this to `W = W_base + gamma A B` with reparameterized optimizer states $A \in \mathbb{R}^{m \times R}$ and $B \in \mathbb{R}^{R \times n}$ of rank $R$. By projecting the backward gradient `G` into factor gradients `(G B^T, A^T G)`, we hypothesize that separate `SOAP + KL-Shampoo` states on `(A, B)` precondition coupled latent subspaces (`B B^T` and `A^T A`) that `W_base` alone cannot represent.
- **Cold-start-free orthogonal init (`A_0 B_0 = 0`).** Naive LoRA-style zero init (`B_0 = 0`) stalls `G_A = G B_0^T = 0` at step `0`. Initializing `A_0` and `B_0` on mutually orthogonal half-subspaces of a random QR split preserves the exact baseline weights (`A_0 B_0 = 0 => W_0 = W_base,0`) and gives both factors nonzero gradients from the first step.
- **Centered innovation covariance (`E_t = G_t - M_{t-1}`).** Uncentered second moments `G_t G_t^T` conflate mini-batch noise covariance with the mean gradient drift, duplicating momentum whitening. Subtracting the momentum predictor `E_t = G_t - M_{t-1}` and unit-normalizing its rows and columns isolates clean token/channel noise covariance across `(W_base, A, B)`.

*Note:* This re-parameterization lives entirely inside the optimizer dynamics—the `GPT` model class, parameter count, and single 2D forward-backward pass per step remain completely unchanged.

### 2. Coupled Neu-TMuon

![Coupled Neu-TMuon Overview](figures/neu_tmuon_overview.png)

On a radius-pinned hyperball, radial motion along a weight slice is discarded at normalization. `Neu-TMuon` ([#420](https://github.com/KellerJordan/modded-nanogpt/pull/420)) removes outward radial drift per functional neuron slice (and per `Q/K` attention head fiber) while restoring exact slice norm so the update survives radius pinning as a pure angular rotation (above). Extending single-branch `Neu-TMuon` to the dual `(W_base, A B)` geometry introduces two refinements:

- **Post-heavy pre/post asymmetry.** Strong *pre*-whitening slice rotation distorts ill-conditioned momentum spectra, which is partially undone when orthogonalization re-equalizes singular values. Shifting most of the slice-rotation budget from pre- to post-`MuonHMDKLS` achieves stronger radial control with less subspace distortion.
- **Cautious tangent fusion & slice retraction.** Summing the direct (`v_W`) and bilinear (`v_AB`) updates naively inflates the effective angular step (top figure, Panel **(b)**). **Coupled `Neu-TMuon`** damps opposing coordinates (`v_W * v_AB < 0`), re-projects onto `D`'s exact slice-tangent plane to remove radial leakage from coordinatewise gating, and jointly rescales `(W_base, A, B)` tangent steps back onto the target `ELR(t)` sphere.

![Coupled Neu-TMuon fuses the direct and bilinear residual updates](figures/joint_overview.png)

*Complementary conditioning:* At `step = 0`, QR orthonormalization equalizes initial singular values across reader projections `(q, k, v, mlp.fc)`; during cooldown, lightweight upper-triangular Lie-group `PSGD` factors ([arXiv:1512.04202](https://arxiv.org/abs/1512.04202)) remove residual off-diagonal skew in `SOAP` space prior to `KL-Shampoo`.

---

## Changes Since PR [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420)

Incremental step contributions relative to [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420) (`2,310 -> 2,175`, **`-135` steps total**): adapted open PRs account for **`~ -65 to -70` iso-loss steps** (`2,310 -> 2,240`, matching [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439)) and the four new orthogonal methods account for the remaining **`~ -65` verified steps** (`2,240 -> 2,175`, partitioned according to paired single-component ablations):

### 1. Selectively Adapted from Open PRs Since [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420) (`~ -65 to -70` iso-loss steps)

| Method family | Source PR(s) | Est. steps on #420 | Exact mechanisms retained or adapted here |
| :--- | :--- | :---: | :--- |
| Cooldown curvature & `X-KFAC` | [#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434) (+ [#408](https://github.com/KellerJordan/modded-nanogpt/pull/408)) | `~ -15` | `2`-step exact-`eigh` `SOAP` (`#424`), stride-`2` per-token `X-KFAC` (`#434`), and ESS-adaptive `KL-Shampoo` beta (`#408`); omits `Eigen-SWA`, `MLP teleport` & early `B-HeadMD@800` |
| `AuxAdamW` conditioning & cautious Nesterov | [#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#425](https://github.com/KellerJordan/modded-nanogpt/pull/425), [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434), [#438](https://github.com/KellerJordan/modded-nanogpt/pull/438) | `~ -20` | `FP32` master + `RowNorm-EmbedEig` (`#425`), `lm_head` MD/eig/polar `0.75` (`#424`), `embed` polar retuned to `0.25` (`#434`), and Nesterov + `2.0x` CWD (`#438`) |
| Online step-40 PPMI Procrustes | [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439) | `-25 to -30` | Online window-`5` co-occurrence (`steps 0..39`) -> rank-`768` shifted-PPMI SVD -> `sqrt(count)` Procrustes reset of `embed` & `lm_head` + `10`-step LR warm-in |
| `FP32` readout & smoothed `refx` | [#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#425](https://github.com/KellerJordan/modded-nanogpt/pull/425), [#429](https://github.com/KellerJordan/modded-nanogpt/pull/429) | `~ -5` | `TAIL_TAU = 65`, `REFX_GAMMA = -0.08` (`#424`), `FP64` val sum (`#425`), and `FP32` master consistency + `anchor_ema`-sourced `refx` (`#429`) |

### 2. New Orthogonal Methods (`~ -65` verified steps beyond [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439): `2,240 -> 2,175`)

| Orthogonal method | Scope | Est. steps vs. #439 | Standalone vs. #420 | Unified formulation & implementation |
| :--- | :--- | :---: | :---: | :--- |
| **1. Bilinear Residual Preconditioning** | `MuonHMDKLS` state & `EMANesterov` | `~ -38` | `-40 to -45` | Optimizer-internal rank-`768` `(W_base, A, B)` coordinates, factor-space `EMANesterov`, and centered row/col-normalized innovation covariance in `SOAP` & `KL-Shampoo` (see Section 2) |
| **2. Coupled `Neu-TMuon`** | `MuonHMDKLS` direction step | `~ -20` | `-20 to -25` | Asymmetric `0.035 / 0.065` pre/post slice rotation, two-sided cautious `(v_W, v_AB)` fusion, exact `D`-slice retraction & joint `ELR(t)` calibration (see Section 2) |
| **3. Isometric reader QR initialization** | Block init (`step = 0`) | `-5 to -6` | `-5 to -8` | Norm-preserving `float64` QR orthonormalization (`diag(R) > 0`) on `(q, k, v, mlp.fc)` prior to [#46](https://github.com/KellerJordan/modded-nanogpt/pull/328) depth scaling |
| **4. Cooldown Lie-group `PSGD` whitening** | `MuonHMDKLS` (`t >= 1200`) | `-1 to -2` | `-1 to -2` | Upper-triangular Kronecker Lie factors `(Q_L, Q_R)` (`lr = 0.04`) whitening `(M_soap, g_soap)` prior to `KL-Shampoo` |

---

## Statistical result

16 pre-declared consecutive seeds (`0..15`, `logs/xkfac_ppmi_2210_s0.txt` .. `s15.txt`, `STOP_STEP = 2210`, per-seed table in `summary.tsv`); none dropped or selected on validation loss:

| Cohort                 | `n`    | Mean `val_ema` | Mean raw     | SD           | SEM          | LOO (`>= 0.004`) | `(3.28 - mean) * sqrt(n)` | Pass `>= 0.004` & `p < 0.01`? |
| :--------------------- | -----: | -------------: | -----------: | -----------: | -----------: | :--------------: | ------------------------: | :---------------------------: |
| seeds 0..15 @ 2170     | 16     | 3.279289       | 3.284989     | 0.00101      | 0.00025      | 0/16             | +0.00284                  | no                            |
| **seeds 0..15 @ 2175** | **16** | **3.278859**   | **3.284551** | **0.00101**  | **0.00025**  | **16/16**        | **+0.00456**              | **yes**                       |
| seeds 0..15 @ 2180     | 16     | 3.278437       | 3.284067     | 0.00101      | 0.00025      | 16/16            | +0.00625                  | yes                           |
| seeds 0..15 @ 2200     | 16     | 3.276777       | 3.281938     | 0.00100      | 0.00025      | 16/16            | +0.01289                  | yes                           |

Pairwise step-adjusted comparison at `2,175` steps (`0.0045` loss per `100` steps; threshold `0.004`):

| Result                                                                          | Steps | Mean `val_ema` | `n` | Our step delta | Pairwise statistic |
| :------------------------------------------------------------------------------ | ----: | -------------: | --: | -------------: | -----------------: |
| [#439](https://github.com/KellerJordan/modded-nanogpt/pull/439), open           | 2240  | 3.278231       | 8   | -65            | **+0.00530**       |
| [#438](https://github.com/KellerJordan/modded-nanogpt/pull/438), open           | 2255  | 3.278974       | 16  | -80            | **+0.01051**       |
| [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434), open           | 2265  | 3.278878       | 16  | -90            | **+0.01151**       |
| [#429](https://github.com/KellerJordan/modded-nanogpt/pull/429), open           | 2275  | 3.278856       | 16  | -100           | **+0.01272**       |
| [#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), open           | 2280  | 3.278913       | 16  | -105           | **+0.01352**       |
| [#425](https://github.com/KellerJordan/modded-nanogpt/pull/425), open           | 2300  | 3.277749       | 4   | -125           | **+0.00808**       |
| [#420](https://github.com/KellerJordan/modded-nanogpt/pull/420), open           | 2310  | 3.278564       | 16  | -135           | **+0.01635**       |
| [#46](https://github.com/KellerJordan/modded-nanogpt/pull/328), accepted record | 2690  | 3.278329       | 8   | -515           | **+0.05229**       |

`claim_stats.py` (CPU, stdlib only) verifies byte-for-byte source embedding (`SHA-256: f7b6a3c56cbcce72fd8e2de33f543b77e8a4db5142cdf60018d804ab4342856d`), protocol/hyperparameter uniformity (`mbs=64`, `world_size=1`), seed completeness (`0..15`), and all tables above.

## Disclosures

- **PPMI eligibility** — The step-40 PPMI reset uses only token co-occurrences from the first 40 training batches, and its eligibility under Track 3 remains open in [Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437).
- **Attached logs** — The [logs](logs/) and [script](train_gpt_xkfac_ppmi_2210.py) are attached.
- **Credit** — We built directly on `@zhangguanwei`’s [PR #420](https://github.com/KellerJordan/modded-nanogpt/pull/420), with contributions from [#408](https://github.com/KellerJordan/modded-nanogpt/pull/408), [#419](https://github.com/KellerJordan/modded-nanogpt/pull/419), [#424](https://github.com/KellerJordan/modded-nanogpt/pull/424), [#425](https://github.com/KellerJordan/modded-nanogpt/pull/425), [#429](https://github.com/KellerJordan/modded-nanogpt/pull/429), [#434](https://github.com/KellerJordan/modded-nanogpt/pull/434), [#438](https://github.com/KellerJordan/modded-nanogpt/pull/438), and `@Leshist`’s [PR #439](https://github.com/KellerJordan/modded-nanogpt/pull/439) (online PPMI reset).

## Reproduce

The trainer writes new runs to `logs/xkfac_ppmi_2210_s<seed>.txt` at the repository root. The verifier reads the archived logs in this submission’s [logs directory](logs/).

```bash
torchrun --standalone --nproc_per_node=1 \
  records/track_3_optimization/results/20261222_muonhmdkls_bilinear-residual_neu-tmuon_2175/train_gpt_xkfac_ppmi_2210.py --seed <seed>
python3 records/track_3_optimization/results/20261222_muonhmdkls_bilinear-residual_neu-tmuon_2175/claim_stats.py
```

---

## Acknowledgement

Co-authored with [@zhangguanwei](https://github.com/zhangguanwei) and [@Juqiu-Wang](https://github.com/Juqiu-Wang). Many thanks to the Tencent Hunyuan team for providing the computational resources.
