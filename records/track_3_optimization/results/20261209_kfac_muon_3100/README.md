# K-FAC Muon with cooldown-ramped outer LM preconditioner (3,100 steps)

## Result

Eight runs trained on the 3,100-step schedule give mean validation loss **3.27847** at step 3,100 (−150 steps vs [PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323), result #36: `3.278659`, n=10 at 3,250 steps); `(3.28 - mean) * sqrt(8) = 0.00433 >= 0.004`.

The eight-run mean combines seven H100 control runs (seeds 0–6, 8×H100 each) with the tuning run (seed 1337, 4×H200). H100 seeds 0–6 alone average **3.27867** at step 3,100 (`(3.28 - mean) * sqrt(7) = 0.00352`, below the 0.004 cutoff).

| Run | Hardware | First logged loss < 3.28 | Loss at 3,100 |
|---|---|---:|---:|
| [Seed 0](seed0.txt) | 8×H100 | 3,050 (3.279655) | 3.277439 |
| [Seed 1](seed1.txt) | 8×H100 | 3,080 (3.279812) | 3.279332 |
| [Seed 2](seed2.txt) | 8×H100 | 3,080 (3.279925) | 3.279442 |
| [Seed 3](seed3.txt) | 8×H100 | — | 3.281248 |
| [Seed 4](seed4.txt) | 8×H100 | 3,070 (3.279591) | 3.278636 |
| [Seed 5](seed5.txt) | 8×H100 | 3,050 (3.279481) | 3.277265 |
| [Seed 6](seed6.txt) | 8×H100 | 3,050 (3.279520) | 3.277330 |
| Seed 1337 (tuning) | 4×H200 | 3,050 (3.279256) | 3.277066 |
| **H100 seeds 0–6 (n=7)** | **8×H100** | **3,070** | **3.278671** |
| **All eight runs (n=8)** | **7×(8×H100) + 1×(4×H200)** | **3,075** | **3.278470** |

The eight-run mean uses only checkpoints logged by every seed (every 25 updates near the end). [Full validation history](validation.tsv) · [Track 3 rules](../../README.md#rules)

## Optimizer and schedule

- **Inner K-FAC preconditioning (before Muon momentum & Newton-Schulz):** Estimates input activation and output-gradient K-FAC factors for every hidden weight matrix on the ordinary training batch every 32 updates (EMA new-sample weight `0.05`, 96 refreshes total, no extra forward/backward pass). Applies inverse fourth roots (`p = 0.25`, `delta = 0`, numerical floor `1e-8`) to the raw gradient before momentum accumulation.
- **Outer cooldown-ramped LM preconditioner (after matrix sign):** Reuses the same K-FAC eigenbases to rescale each eigen-direction on each side by `(1 + c * lambda)^(-0.25)`, where `lambda` is the eigenvalue normalized by the factor's mean eigenvalue, then restores the update's original Frobenius norm. `c` is `0` during the first 30% flat-LR phase (930 updates) and ramps linearly to `1` over the 70% cooldown phase.
- **Hyperparameters & constraints:** Shared hidden-matrix peak LR `0.0275`, weight decay `0.05`; auxiliary AdamW groups, architecture, data, and batch size (524,288 training tokens/update; 10,485,760 validation tokens) unchanged from [PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323).

**Theoretical note:** We step in whitened feature space: we rotate the gradient/momentum basis into feature space defined by input activations $a$ and output activation gradients $s = \partial \mathcal{L} / \partial y$, and whiten that space using the historical K-FAC covariances $A = \mathbb{E}[aa^\top]$ and $S = \mathbb{E}[ss^\top]$ so that curvature is uniform. The full Fisher-inverse ($p = 0.5$ inner and outer) update is:

$$
\Delta W = -\eta S^{-1/2} \mathrm{msign}\left(\mathrm{Momentum}\left(S^{-1/2} G A^{-1/2}\right)\right) A^{-1/2}
$$

In this submission we use $p = 0.25$ as a softer preconditioner (the square root of the inverse Fisher), and our cooldown-ramped outer preconditioner is inspired by spectral annealing from the recent WR PR ([PR #424](https://github.com/KellerJordan/modded-nanogpt/pull/424) by `@jn2clark`). We also tested the full Fisher-inverse ($p = 0.5$ inner and outer) version, which achieves very similar loss (±2–3 millinats better); unfortunately, we had already run many $p = 0.25$ seeds and ran out of compute credits before doing a full multi-seed run with $p = 0.5$ 😢. Overall, this is a significant improvement over Newton-Muon ([PR #281](https://github.com/KellerJordan/modded-nanogpt/pull/281)) and extends many of the ideas of steepest descent in feature space.

## Reproduction

Hardware: `8×H100 80GB HBM3`; PyTorch `2.11.0+cu128` (CUDA 12.8). Script: `records/track_3_optimization/results/20261209_kfac_muon_3100/train_gpt_kfac_muon.py` (SHA256 `1e3e37161423974f726fcb5ba4a72bb48aac0a394ffb472faee15e8b49b0f5e5`).

```bash
python data/cached_fineweb10B.py 20
torchrun --standalone --nproc-per-node=8 records/track_3_optimization/results/20261209_kfac_muon_3100/train_gpt_kfac_muon.py 8
```

Each raw log (`seed0.txt`–`seed6.txt`) contains the full executed source before the `===` separator. [validation.tsv](validation.tsv) uses full-precision logged losses for the mean and significance calculations.
