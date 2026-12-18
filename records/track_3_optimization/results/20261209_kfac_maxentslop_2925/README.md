# Inner K-FAC and outer LM ramp on MaxEntSlop Muon

## Three matched seeds

Seed labels 0, 1 and 2 initialize PyTorch with 1337, 1338 and 1339. Each K-FAC run used eight H100s, and each published MaxEntSlop ([PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)) run used eight A100s. All six runs finished the same 3,060-update schedule.

| PR seed | First stack loss < 3.28 | First qualifying 25-update checkpoint | Stack loss at 2,925 | Stack loss at 3,060 | PR #369 loss at 3,060 | Difference at 3,060 (millinats) |
|---|---:|---:|---:|---:|---:|---:|
| [0](seed0.txt) | 2,900 | 2,925 | 3.275680 | 3.266937 | 3.279830 | -12.893 |
| [1](seed1.txt) | 2,910 | 2,950 | 3.277890 | 3.269129 | 3.278140 | -9.011 |
| [2](seed2.txt) | 2,910 | 2,950 | 3.277160 | 3.268371 | 3.276630 | -8.259 |
| **Mean (n=3)** | **2,900** | **2,925** | **3.276910** | **3.268146** | **3.278200** | **-10.054** |

- **Qualification on the 25-update grid (step 2,925, −135 updates vs PR #369):**
  - Three-seed mean at update 2,925: **3.276910** (`(3.28 - 3.276910) * sqrt(3) = 0.005352 >= 0.004`, passing the n=3 cutoff of `3.277691`).
  - Matched PR #369 three-seed mean at update 2,925: **3.287403** (−10.49 millinats).
  - On the finer 10-update diagnostic grid, the three-seed mean also passes at update **2,920** (`3.277520`, `(3.28 - mean) * sqrt(3) = 0.004295 >= 0.004`).
- **End of 3,060-update schedule:**
  - Three-seed mean at update 3,060: **3.268146** vs **3.278200** for matched PR #369 seeds 0–2 (−10.054 millinats; PR #369's eight-seed reference mean is `3.27840`).

[All shared checkpoints](matched-seeds-0-2.csv) · [Track 3 rules](../../README.md#rules) · [Published seed 0](https://github.com/jeffreycider/modded-nanogpt/blob/36bff7fe0c4427e5801a78e91bd4fbcc7b992e3c/records/track_3_optimization/results/20260921_muon_maxentslop_3060/seed0.txt) · [Published seed 1](https://github.com/jeffreycider/modded-nanogpt/blob/36bff7fe0c4427e5801a78e91bd4fbcc7b992e3c/records/track_3_optimization/results/20260921_muon_maxentslop_3060/seed1.txt) · [Published seed 2](https://github.com/jeffreycider/modded-nanogpt/blob/36bff7fe0c4427e5801a78e91bd4fbcc7b992e3c/records/track_3_optimization/results/20260921_muon_maxentslop_3060/seed2.txt)

## Optimizer and schedule

The stacked run keeps [PR #369](https://github.com/KellerJordan/modded-nanogpt/pull/369)'s MaxEntSlop history length 256, the switch from Nesterov to the maximum-entropy kernel at update index 780, the rate-following weight-decay coefficient `0.1 * eta`, and all auxiliary AdamW settings. Its hidden peak LRs are `0.020` on Q/K/V, `0.025` on attention output, and `0.030` on both MLP matrices, with PR #369's Muon shape scaling preserved.

The inner K-FAC preconditioner applies inverse fourth roots of the two K-FAC factors to the raw hidden gradient before insertion into the momentum history, with `delta = 0` and numerical floor `1e-8`. After the matrix sign, the norm-preserving outer Levenberg-Marquardt ramp applies power `0.25` with ramp strength `1 - eta`. Factors refresh every 32 updates with an EMA (new-sample weight `0.05`) using the ordinary training batch without a second forward/backward pass (95 refreshes total). Head and embedding stay on PR #369's AdamW. Validation was recorded on PR #369's grid, including every 10 updates from 2,900 onward.

**Theoretical note:** We step in whitened feature space: we rotate the gradient/momentum basis into feature space defined by input activations $a$ and output activation gradients $s = \partial \mathcal{L} / \partial y$, and whiten that space using the historical K-FAC covariances $A = \mathbb{E}[aa^\top]$ and $S = \mathbb{E}[ss^\top]$ so that curvature is uniform. The full Fisher-inverse ($p = 0.5$ inner and outer) update is:

$$
\Delta W = -\eta S^{-1/2} \mathrm{msign}\left(\mathrm{Momentum}\left(S^{-1/2} G A^{-1/2}\right)\right) A^{-1/2}
$$

In this submission we use $p = 0.25$ as a softer preconditioner (the square root of the inverse Fisher), and our cooldown-ramped outer preconditioner is inspired by spectral annealing from the recent WR PR ([PR #424](https://github.com/KellerJordan/modded-nanogpt/pull/424) by `@jn2clark`). We also tested the full Fisher-inverse ($p = 0.5$ inner and outer) version, which achieves very similar loss (±2–3 millinats better); unfortunately, we had already run many $p = 0.25$ seeds and ran out of compute credits before doing a full multi-seed run with $p = 0.5$ 😢. Overall, this is a significant improvement over Newton-Muon ([PR #281](https://github.com/KellerJordan/modded-nanogpt/pull/281)) and extends many of the ideas of steepest descent in feature space.

## Reproduction

Hardware: `8×H100 80GB HBM3`; PyTorch `2.11.0+cu128` (CUDA 12.8). Script: `records/track_3_optimization/results/20261209_kfac_maxentslop_2925/train_gpt_kfac_maxentslop.py` (SHA256 `828147df5863289fdd695930eb8b845babbe5bbb45a46b1c18365e54fcd318a3`).

```bash
python data/cached_fineweb10B.py 20
for seed in 0 1 2; do
  torchrun --standalone --nproc-per-node=8 \
    records/track_3_optimization/results/20261209_kfac_maxentslop_2925/train_gpt_kfac_maxentslop.py \
    --seed "$seed" --train_steps 3060
done
```

Each raw log (`seed0.txt`, `seed1.txt`, `seed2.txt`) contains the full executed source before the `===` separator.
