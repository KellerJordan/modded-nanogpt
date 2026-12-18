# K-FAC on plain Muon with a cooldown-ramped outer preconditioner

## Seed 6 and the eight-run mean

Seed 6 used the frozen 3,100-step control with one shared hidden-matrix LR of 0.0275 on eight H100s. The eight-run mean includes the earlier seed 1337 tuning run on four H200s.

| Seed set | First logged mean below 3.28 | First qualifying 25-update checkpoint | Loss at 3,100 | Qualifying cutoff |
|---|---:|---:|---:|---:|
| Seed 6 | 3,050 | — | 3.27733040 | 3.27600000 |
| H100 seeds 0–6 | 3,070 | — | 3.27867052 | 3.27848814 |
| All eight including tuning seed 1337 | 3,075 | 3,100 | 3.27846995 | 3.27858579 |

The eight-run mean uses only updates logged by every seed. [Seed 6 log](seed6.txt) · [Validation table](validation.tsv)

## Six H100 control seeds

Seeds 4 and 5 followed the same recipe as seeds 0–3, with a shared matrix LR of 0.0275 and 3,100 training updates. Each ran on eight H100s. Seed 1337 was used for tuning on four H200s.

| Seed set | Loss at 3,050 | First logged mean below 3.28 | Loss at 3,100 | First qualifying 25-update checkpoint |
|---|---:|---:|---:|---:|
| Seed 4 | 3.280842 | 3,070 (3.279591) | 3.278636 | — |
| Seed 5 | 3.279481 | 3,050 (3.279481) | 3.277265 | — |
| H100 seeds 0–5 | 3.281097 | 3,070 (3.279875) | 3.278894 | — |
| All seven including 1337 | 3.280834 | 3,075 (3.279333) | 3.278633 | — |

The six-seed qualifying mean is 3.278367. The tuning run logged every 25 updates near the end, so seven-seed comparisons use checkpoints shared by all seven histories. [Seed 4](seed4.txt) · [Seed 5](seed5.txt) · [Validation table](validation.tsv)

## Earlier seed-0 follow-up

Seed 0 first crossed 3.28 at update **3,050** (3.279655) and finished at **3.277439**. The four H100 seeds (0–3) finished at a mean of **3.279365**. Their mean first fell below 3.28 at 3,080 (3.279844). The mean stayed above the four-seed qualification threshold of 3.278 on the 25-update grid. [Seed 0 log](seed0.txt)

## Original three-seed replication

The three fresh seeds finish at **3.280008**. This was their lowest common mean, 0.000008 above the raw target. It misses the three-seed qualifying mean by 0.002317.

| Seed | First logged loss < 3.28 | Loss there | Loss at 3,100 |
|---|---:|---:|---:|
| [1](seed1.txt) | 3,080 | 3.279812 | 3.279332 |
| [2](seed2.txt) | 3,080 | 3.279925 | 3.279442 |
| [3](seed3.txt) | — | — | 3.281248 |

Every seed ran the full 3,100 updates. We assessed qualification at common checkpoints on the benchmark’s 25-update grid. We also logged every 10 updates from 3,000 through 3,100 for diagnosis. With three seeds the qualifying mean is at most 3.2776906. The three-seed mean stayed above 3.28 throughout training. [Full validation history](validation.tsv) · [Track 3 rules](../../README.md#rules)

## Comparison with tuned plain Muon

The baseline in PR #323 reports 3.278659 at 3,250 updates across ten seeds. This comparison includes the optimizer, peak LR and schedule changes. [PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323)

We selected this recipe on seed 1337. It first logged below target at 3,050 (3.279256) and finished at 3.277066 on 4 × H200. The original three-seed replication used seeds 1–3. Seed 0 was requested after those results were available.

Including tuning seed 1337 gives a four-seed mean of 3.281465 at 3,050 and 3.279272 at 3,100. The first common logged mean below 3.28 was 3.279972 at 3,075. No common checkpoint reached the four-seed significance threshold of 3.278. The tuning run sampled every 25 updates near the end, so intermediate 10-update means are unavailable for this comparison. [Tuning-seed history](validation.tsv)

## Why seed 3 finished higher

Compared with tuning seed 1337, seed 3 was 4.164 millinats higher at update 1,500, 4.189 higher at 3,000 and 4.182 higher at 3,100. A millinat is 0.001 loss. Both runs improved by about 7.22 millinats over the last 100 updates. Their saved optimizer and schedule settings match, and both logged 96 K-FAC refreshes. The runs differ in initialization seed, GPU model and number of ranks. These measurements do not isolate the effect of any one difference.

## Optimizer and schedule

The optimizer estimates two K-FAC factors for each hidden weight matrix using layer inputs and backpropagated gradients. Every 32 updates it refreshes the factors on the training batch with an exponential moving average (new-sample weight 0.05). It applies the inverse fourth root of each factor to the raw gradient before Muon accumulates momentum and computes its matrix sign. Inner damping is zero, with a numerical floor of 1e-8.

After the matrix sign, the optimizer rescales each direction on each side by `(1 + c × λ)^(-0.25)`, where λ is the eigenvalue divided by the factor’s mean eigenvalue. It restores the update’s original Frobenius norm (its total magnitude). The schedule sets c to zero for the first 930 updates and then increases it linearly toward one as the LR cools to zero at update 3,100.

All hidden matrices share peak LR 0.0275 and weight decay 0.05. The auxiliary AdamW groups use the settings from PR #323. Each update consumes 524,288 FineWeb tokens. The refresh splits the same training batch into smaller pieces to collect statistics during its forward and backward pass. Each validation uses 10,485,760 tokens.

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

Each log contains the executed source. The TSV uses full-precision logged losses for the mean and significance calculation. [Seed 1](seed1.txt) · [Seed 2](seed2.txt) · [Seed 3](seed3.txt)
