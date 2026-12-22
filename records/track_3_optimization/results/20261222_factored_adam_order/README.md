# Factoring Adam's second moment and changing the order of normalization

How much does a row/column approximation cost at fixed training budget? Does it matter whether the current gradient or its momentum estimate is normalized? This study changes only the optimizer on hidden matrices across arms. It uses the [Track 3 baseline](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization).

## Results

At a common training budget, factoring the second moment reduced the calculated size by 323.37 MiB per GPU and changed the final validation loss by +0.0036650 relative to dense AdamW. Normalizing before momentum changed the loss by +0.0111400 with factored moments and +0.0072275 with full moments. Lower loss is better.

Each row uses all four seeds. The first step is the earliest common logged step at which (3.28 − mean loss) × 2 ≥ 0.004. All runs reached 5,400 updates on the original 5,400-step schedule. Earlier readings retain that schedule. A dash means the threshold was never reached. SD is the sample standard deviation at the endpoint.

| Method | First step | Mean there | Mean at 5,400 | SD |
| --- | ---: | ---: | ---: | ---: |
| dense | 5200 | 3.2774775 | 3.2646450 | 0.0019626 |
| fact | 5250 | 3.2761600 | 3.2683100 | 0.0018265 |
| pre | — | — | 3.2794500 | 0.0052776 |
| densepre | 5275 | 3.2777900 | 3.2718725 | 0.0046414 |

Final losses link to the original logs with the complete training source.

| Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: | ---: |
| dense | [3.26748](dense-0.txt) | [3.26309](dense-1.txt) | [3.26363](dense-2.txt) | [3.26438](dense-3.txt) |
| fact | [3.26878](fact-0.txt) | [3.27061](fact-1.txt) | [3.26635](fact-2.txt) | [3.26750](fact-3.txt) |
| pre | [3.28500](pre-0.txt) | [3.28082](pre-1.txt) | [3.27966](pre-2.txt) | [3.27232](pre-3.txt) |
| densepre | [3.27339](densepre-0.txt) | [3.26897](densepre-1.txt) | [3.27771](densepre-2.txt) | [3.26742](densepre-3.txt) |

At 5,400 updates, a positive difference favors the second method. The last column uses the benchmark's same-step rule, |Δ| / √(1/4 + 1/4) ≥ 0.004. A dash here means inconclusive. These comparisons have no correction for multiplicity.

| Contrast | Mean loss difference | Lower loss clearing the rule |
| --- | ---: | --- |
| fact − dense | +0.0036650 | dense |
| pre − fact | +0.0111400 | fact |
| densepre − dense | +0.0072275 | dense |
| pre − densepre | +0.0075775 | densepre |

The order effect differs between the two second-moment estimators by +0.0039125 in loss, computed as (pre − fact) − (densepre − dense). This interaction is descriptive. We added densepre as an exploratory control after observing the first seed in the original three arms.

## Design

Use bias-corrected EMAs throughout. For the full estimate, V is the elementwise EMA of squared gradients. For the [Adafactor-style](https://arxiv.org/abs/1804.04235) approximation, track EMAs of row and column means of squared gradients, then reconstruct V as their outer product divided by the mean of the row estimates. Let D = √V + 1e−10.

| Method | V | Direction |
| --- | --- | --- |
| dense | full | EMA(g) / D using fused AdamW |
| fact | factored | EMA(g) / D |
| pre | factored | EMA(g / D) |
| densepre | full | EMA(g / D) |

The 72 hidden matrices need 165,888 FP32 second-moment values with factors versus 84,934,656 in full. This saves 323.37 MiB of persistent state per GPU. First moments stay dense. Temporary tensors, peak allocated memory and throughput are outside this estimate.

The two arms with normalized gradients use the update order explored in [LaProp](https://arxiv.org/abs/2002.04839). Related work in this repository includes [NorMuonH](https://github.com/KellerJordan/modded-nanogpt/pull/273) on orthogonalized updates and [Ember](https://github.com/KellerJordan/modded-nanogpt/pull/346) on embeddings. Here we keep a dense first moment and study hidden matrices.

The shared schedule draws on [AdamW experiments in #353](https://github.com/KellerJordan/modded-nanogpt/pull/353). Hidden matrices use lr 0.001, β₁ = β₂ = 0.9 and decoupled weight decay 1. Auxiliary AdamW uses embedding, output and scalar/vector learning rates 0.7, 0.004 and 0.015, betas (0.8, 0.95), weight decay 0.002 and epsilon 1e−10. All use 100 warmup steps and a final 70% linear cooldown. We kept the baseline architecture, data order, 524,288-token batch, gradient sum and one forward/backward per update. The training budget is 2,831,155,200 tokens per run.

All methods used the same hyperparameters. Results describe this setting only. The dense arm uses fused AdamW, which can differ numerically from explicit operations. Nodes varied across runs. One pre run (seed 0) encountered a CUDA error before the first optimizer update and was retried with the same seed and source. All completed trials are included.

## Reproduction

Running PyTorch 2.7.0a0+ecf3bae40a.nv25.02 compiled for CUDA 12.8 on NVIDIA H100 80GB HBM3 with world_size 8

Run `python recompute.py` here to verify source hashes and recompute the tables from the recorded validation losses. To retrain from the repository root on eight H100s with a compatible PyTorch build, use the following commands. Replace the filename for each arm and seed. Each log includes its own code and fixed seed.

```bash
python data/cached_fineweb10B.py 32
log=records/track_3_optimization/results/20261222_factored_adam_order/fact-0.txt
sed '/^=====*/,$d' "$log" > train_factored_repro.py
torchrun --standalone --nproc_per_node=8 train_factored_repro.py
```
