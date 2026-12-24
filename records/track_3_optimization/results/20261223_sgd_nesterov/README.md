# SGD + Nesterov momentum baseline: 5950 steps (n=16)

This adds a literature baseline for Track 3: **SGD with Nesterov momentum** (with fixed global gradient-norm clipping
over the hidden block matrices) replacing Muon on the 2D block weights, while keeping the auxiliary AdamW optimizer and
all model/init settings unchanged from result 36.

## Result

Sixteen pre-registered runs with seeds 100–115, schedule length 6000, all sixteen read at step 5950:

| | step 5925 | step 5950 | step 5975 | step 6000 |
|---|---:|---:|---:|---:|
| mean val loss | 3.27955 | **3.27793** | 3.27677 | 3.27619 |
| sample std | 0.00302 | 0.00303 | 0.00303 | 0.00303 |
| `(3.28 - mean) * sqrt(16)` | 0.0018 | **0.0083** | 0.0129 | 0.0153 |

5950 is the earliest 25-step point at which the 16-run mean passes `(3.28 - mean) * sqrt(n) >= 0.004` (rules 3 and 5);
at step 5925 the statistic is 0.0018. The seeds (100–115), schedule length (6000), hyperparameters, and read-out rule
were fixed before any confirmation run was started, and all 16 runs succeeded with zero divergences or retries.

| seed | val loss @ 5950 | val loss @ 6000 | clipped steps / 6000 | log |
|---:|---:|---:|---:|---|
| 100 | 3.27762 | 3.27588 | 28 | `sgd_nesterov_seed100.txt` |
| 101 | 3.28017 | 3.27838 | 24 | `sgd_nesterov_seed101.txt` |
| 102 | 3.27894 | 3.27722 | 20 | `sgd_nesterov_seed102.txt` |
| 103 | 3.28438 | 3.28267 | 20 | `sgd_nesterov_seed103.txt` |
| 104 | 3.28076 | 3.27906 | 21 | `sgd_nesterov_seed104.txt` |
| 105 | 3.27625 | 3.27447 | 21 | `sgd_nesterov_seed105.txt` |
| 106 | 3.27337 | 3.27160 | 15 | `sgd_nesterov_seed106.txt` |
| 107 | 3.27772 | 3.27593 | 22 | `sgd_nesterov_seed107.txt` |
| 108 | 3.27886 | 3.27711 | 22 | `sgd_nesterov_seed108.txt` |
| 109 | 3.28110 | 3.27929 | 18 | `sgd_nesterov_seed109.txt` |
| 110 | 3.27629 | 3.27457 | 25 | `sgd_nesterov_seed110.txt` |
| 111 | 3.28028 | 3.27853 | 22 | `sgd_nesterov_seed111.txt` |
| 112 | 3.27542 | 3.27367 | 27 | `sgd_nesterov_seed112.txt` |
| 113 | 3.27597 | 3.27425 | 19 | `sgd_nesterov_seed113.txt` |
| 114 | 3.27714 | 3.27544 | 26 | `sgd_nesterov_seed114.txt` |
| 115 | 3.27264 | 3.27091 | 21 | `sgd_nesterov_seed115.txt` |

Each log embeds the complete training script. Runs used 1x NVIDIA H100 80GB HBM3 with PyTorch 2.10.0+cu128
(`world_size 1`; the script is equivalent across 1/2/4/8 GPUs via gradient accumulation, ~6765s per 6000-step run).
6000 steps require at least 32 FineWeb training shards (`python data/cached_fineweb10B.py 32`, 190 steps per shard).

## Method

`NesterovSGD` uses Muon's exact EMA momentum and decoupled weight-decay form with Newton-Schulz orthogonalization (and
its aspect-ratio scale) removed, plus fixed global gradient-norm clipping over the hidden block matrices:

1. Scale each hidden block matrix gradient by `1 / batch_size` (turning the summed token loss into a mean loss).
2. Clip the global L2 norm across the 72 hidden block matrices to `clip = 0.5`.
3. Update `m <- mu * m + (1 - mu) * g`, `u <- (1 - mu) * g + mu * m`, `p <- p * (1 - lr * wd) - lr * u`.

- Hidden matrix hyperparameters: `lr = 38.0`, `weight_decay = 2.2e-5`, `mu = 0.98`, `clip = 0.5`.
- Schedule: 100-step linear warmup on the SGD group only, constant plateau, then linear decay to zero over the final
  `0.55` of the 6000-step run (all groups).
- Embedding, projection head, and 1D/bias parameters keep the exact auxiliary AdamW setup from result 36.

### Why clipping is needed (and how rarely it activates)

Without clipping, SGD diverges at random late steps (`||W||` jumps from ~50 to ~1000 due to occasional gradient spikes).
With `clip = 0.5`, clipping activated on only **15–28 of 6000 steps** across the 16 confirmation runs (mean **21.9 / 6000
= 0.37%**; roughly half in the first 500 steps and ~11 clipped steps over the remaining 5500 steps), leaving 99.63% of
steps as exact unclipped SGD + Nesterov.

## Context & exploratory sweep

Pairing this baseline with Muon (result 36, 3250 steps) and SpectralDescent (result 22, 8225 steps = Muon without momentum) gives a
clean ablation of Muon's two components on the same benchmark:
- Removing **orthogonalization** (keeping momentum): `3250 -> 5950` steps (+83%).
- Removing **momentum** (keeping orthogonalization): `3250 -> 8225` steps (+153%).

Exploratory tuning runs used separate seeds (0–3; logs not included):

| setting (hidden matrices) | steps | n | final val loss (mean) | note |
|---|---:|---:|---:|---|
| unclipped, `lr=8, mu=0.95` | 3000 | 1 | 6.8417 | diverged late |
| `clip=1.0, lr=22, mu=0.95` | 6000 | 1 | 5.4950 | clip too loose, diverged |
| `clip=0.5, lr=32, mu=0.95, cool=0.70, lr·wd·T=3.75` | 6000 | 1 | 3.29723 | baseline Muon momentum `mu=0.95` |
| `clip=0.5, lr=22, mu=0.98, cool=0.70, lr·wd·T=3.75` | 6000 | 4 | 3.28632 | raising `mu` to 0.98 helps substantially |
| `clip=0.5, lr=27, mu=0.98, cool=0.70, lr·wd·T=3.75` | 6000 | 4 | 3.28265 | higher `lr` helps at `mu=0.98` |
| `clip=0.5, lr=32, mu=0.98, cool=0.70, lr·wd·T=3.75` | 6000 | 4 | 3.28128 | 4/4 stable |
| `clip=0.5, lr=32, mu=0.98, cool=0.55, lr·wd·T=5.00` | 6000 | 4 | 3.27922 | shorter cooldown + higher wd |
| `clip=0.5, lr=38, mu=0.98, cool=0.55, lr·wd·T=5.00` | 6000 | 4 | 3.27715 | chosen for n=16 confirmation (rounded to `wd=2.2e-5`, `lr·wd·T=5.016`) |
| `clip=0.5, lr=45, mu=0.98, cool=0.55, lr·wd·T=5.00` | 6000 | 2 | 3.27466 | also stable; kept `lr=38` for stability margin |

This result is part of the 创智学院凸优化课程大作业 (convex optimization course project).
