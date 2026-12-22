# MARS-AdamW baseline: 4975 steps (n=8)

This adds a literature baseline: [MARS](https://arxiv.org/abs/2411.10438) (MARS-approx with AdamW) on the hidden matrices.
Every other setting is the tuned AdamW recipe from PR #353.

## Result

Eight runs with seeds 100-107, schedule length 5000, all eight read at step 4975:

| | step 4975 | step 5000 |
|---|---:|---:|
| mean val loss | 3.27752 | 3.27689 |
| sample std | 0.00221 | 0.00222 |
| `(3.28 - mean) * sqrt(8)` | 0.0070 | 0.0088 |

4975 is the earliest 25-step point at which the eight-run mean passes `(3.28 - mean) * sqrt(n) >= 0.004` (rule 5); at
4950 the mean is 3.27864 and the statistic 0.0038. The seeds, the schedule length, and this read-out rule were fixed
before the runs started.

| seed | val loss @ 4975 | val loss @ 5000 | log |
|---:|---:|---:|---|
| 100 | 3.27606 | 3.27541 | `mars_adamw_seed100.txt` |
| 101 | 3.28109 | 3.28050 | `mars_adamw_seed101.txt` |
| 102 | 3.27530 | 3.27466 | `mars_adamw_seed102.txt` |
| 103 | 3.27854 | 3.27792 | `mars_adamw_seed103.txt` |
| 104 | 3.27752 | 3.27686 | `mars_adamw_seed104.txt` |
| 105 | 3.27455 | 3.27391 | `mars_adamw_seed105.txt` |
| 106 | 3.27961 | 3.27896 | `mars_adamw_seed106.txt` |
| 107 | 3.27751 | 3.27688 | `mars_adamw_seed107.txt` |

Each log contains the complete training script. Runs used 1x H100 with PyTorch 2.10.0+cu128 (world_size 1; the script
is equivalent across 1/2/4/8 GPUs through gradient accumulation). 5000 steps need at least 27 training shards
(`python data/cached_fineweb10B.py 27`).

## Method

The block matrices get the MARS-approx corrected gradient before the AdamW update:

```
c_t = g_t + gamma * beta1 / (1 - beta1) * (g_t - g_{t-1}),   then c_t is clipped per tensor to norm tau
```

- `gamma = 0.0125`.
- `tau = 524288`. The training script sums the loss over the 524,288 tokens of a batch, so this is the paper's
  `tau = 1` in mean-loss units.
- Only one gradient is computed per step; `g_{t-1}` is cached.
- Embedding, head, and 1D parameters use plain AdamW.
- All learning rates, betas, eps, weight decay, warmup, and cooldown are those of PR #353.

## How it compares

At the best gamma, MARS-approx matches tuned AdamW within noise. PR #353 reports 3.2776 (n=10) at 4950 steps; here
3.2775 (n=8) takes 4975. The paper's default gamma = 0.025 is clearly worse.

Exploratory runs used seeds 0-1, which are separate from the result above, and their logs are not included. Each run
is compared with plain AdamW on the same seed and horizon. Half-horizon runs use matrix wd 2.0, so lr·wd·T equals the
4950-step setting; the lr and betas rows keep matrix wd at 2.0.

| setting | steps | n | val loss vs AdamW |
|---|---:|---:|---:|
| gamma 0.0125 | 2475 | 2 | +0.0001 |
| gamma 0.025 | 2475 | 2 | +0.0074 |
| gamma 0.025, no clipping | 2475 | 2 | +0.0077 |
| gamma 0.05 | 2475 | 2 | +0.0184 |
| gamma 0.025, matrix lr 1.3e-3 | 2475 | 1 | +0.0071 |
| gamma 0.025, matrix lr 0.7e-3 | 2475 | 1 | +0.0255 |
| gamma 0.025, betas (0.95, 0.99) | 2475 | 1 | +0.0442 |
| gamma 0.025 | 4950 | 2 | +0.0051 |

The trend is monotone in gamma, and removing the clipping does not change the picture.

This result is part of the 创智学院凸优化课程大作业 (convex optimization course project).
