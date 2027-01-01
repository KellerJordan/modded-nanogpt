# What the paired results measure

| Seed | First | #457 (s) | Proposed (s) | Saved (s) | #457 loss | Proposed loss |
|---:|---|---:|---:|---:|---:|---:|
| [901](candidate-X/confirmation/901/scores.jsonl) | Proposed | [801.434](candidate-X/confirmation/901/01-base-901.txt) | [785.506](candidate-X/confirmation/901/00-trial-901.txt) | +15.928 | 2.91773319 | 2.91844392 |
| [902](candidate-X/confirmation/902/scores.jsonl) | #457 | [804.858](candidate-X/confirmation/902/00-base-902.txt) | [788.455](candidate-X/confirmation/902/01-trial-902.txt) | +16.403 | 2.92025948 | 2.91905308 |
| [903](candidate-X/confirmation/903/scores.jsonl) | Proposed | [802.654](candidate-X/confirmation/903/01-base-903.txt) | [786.385](candidate-X/confirmation/903/00-trial-903.txt) | +16.269 | 2.91902709 | 2.91943431 |
| [904](candidate-X/confirmation/904/scores.jsonl) | #457 | [803.751](candidate-X/confirmation/904/00-base-904.txt) | [787.801](candidate-X/confirmation/904/01-trial-904.txt) | +15.950 | 2.91955590 | 2.91901207 |
| [905](candidate-X/confirmation/905/scores.jsonl) | Proposed | [799.814](candidate-X/confirmation/905/01-base-905.txt) | [783.704](candidate-X/confirmation/905/00-trial-905.txt) | +16.110 | 2.91783452 | 2.91802621 |
| [906](candidate-X/confirmation/906/scores.jsonl) | #457 | [800.288](candidate-X/confirmation/906/00-base-906.txt) | [783.418](candidate-X/confirmation/906/01-trial-906.txt) | +16.870 | 2.91664553 | 2.91685963 |
| [907](candidate-X/confirmation/907/scores.jsonl) | Proposed | [804.994](candidate-X/confirmation/907/01-base-907.txt) | [789.008](candidate-X/confirmation/907/00-trial-907.txt) | +15.986 | 2.91719055 | 2.91692209 |
| [908](candidate-X/confirmation/908/scores.jsonl) | #457 | [805.417](candidate-X/confirmation/908/00-base-908.txt) | [788.437](candidate-X/confirmation/908/01-trial-908.txt) | +16.980 | 2.91936922 | 2.91895485 |
| **Mean** | | **802.90125** | **786.58925** | **16.31200** | **2.91845194** | **2.91833827** |

## Timing, validation and memory

All 8 seed pairs compare the same 4,150 updates to [the pinned parent](https://github.com/KellerJordan/modded-nanogpt/tree/63a7343e5ab799b313be503cc3bd1c39ed424115). The [analysis plan](candidate-X/design.md) uses a one-sample Student test on final candidate losses and a two-sided paired t interval on seconds saved. One seed pair contributes one difference. We used all completed pairs. Mean loss change -0.00011367, paired 95% interval [-0.00062758, 0.00040025]. The test against 2.92 asks whether the candidate meets the target. Differences in loss between arms are a separate question.

Mean improvement 16.3120 seconds (2.032%), paired 95% interval [15.9668, 16.6572] seconds. Candidate mean loss 2.91833827, upper 99% bound 2.91938655, one-sided p = 0.001038937. Individual losses range from 2.91685963 to 2.91943431. See [the source logs](comparisons.md) and the [full summary](candidate-X/analysis/summary.json).

Mean wall times, with compilation, warmup, evaluation and process overhead, were 1769.00 seconds for the control and 1586.97 seconds for X. The trainer excludes those overheads from the reported benchmark times. Mean peak allocated memory over training and evaluation, taking the maximum across ranks for each run, was 49.686 GiB for the control and 49.624 GiB for X.

## Dependence and order

Control first 16.5508 seconds saved, candidate first 16.0733. The secondary order-adjusted interval is [16.0087, 16.6153] seconds. Dropping one seed pair gives a range of mean savings of [16.2166, 16.3669] seconds. The one-sided sign test has p = 0.00390625. Both tests rely on assumptions about the seed pairs. Different pairs can have correlated performance because they share machines or network conditions.

| Driver | Seed pairs | Mean saving (s) |
|---|---:|---:|
| 570.124.06 | 2 | 16.1765 |
| 595.58.03 | 6 | 16.3572 |

The [allocation map](candidate-X/allocations.csv) groups consecutive pairs. The following sensitivity analysis gives each group the same weight. With few groups, estimates of tail probability are imprecise. The driver comparison also mixes scheduling and hardware effects.

| Group | Count | Mean saved (s) | Mean candidate loss | 99% upper loss | Leave-one-group-out saving range (s) |
|---|---:|---:|---:|---:|---:|
| Allocation | 6 | 16.2538 | 2.91855413 | 2.91959297 | [16.2527, 16.3669] |
| Host | 6 | 16.2538 | 2.91855413 | 2.91959297 | [16.2527, 16.3669] |

Run `python -B robust_medium.py` and `python -B allocations.py` inside candidate-X. [Allocation notes](candidate-X/allocations.md) describe the execution plan.

## Where time accumulated

The [layer-based projection](layer-study/forecast.md) predicted savings of 16.830 s overall and 12.759 s between updates 1,250 and 4,000. Observed savings were 16.3120 s and 12.5171 s. We subtracted the [synchronized clock readings](candidate-X/analysis/boundaries.csv) at each interval's endpoints.

| Update interval | Mean saved (s) | Mean saved per update (ms) | Faster pairs |
|---|---:|---:|---:|
| 0–1,000 | 2.0856 | 2.086 | 8/8 |
| 1,000–1,250 | 1.0779 | 4.311 | 8/8 |
| 1,250–4,000 | 12.5171 | 4.552 | 8/8 |
| 4,000–4,150 | 0.6314 | 4.209 | 8/8 |

The 1,250–4,000 interval accounted for 76.7% of the observed time saving and 66.3% of the updates. The early steps use smaller batches. These intervals include more than one precision and window setting. GPU operations can overlap, so the table cannot attribute time to an individual kernel.

The original two training pilots saved 16.1645 seconds on average. Applying the kernel only to the four offset layers saved 5.6155 s. All-layer fusion alone saved 3.1360 s. The view alone cost an extra 0.8545 s. Adding the kernel on top of the view saved 16.7980 s. The [two estimates of the interaction](comparisons.md#interaction-in-the-exploratory-pairs) are 13.6620 s and 13.8830 s. They share data and have only two pairs per contrast. They are exploratory.

## What each control can establish

- The [four-way layer test](layer-study/README.md) measures synthetic attention and gradient propagation. The combination won all 11 median comparisons. The [compiled-code check](layer-study/compiler.md) found changes in backward call sites. Neither determines production bandwidth or total kernel launches.
- The [forward placement test](layer-study/placement.md) compares two fused variants. It estimates about two milliseconds over a training run. The [gradient layout test](layer-study/packing.md) isolates different ways to produce the packed projection gradient. These microbenchmarks use a different clock and cannot be added to the training result.
- A [shorter #457](time-control/README.md) used 4,065 updates. The shorter control averaged 783.9875 s and loss 2.92114103. The 4,150-step X averaged 784.1850 s and loss 2.91860771 in these pairs. This is a two-seed time-budget check. No timing or loss is interpolated between runs.
- The two historical comparisons include 254.8550 s of average difference. The archive uses a different 4,740-step schedule and its own key shift and reset. See [the compatibility details](candidate-X/integration/README.md). Credit for this full difference spans the [whole stack](candidate-X/lineage.md).

## Numerical limits

The [address and adjoint tests](candidate-X/verify_layout.py) and [finite differences](candidate-X/check_math.py) cover boundary cases. Production assumes one flattened, even-length BF16 sequence, eight heads of width 128 and fixed trigonometric buffers. The derivative supports first-order training. Validation uses the parent operations.

The [initial layer screen](layer-study/README.md) found up to 3.13% relative L2 difference in a two-element scale gradient. In [30 additional cases](layer-study/gradients.md), the largest such discrepancy was about 2.50%. The maxima for outputs, input gradients and projection gradients in the follow-up were below 0.020%, 0.265% and 0.208% respectively. These exercises do not establish identical optimization trajectories. The final-loss test is essential. See [the development record](candidate-X/development.md) for discarded variants and the coverage bug fixed before the confirmation series.

Built on [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457), including [#449](https://github.com/KellerJordan/modded-nanogpt/pull/449) and [#440](https://github.com/KellerJordan/modded-nanogpt/pull/440). Thanks to the authors of [#261](https://github.com/KellerJordan/modded-nanogpt/pull/261), [#169](https://github.com/KellerJordan/modded-nanogpt/pull/169) and [#335](https://github.com/KellerJordan/modded-nanogpt/pull/335) for MUDD, the key offset and its deterministic semantics. The fused kernels in [#344](https://github.com/KellerJordan/modded-nanogpt/pull/344) and later Track 1 work informed our implementation. We adapted the FA3 view idea from [#387](https://github.com/KellerJordan/modded-nanogpt/pull/387) and [#396](https://github.com/KellerJordan/modded-nanogpt/pull/396). [Detailed attribution](candidate-X/lineage.md) · [Prior implementations](candidate-X/related.md).

Developed for **Convex and Nonlinear Optimization (凸优化与非线性优化)** at **Shanghai Innovation Institute (SII, 上海创智学院)**. Codex assisted with implementation, experiments, analysis and drafting.
