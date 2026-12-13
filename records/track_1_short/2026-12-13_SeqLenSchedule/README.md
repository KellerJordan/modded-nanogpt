# Track 1: compute-optimal attention-window schedule (1194 → 1175 steps)

This PR changes one thing in record #92 ([#360](https://github.com/KellerJordan/modded-nanogpt/pull/360)): **the attention window schedule**. It also cuts the step count by 19. The windows now grow in 7 steps instead of 4. The long-window layers also train at the validation window (2560 tokens) for the last 18 % of training. The batch, learning rate, data, architecture and optimizer are the same as in record #92.

| 12 seeds per arm, one 8xH100 node, one session | steps | val loss | p (mean < 3.28) | time (s) |
|---|---:|---|---:|---|
| Record #92 | 1194 | 3.2764 ± 0.0013 | 4.9e-7 | 41.049 ± 0.070 |
| **This PR** | **1175** | **3.2772 ± 0.0024** | **8.1e-4** | **40.207 ± 0.030** |
| Record #92, step count cut to 1175 | 1175 | 3.2808 ± 0.0027 | 0.83 | 40.392 ± 0.030 |

- **0.842 s faster than record #92 (−2.05 %).** The time is lower for all 12 paired seeds (paired one-sided p = 1.2e-13).
- **The mean loss is below 3.28 with p = 8.1e-4.** All runs count, and none diverged.
- **The PR beats a plain step cut.** At the same 1175 steps, the loss is 0.0036 lower than record #92 cut to 1175 steps. It is lower for all 12 seeds (paired p = 4.6e-9). The cut alone misses 3.28.

![final loss vs training time](results.png)

## The change

The schedule is in the new `WINDOW_SCHEDULE` table in `track_1_short/config.py`. Each entry is `(start as a fraction of the total steps, ws_short, ws_long)` in 128-token blocks. The table replaces the per-stage `window_sizes`. Batch sizes and sequence lengths still follow the stage table.

| | long window (layers 3, 10), tokens | short window (layers 0, 1, 2, 5, 8), tokens |
|---|---|---|
| Record #92 | 384 → 896 → 1408 → 1664 (at stage boundaries) | 128 → 384 → 640 → 768 |
| This PR | 384 → 512 → 640 → 896 → 1152 → 1664 → 2560 | 128 → 256 → 384 → 512 → 768 |

![window schedules](window_schedule.png)

How the schedule was made:

- **The long window.** The long window sequence length schedule comes from minimizing a convex surrogate model. It follows a fixed number of tokens per step with record #92. At each step, the rule picks the context length `s` that minimizes a sum of three terms:
  - a gradient-variance term that grows with `s` and with the learning-rate weight of the step;
  - a truncation-bias term between sequence length `s` and the validation window `H` = 2560;
  - an attention-compute penalty term.

  The compute weight is chosen so that the total attention budget equals record #92's. From our optimal sequence length schedule, high-learning-rate steps get short, cheap windows at the beginning. The low-learning-rate tail trains at the full validation window. The tail is where most of the gain comes from.
- **The short window.** It follows the long window: `ws_short = min(6, round(0.46 · ws_long))` blocks.

## Code

There are 42 added and 9 removed lines in 4 files. The schedule ships as a fixed table of 7 entries. It was computed offline, so the trainer has no new code path or dependency for it.

- `track_1_short/config.py`:
  - adds the `WINDOW_SCHEDULE` table. The 6/13-block entry is a short intermediate stage before the jump to 20 blocks, because a direct 9 → 20 jump diverged in development;
  - changes `NUM_SCHEDULED_ITERATIONS` from 1122 to 1103 (1103 + 52 growth + 20 extension = 1175 steps).
- `track_1_short/schedule.py`:
  - computes the per-step windows `window_sizes(step)`;
  - asserts that every window change grows `ws_long`, because YaRN rescales at each change.
- `track_1_short/training.py`:
  - reads the window from the schedule, not from the stage;
  - adds the window-change steps to the transition steps, so CUDA-graph capture and warmup cover them.
- `track_1_short/perf/cuda_graphs/capture_plan.py`:
  - keys the per-step graph on the scheduled window;
  - raises `WARMUP_STEP_BUDGET` from 40 to 48. The extra window transitions need 44 warmup steps. Warmup is untimed.

The train and validation token streams do not change.

## Method of measurement

- **Setup.** Each round ran 3 arms on one 8xH100 80GB HBM3 node (driver 595.112.07, PyTorch 2.10.0+cu128, the stack of record #92):
  - `baseline/`: stock record #92 at upstream `4ea6b93`;
  - `this_pr/`: this branch with no environment variables;
  - `step_cut/`: record #92 with `NUM_SCHEDULED_ITERATIONS=1103`.
- **Seeds.** There were 12 rounds. Round `r` used `TRAIN_SEED=r` for all 3 arms, and the arm order rotated each round. The seeds were fixed before the session (1 to 12), and every run is counted.
- **Hardware speed.** Record #92 measured 41.05 s on this node, and 39.91 s in its own PR. The node is about 3 % slower, so all times above are same-node comparisons.
- **Logs.** All logs are in `baseline/`, `this_pr/` and `step_cut/`. The per-seed numbers and the test code are in [`statistics.md`](statistics.md).

## Buffer use

The mean loss is 0.0008 above record #92's (3.2772 vs 3.2764, paired p = 0.94 for "lower"). This uses part of the 3.28 buffer. To compare at equal loss, we interpolate linearly between the record (1194 steps) and the step cut (1175 steps). A plain step cut reaches 3.2772 at about 1190.6 steps, which takes about 40.93 s. This PR takes 40.21 s, so it is about 0.72 s faster at equal loss.

## Relation to open PRs

[#418](https://github.com/KellerJordan/modded-nanogpt/pull/418) also changes attention windows on top of record #92. It narrows the paired-head layers 0, 2 and 5 to 64/128 tokens, with a separate per-stage window for those layers. This PR does not change the per-layer window structure. It changes when the shared short/long windows grow. The two PRs touch the same files (`config.py`, `training.py`, `capture_plan.py`), so whichever merges second needs a rebase. We have not measured the combination.

## Reproduce

Requirements are the same as record #92 (see its README).

```bash
python data/cached_fineweb10B.py 9
bash run.sh
```

## Authors

Kang An (@ErstinAn), Zhiqi Bu, Jiaxiang Li
