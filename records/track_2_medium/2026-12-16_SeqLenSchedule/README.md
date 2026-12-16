# Track 2: compute-optimal attention-window schedule (17.57 → 17.13 min, −26.5 s)

This PR changes two things in record #18 ([#188](https://github.com/KellerJordan/modded-nanogpt/pull/188)): **the attention-window schedule** and **`coordinate_descent_tuning = True`** (allowed on the GPT-2 Medium track). The windows now grow in 8 stages instead of 9, and the long-window layers train at the full validation window (3456 tokens) in the final ~9 % of training (from step 4330 through 4740). The step count (4740), batch-size schedule, learning-rate schedule, data, architecture and optimizer are the same as in record #18.

| 8 paired 8xH100 nodes (each node ran both arms once) | steps | val loss | p (mean < 2.92) | time (s) |
|---|---:|---|---:|---|
| Record #18 | 4740 | 2.9172 ± 0.0008 | 1.1e-5 | 1054.12 ± 3.43 |
| **This PR** | **4740** | **2.9185 ± 0.0005** | **6.5e-5** | **1027.59 ± 5.30** |

- **26.52 s faster than record #18 (−2.52 %), paired by node.** The time is lower on all 8 nodes (paired sd 2.81 s, one-sided p = 1.3e-8). One PR run in round 6 (node 8) had a transient 10.0 s slowdown at steps 4299–4309 and is included; excluding round 6 gives −27.5 s (n = 7), and subtracting the 10.0 s stall gives −27.8 s (n = 8).
- **The mean loss is below 2.92 with p = 6.5e-5.** All runs count, and none diverged.
- **The PR beats a plain step cut.** In an 8-round paired control session (window schedule alone, without `coordinate_descent_tuning`), cutting record #18 to 4640 steps misses 2.92 (2.9200 ± 0.0004, p = 0.43), while the window schedule reaches 2.9192 (p = 1.3e-3) and is 4.1 s ahead of the step-cut line at equal loss (about 11–15.5 s ahead with both changes).

![final loss vs training time](results.png)

## The change

The schedule is in `Hyperparameters.ws_schedule` in `train_gpt.py`. Each entry is `(start as a fraction of the 4700 scheduled steps, ws_long)` in 128-token blocks, replacing the 12-slice uniform `ws_schedule` tuple. The 40 extension steps keep `ws_final = 27` blocks (the validation window). Batch sizes and learning rates still follow record #18's schedule.

| | long window (layers 0, 4, 11, 15), tokens | short window (other 12 layers), tokens |
|---|---|---|
| Record #18 | 384 → 896 → 1408 → 1664 → 1920 → 2176 → 2432 → 2688 → 2944 | 128 → 384 → 640 → 768 → 896 → 1024 → 1152 → 1280 → 1408 |
| This PR | 384 → 512 → 768 → 1024 → 1408 → 1920 → 2816 → 3456 | 128 → 256 → 384 → 512 → 640 → 896 → 1408 → 1408 |

![window schedules](window_schedule.png)

How the schedule was made:

- **The long window.** The long-window sequence-length schedule comes from minimizing a convex surrogate model. It keeps a fixed number of tokens per step with record #18. Under fixed tokens per step, the token-level gradient-variance floor does not depend on the window size `s`, so at each step the rule picks the context length `s` that minimizes a sum of two active terms:
  - a truncation-bias term between context length `s` and the validation window `H` = 3456 tokens (27 blocks), weighted by the step's learning-rate decay factor;
  - an attention-compute penalty term proportional to `tokens_per_step · s`.

  The compute weight is chosen so that the total long-window attention budget is about half (51 %) of record #18's (52 % of attention matmul FLOPs, and −6.0 % total training matmul FLOPs). From our optimal sequence-length schedule, high-learning-rate steps get short, cheap windows at the beginning. The low-learning-rate tail trains at the full validation window (`H` = 3456). The tail is where most of the gain comes from.
- **The short window.** It follows the long window using record #18's rule: `ws_short = min(11, ws_long // 2)` blocks.

## Code

There are 20 added and 15 removed lines in `train_gpt.py` (`train_gpt_medium.py` at the repository root). The schedule ships as a fixed table of 8 entries. It was computed offline, so the trainer has no new code path or dependency for it.

- `Hyperparameters`:
  - replaces `ws_schedule` with the 8 `(start_fraction, ws_long)` entries and sets `ws_final = 27` blocks (matching `ws_validate_post_yarn_ext`).
- `get_ws(step)`:
  - reads `ws_long` from the fractional start table and returns `(min(11, ws_long // 2), ws_long)` on both scheduled and extension steps.
- `TrainingManager.get_transition_steps()`:
  - keys warmup transitions on `(ws_long, batch_size, mtp_len)` because batch-size and MTP changes no longer coincide with window changes. All shapes compile in the untimed warmup.
- `torch._inductor.config.coordinate_descent_tuning = True`:
  - allowed on the GPT-2 Medium track (top-level README note); adds about 20 min of untimed compilation.
- `flash_attn_interface`:
  - uses the pinned FA3 build of `requirements.txt` (`devenpzak/flash-attn3-12864` at revision `64c1e6d1`), because `kernels==0.16.1` blocks the unpinned `varunneal/flash-attention-3` loader without `trust_remote_code`. Both `baseline/` and `this_pr/` use this same loader.

The train and validation token streams do not change.

## Method of measurement

- **Setup.** Each round ran 2 arms on one exclusive 8xH100 80GB HBM3 node (driver 580.178.04, PyTorch 2.10.0+cu128, `requirements.txt`):
  - `baseline/`: record #18 log code ([#188](https://github.com/KellerJordan/modded-nanogpt/pull/188)) with the same pinned FA3 loader;
  - `this_pr/`: `train_gpt.py` with no environment variables.
- **Pairing & seeds.** There were 8 rounds across 8 nodes. Round `r` ran both arms on the same node, alternating order (odd rounds: baseline first; even rounds: this PR first). All runs are unseeded, like record #18, and every run is counted.
- **Gain split.** Earlier paired sessions on the same cluster measured the two changes separately: the attention-window schedule alone saved −19.98 ± 1.27 s (n = 8, p = 3.7e-10), `coordinate_descent_tuning` alone saved −6.85 ± 1.68 s (n = 4, two-sided p = 3.8e-3, +0.0003 loss, p = 0.18), and both together saved −26.71 ± 1.57 s (n = 8), matching the −26.52 s here.
- **Hardware speed.** Record #18 measured 1054.12 s (17.57 min) on these nodes, vs 1041.28 s (17.35 min) in its own PR (~1.2 % slower). Applied to the published 17.35 min, the −2.52 % gain corresponds to about 1015 s (16.92 min).
- **Logs.** All 16 logs are in `baseline/` and `this_pr/`. The per-node numbers, stall sensitivity checks and test code are in [`statistics.md`](statistics.md).

## Buffer use

The mean loss is 0.0013 above record #18's on the same nodes (2.9185 vs 2.9172). This uses part of the 2.92 buffer. In the 8-round window-only paired session, we interpolated linearly between record #18 (4740 steps, 2.9173) and record #18 cut to 4640 steps (2.9200, −22.06 s, p = 0.43). A plain step cut reaches the window schedule's loss (2.9192) at about 4668 steps, where the window schedule alone is 4.1 s faster at equal loss. Including `coordinate_descent_tuning` (−6.85 s at no measurable loss cost), this PR is about 11–15.5 s faster than a plain step cut at equal loss.

## Reproduce

```bash
pip install -r requirements.txt
python data/cached_fineweb10B.py 36     # Track 2 reads more than 24 train shards
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Run from the repository root, or set `DATA_PATH` to the directory holding `data/fineweb10B`.

## Authors

Kang An (@ErstinAn), Zhiqi Bu, Jiaxiang Li
