# Track 1: PR #433 + window schedule (#421) + hit-scaled Adam and paired reach (#423), 1,499 steps

This record combines three open PRs and then cuts steps. On top of **PR #433** (`4b03203`):

- **Attention-window schedule from PR #421**, ported. The long window grows in seven steps and the last ~18% of training runs at the full 20-block window. The schedule itself is #421's, unchanged.
- **Hit-scaled sparse Adam from PR #423** (clean cherry-pick of `90c8d55`).
- **Paired-head reach cap from PR #423** (`bfdfe30`, which carries #418), ported: the paired heads of layers 0, 2 and 5 reach at most 64 tokens back (128 in the last two stages).
- `SCHEDULE_GROWTH_STEPS` `48 -> 24`: `1,523 -> 1,499` steps (`411,566,080` tokens). The steps come out of the batch-24 stage and keep the mod-4 parity of every later boundary.
- `WS_POST_YARN_EXT` `20 -> 28`: the final validation's long attention window is 28 blocks. Training is not affected by this value.

Part of the gain is a step cut that spends loss margin PR #433 had. "How much of this is more than a step cut" below puts numbers on that.

## Summary (one 8xH100 node, one job)

| Arm | Runs | `train_time` | `val_loss` | Runs `<= 3.28` |
| --- | ---: | ---: | ---: | ---: |
| **This record (1,499 steps)** | **32** (`500..531`) | **`26,223.5 +/- 10.6 ms`** (median `26,223.5 ms`) | **`3.2783822 +/- 0.0022218`** | 22/32 |
| Unmodified **PR #433** (`4b03203`), 3 runs before and 3 after | 6 (`500..505`) | `27,026.8 +/- 42.1 ms` | `3.2767938` | 6/6 |

- **Rule 1 (mean `val_loss <= 3.28`, one-sided `p < 0.01`, all runs count):** `t = -4.1189`, `df = 31`, **`p = 1.31e-4`**. Ten single runs are above `3.28` (max `3.2823505`).
- **Timing against the same-node baseline:** **`-803.3 ms` (`-2.97%`)**. The baseline drifted during the job: the three runs before the candidate averaged `27,064.3 ms`, the three after `26,989.3 ms`. Against the three after-runs alone the difference is `-765.8 ms` (`-2.84%`). The candidate's own times did not drift (`26,222 ms` for the first third of its runs, `26,226 ms` for the last).
- **Loss against PR #433 on the same seeds:** `+0.00173 +/- 0.00033` against the published values for seeds `500..515` (n=16); `+0.00168` against the same-node baseline for seeds `500..505` (n=6).
- **No extra `torch._inductor.config` or `torch.compile` flags.** The data pipelines are untouched.

## How much of this is more than a step cut

The 8xH200 runs below are about 31% slower per step than H100 and are used for losses and for relative times only. All loss differences are seed-paired against PR #433's published runs. Data: `supplementary_8xH200/screens.csv`.

| Screen (8xH200) | Steps | Runs | `val_loss` vs #433 | `train_time` (H200) |
| --- | ---: | ---: | ---: | ---: |
| Unmodified #433 | 1,523 | 4 | `-0.00004` | `35,475 ms` |
| A: + hit-scaled Adam | 1,523 | 8 | `-0.00011 +/- 0.00027` | `35,523 ms` |
| B: A + paired-head reach cap | 1,523 | 6 | `+0.00037 +/- 0.00041` | `35,297 ms` |
| C: B + window schedule | 1,523 | 6 | `-0.00215 +/- 0.00027` | `35,272 ms` |
| D: C at 1,499 steps, eval window 28 (this record) | 1,499 | 8 | `+0.00221 +/- 0.00044` | `34,568 ms` |
| Plain step cut of #433, 8 steps | 1,515 | 8 | `+0.00145` | `35,258 ms` |
| Plain step cut of #433, 12 steps | 1,511 | 8 | `+0.00206` | `35,126 ms` |

- **At equal steps** (C against unmodified #433) the three changes together are `0.00215` lower in loss and `0.6%` faster. The loss gain is the window schedule; the time gain is the reach cap; the hit-scaled Adam measured nothing outside noise here (A).
- **Where the time goes on H100.** About `1.9` of the `2.97%` is the 24 steps (`21.3 ms` each in that stage). The rest is faster steps.
- **Where the loss goes.** The 24 steps cost about `0.0044` to `0.0049` (D against C on the same seeds: `+0.0044 +/- 0.0006` with the wider validation window included). The window schedule pays back about `0.0022` and the wider validation window about `0.0005`. The rest, `0.0017` on H100, is margin PR #433 had (`3.2761` published).
- **At equal loss.** A plain step cut of #433 costing the same `+0.0017` would be about 10 steps (`0.00018` per step from the two trims above), or about `0.8%` of the run. So at equal loss this record is roughly **2% ahead of a plain step cut**, and roughly `0.8%` of the `2.97%` is spent margin.
- **Direct check on the same host.** The previous version of this PR was a plain 16-step cut of #433 with the same validation window. On this host a day earlier it measured `3.2787595` at `-1.26%` against its own same-node baseline (n=32, `supplementary_8xH100_stepcut1507/`). This record measures `3.2783822` at `-2.97%`; on the same 32 seeds it is `0.00038 +/- 0.00021` lower in loss.

## Choices that read the validation set

- **Step count.** 1,499 was chosen from screen D (8xH200, 8 seeds), to land about `0.0015` under `3.28`.
- **Validation window.** A two-seed sweep on the trained candidate weights gave about `-0.0005` for 24, 28 and 32 blocks against 20 (`supplementary_8xH200/candidate_eval_sweep.txt`). 28 was already the value from the same sweep on PR #433's weights (`pr433_eval_sweep.txt`).
- **Window schedule.** Three variants of #421's start points were screened (rows `E_*` and `F_*` in `screens.csv`). One looked better at 1,523 steps (`-0.00078 +/- 0.00043` against #421's own, n=6), but not at 1,499 steps (`-0.00020 +/- 0.00040`, n=8). #421's schedule is therefore used unchanged.
- The 32-seed run used these fixed values. Its seed list and `n = 32` were fixed before the run, and every run is in `runs.csv`.

## Notes

- Run order: PR #433 unmodified (seeds 500, 501, 502), candidate (seeds 500..531), PR #433 unmodified (seeds 503, 504, 505). Each arm is one compiled process with per-trial seeds through `SCREEN_SETTINGS`, the same way PR #433 ran its 16 seeds.
- The candidate was applied on the node as a patch against `4b03203`. The job log records the hash of the patched files, and it matches this commit's code.
- Two earlier launches of this job on the same host stopped during setup, before any training: the PyTorch download from the PyTorch index timed out. The third launch installed the same `torch 2.10.0+cu128` release from PyPI. Both arms of the job ran on that install.
- The validation forward passes are off the clock in this codebase, so the validation window does not affect `train_time`.
- The window schedule raises the number of step-graph configurations from 6 to 12 (`WARMUP_STEP_BUDGET` `40 -> 48`). Warmup and compilation are untimed, as before.
- Hardware: 8x NVIDIA H100 80GB HBM3, driver `595.112.13`, 96 CPU cores, a rented node (not the official timing machine). Image `nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04`.
- The 8xH200 screens ran with a local patch that re-runs the final validation under other settings and is not part of this PR. It does not touch training.
- This record is on the #433 line. It does not use the training-shard retrieval of #367, #381 or #399.

## Reproduce and verify

Same setup as PR #433:

```sh
pip install -r requirements.txt
pip install torch==2.10 --index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.0
git clone --depth 1 https://github.com/zhehangdu/polar-switch.git /tmp/polar-switch && pip install --no-deps -e /tmp/polar-switch
python data/cached_fineweb10B.py 8
TRAIN_SEED=500 DATA_PATH=. sh run.sh

# Verify archived logs and statistics (stdlib only):
python records/track_1_short/2026-12-21_WindowSchedule_PairedReach_1499/verify.py
```

## Credits

- **PR #433** and the PRs it builds on (**#430**, **#422**, **#416** and earlier): everything not listed above.
- **PR #421**: the attention-window schedule and its implementation.
- **PR #423** (with **#418**): the hit-scaled sparse Adam and the paired-head reach cap.
- `devenpzak/flash-attn3-12864`, `quack-kernels` and `zhehangdu/polar-switch`.

What is new here is the port of #421 and #423 onto #433, the step count, and the validation window.
