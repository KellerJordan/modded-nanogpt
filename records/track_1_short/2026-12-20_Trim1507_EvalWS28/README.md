# Track 1: PR #433 with 16 fewer steps and a 28-block final-validation window

Two config values on top of **PR #433** (`4b03203`), no other code changes:

- `SCHEDULE_GROWTH_STEPS` `48 -> 32`: `1,523 -> 1,507` steps (`414,711,808` tokens). The steps come out of the batch-24 stage, as in the earlier trims, and keep the mod-4 parity of every later boundary.
- `WS_POST_YARN_EXT` `20 -> 28`: the final validation's long attention window is 28 blocks instead of 20. Training is unchanged.

**This is mostly a step cut.** PR #433 finished at a mean `val_loss` of `3.2761`, well under `3.28`; this record spends most of that margin. See "How much of this is more than a step cut" below.

## Summary (one 8xH100 node, one job)

| Arm | Runs | `train_time` | `val_loss` | Runs `<= 3.28` |
| --- | ---: | ---: | ---: | ---: |
| **Candidate (1,507 steps, eval window 28)** | **32** (`500..531`) | **`26,625.7 +/- 12.6 ms`** (median `26,626.5 ms`) | **`3.2787595 +/- 0.0020024`** | 23/32 |
| Unmodified **PR #433** (`4b03203`), run before and after | 4 (`500..503`) | `26,966.25 ms` | `3.2768458` | 4/4 |

- **Rule 1 (mean `val_loss <= 3.28`, one-sided `p < 0.01`, all runs count):** `t = -3.5043`, `df = 31`, **`p = 7.08e-4`**. Nine single runs are above `3.28` (max `3.2828841`).
- **Timing against the same-node baseline:** **`-340.6 ms` (`-1.26%`)**. The baseline reproduces PR #433's published `26,967.9 ms` (`26,966.25 ms` here).
- **Loss against PR #433 on the same seeds:** `+0.00225 +/- 0.00068` against the published values for seeds `500..515` (n=16); `+0.00276` against the same-node baseline for seeds `500..503` (n=4).
- **No extra `torch._inductor.config` or `torch.compile` flags.** The data pipelines are untouched.

## How much of this is more than a step cut

- **Step cost.** On an 8xH200 box, trimming PR #433 by 8 and by 12 steps cost `+0.00145` and `+0.00206` in `val_loss` (n=8 each, same seeds as the published runs), so about `0.00018` per step. A plain 16-step cut should therefore cost about `+0.0028`. Data: `supplementary_8xH200/step_trim.csv`.
- **Eval window.** Re-running the final validation on the same trained weights (two unmodified PR #433 runs, seeds 500 and 501, 8xH200) gave `-0.00039` and `-0.00043` for a 28-block window against 20 blocks. 24 blocks gave `-0.00019` / `-0.00027`, and 16 blocks `+0.00060` / `+0.00068`. Data: `supplementary_8xH200/eval_sweep.txt`.
- **Net.** All of the time saved is the 16 steps. The window pays back the loss of 2 to 3 of them (roughly 50 ms of run time); the other 13 to 14 spend margin PR #433 had. At equal loss, this record is therefore only about 0.2% ahead of PR #433 with a plain step cut.
- The same sweep found no gain from logit temperature or from the copy-gate bias and gain, and a separate screen of ten learning-rate-floor, cooldown and tail-averaging settings (3 seeds each) found nothing outside noise.

## Notes

- Run order: PR #433 unmodified (seeds 500, 501), candidate (seeds 500..531), PR #433 unmodified (seeds 502, 503). Each arm is one compiled process with per-trial seeds through `SCREEN_SETTINGS`, the same way PR #433 ran its 16 seeds.
- The seed list and `n = 32` were fixed before the run. Every run is in `runs.csv`.
- The window value was chosen from the two-seed sweep above, which reads the validation set; the 32-seed run then used that fixed value.
- The validation forward passes are off the clock in this codebase, so the window change does not affect `train_time`.
- Hardware: 8x NVIDIA H100 80GB HBM3, driver `595.112.13`, a rented node (not the official timing machine). Image `nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04`, `torch 2.10.0+cu128`.
- The 8xH200 runs are about 32% slower per step than H100 and are used here only for losses.
- `supplementary_8xH200/eval_sweep.txt` came from a local patch that re-runs the final validation with different settings; that patch is not part of this PR.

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
python records/track_1_short/2026-12-20_Trim1507_EvalWS28/verify.py
```

Credits: everything except the two config values is **PR #433** and the PRs it builds on (**#430**, **#422**, **#416** and earlier), with `devenpzak/flash-attn3-12864`, `quack-kernels` and `zhehangdu/polar-switch`.
