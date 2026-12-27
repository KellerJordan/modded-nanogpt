# Shape-aware FP8 and just-in-time MLP activations

Developed for the Convex and Nonlinear Optimization (凸优化与非线性优化)
course at **Shanghai Innovation Institute (SII, 上海创智学院)**.

This branch builds on our [PR #449](https://github.com/KellerJordan/modded-nanogpt/pull/449)
(`759d97e`), which includes and credits Recqvq's
[PR #440](https://github.com/KellerJordan/modded-nanogpt/pull/440).
MUDD, key offsets, and delayed attention windows are prior contributions
(#261, #335, #427, #440). Earlier FP8 MLP/QKV work (#306, #342, #344)
supplies the broader ideas. No priority claim is made for FP8 or activation
recomputation themselves. Codex assisted with implementation, experiment
automation, and analysis.

## Measured change

The candidate keeps all 16 layers, the parent token streams, optimizer,
batch/sequence/window schedules, and BF16 full-vocabulary validation.

* At 32,768 or more local tokens, use FP8 for MLP forward/input-gradient
  contractions while keeping both weight-gradient contractions in BF16.
  The smaller 16,384-token case retains PR #449's selective down projection.
* At 49,152 or more local tokens and the earlier short-window phases
  (`ws_long <= 13`), use per-token/per-output-channel FP8 QKV forward.
  QKV input and weight gradients remain BF16. The final long-window phases
  and every validation use the parent BF16 QKV path.
* Do not retain the BF16 ReLU-squared activation across forward/backward.
  Rebuild it in the derivative/row-quantization kernel that backward already
  requires, then use the original cuBLAS BF16 weight-gradient contraction.
  This changes tensor lifetime, without introducing another activation GEMM.
* All quantization scales come from the current operation. There is no
  delayed, learned, or persistent FP8 scaling state.

The FP8 changes alter numerical training trajectories. Exact checks of the
activation-lifetime change do not imply that the full model is bitwise
equivalent to PR #449. The branch therefore requires fresh statistical
confirmation rather than a systems-only waiver.

## Development result, not confirmation

One exploratory seed (853), one 8×H100 node, 4,150 training steps per arm:

| Arm | Training seconds | Final loss | Peak allocated GiB |
| --- | ---: | ---: | ---: |
| PR #449 matched control | 830.813 | 2.91761875 | 57.62465 |
| Selected FP8 + activation-lifetime candidate | 802.962 | 2.91787124 | 49.68656 |
| Candidate + early skip4, rejected | 778.875 | 2.93976855 | 49.68656 |
| Candidate + early skip6, rejected | 766.769 | 2.95685482 | 49.68642 |

The selected candidate saves **27.851 s (3.3523%)** and **7.9381 GiB
(13.7755%)** relative to the matched control. These are one-seed exploratory
measurements, not a confirmed record. Peak memory is the maximum PyTorch
allocated memory across all eight ranks during formal training plus
validation, excluding warmup; it is not NVML total process memory. Timing
uses the unchanged upstream training timer, which excludes validation.

The two layer-skipping candidates fail the loss target and are not included
in the selected implementation. An earlier seed852 integration attempt was
aborted after a stale batch-size gate was detected; its source and diagnostic
logs are retained. No candidate record claim uses that attempt.

## Fixed independent confirmation

Before observing confirmation outcomes, the source, four new seeds
**861–864**, and order were frozen. Each seed runs a fresh candidate/control
pair on the same 8×H100 host, candidate first on odd seeds and control first
on even seeds. All eight runs are included. Development seeds851–853 are
excluded from the confirmation statistics.

Each run starts from random initialization, trains 1,905,262,592 targets in
4,150 steps, and validates 10,485,760 targets with the unchanged BF16 path.
CPU checks execute the actual schedule/loader methods at all 4,151 step
boundaries. Warmup reset checks cover model/optimizer tensors, YaRN state,
and sparse update masks. The GPU entry repeats 72 production numerical
checks on all eight ranks before the fixed runs. The public portable
reproduction entry is the entry actually used by the experiment.

Publication requires a one-sided loss test against2.92 with `p < .01`,
a 99% upper loss bound below2.92, and a positive lower bound of the paired
95% confidence interval for training seconds saved. If mean loss increases
by more than0.001, an equivalent-loss shorter-step control is required.
There is no optional seed extension based on the observed p-value.

The independent confirmation results are in README.md. Maintainer acceptance is not claimed.
