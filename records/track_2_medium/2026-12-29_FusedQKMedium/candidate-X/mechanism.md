# Mechanism and forecast

Written December 29, 2026 while both shifted-head training pilots were queued. This is an engineering prediction. Training times and validation losses must be measured separately.

## What the kernel does

The direct parent is [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457). Each GPU receives a BF16 projection of shape (1,T,3072), viewed as three sets of eight 128-channel heads. In the parent, Q and K receive RMSNorm and a half-truncated rotary transform. Four of the sixteen attention layers also shift the two stationary K ranges, [32,64) and [96,128). The other channels keep their original position. V is a view of the projection, and all later additions and gates remain in the trainer.

Take four input positions A B C D. The stationary lanes must become **A A B C**. Each input head is normalized once. The stationary lanes of row i go directly to row i+1, unless i is the last row. The first row also fills its own slot. The operation follows the flattened token order of the parent, including its behavior at document boundaries. No data from a later token travels to an earlier position.

Given upstream cotangents a b c d, the stationary part of the transpose is **(a+b) c d 0** before backpropagating the rotary transform and RMSNorm. RMSNorm acts on a whole head, so the discarded input lanes can still receive a derivative through the denominator. In backward, reading the selected gradients and writing packed dQKV avoids a separate concatenation. The unmodified V gradient is inserted in its own 1024 channels.

For a head x with n=128, write u = 1/sqrt(mean(x²)+2⁻²³). If g is the gradient after applying the transpose of the rotary transform, dX = ug − xu³ mean(xg). The Triton kernel uses an FP32 reduction over two 64-channel halves. RoPE buffers are fixed for each call. This preserves the intended transform, with different rounding and a potentially different learned trajectory. Validation stays on the parent's path. No change is made to the attention mask, loader, targets, windows, optimizer, model sizes or timing.

## Prior work and scope

The key shift and its deterministic non-overlapping meaning are prior work, see [#335](https://github.com/KellerJordan/modded-nanogpt/pull/335). QK norm, RoPE and their fusion also predate this experiment, including the [short-track approach in #344](https://github.com/KellerJordan/modded-nanogpt/pull/344). The [short-track kernel](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/qkv_rope.py) reads the previous input in the shifted forward path. Here the producer of each Medium head places both half-vectors at their final destinations, with a matching backward gather into one packed BF16 gradient. There is no width reduction, padding, or FP8 conversion in this transform. This is deliberately specialized to the Medium shapes.

## Falsifiable prediction

One GPU, four training sizes, offset on and off. Each measurement covers a forward call and its vector-Jacobian product. A graph is captured separately for each arm, with ten replays per sample. The first four rounds of 24 are discarded for both arms. The arm order is randomized within each round. The reference is a standalone compiled copy of the parent operations. In a complete model the compiler may instead fuse work across this boundary, vary the layout, change register pressure, or overlap work with collectives.

| Local tokens | Steps | Saving per step if additive | Projected contribution |
|---:|---:|---:|---:|
| 16,384 | 344 | 1.304 ms | 0.449 s |
| 32,768 | 344 | 2.423 ms | 0.834 s |
| 49,152 | 344 | 3.594 ms | 1.236 s |
| 65,536 | 3,118 | 4.759 ms | 14.840 s |

Summing 12 ordinary head transforms and 4 shifted transforms per step gives an isolated estimate of 17.36 s. There is no multiplication by the GPU count. This estimate is neither a bound nor an end-to-end result. The strongest evidence would be time saved throughout the final 3,118 steps and in both run orders. Gains confined to startup would not support this mechanism.

Run `python micro_analysis.py` on the packaged measurements. For the complete training traces, compare synchronized cumulative training times at validation boundaries. Do not infer precise kernel times from per-step host-side timestamps.

