# Does the packed projection gradient help on its own?

On a single H100, the fused backward was faster by paired median in **16/16** cases against a separate dV copy and **16/16** against an intermediate dense dQK. The median differences across cases range from +0.630 to +2.701 microseconds for the separate copy and +45.373 to +180.346 microseconds for dense dQK. These timings cover only the local backward operation.

Three variants use the same QK gradient equations. The production kernel writes dV while computing dQ and dK. The split variant writes dQ and dK into the final layout and launches another kernel just for dV. The dense variant first writes a contiguous dQK buffer and then assembles the projection gradient. Incoming gradients have either separate storage (token stride 1,024) or a view into a packed tensor (stride 3,072).

Each shape uses three CUDA graphs. One block of three rounds warms them up. The next eight blocks balance the three possible positions of each variant with cyclic permutations of a randomized order. Each sample times five graph replays and the table gives microseconds per replay. The final columns compare each alternative with the production result in the same round. Positive differences favor the production kernel. Each row contains 24 rounds on a single device with reused buffers.

| Tokens | Key offset | Stride | Fused | Split | Dense | Split − fused | Dense − fused |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 16,384 | No | 1,024 | 95.245 | 97.014 | 141.645 | +1.798 | +46.451 |
| 16,384 | No | 3,072 | 95.696 | 97.504 | 142.102 | +1.789 | +46.458 |
| 16,384 | Yes | 1,024 | 95.866 | 97.120 | 141.251 | +1.200 | +45.373 |
| 16,384 | Yes | 3,072 | 96.237 | 97.533 | 141.731 | +1.299 | +45.574 |
| 32,768 | No | 1,024 | 186.816 | 188.237 | 277.626 | +1.363 | +90.749 |
| 32,768 | No | 3,072 | 187.133 | 188.688 | 278.528 | +1.549 | +91.328 |
| 32,768 | Yes | 1,024 | 187.168 | 187.862 | 276.870 | +0.630 | +89.638 |
| 32,768 | Yes | 3,072 | 187.613 | 188.973 | 278.246 | +1.357 | +90.627 |
| 49,152 | No | 1,024 | 277.526 | 279.034 | 413.411 | +1.520 | +135.866 |
| 49,152 | No | 3,072 | 278.864 | 279.859 | 415.731 | +1.043 | +136.931 |
| 49,152 | Yes | 1,024 | 277.933 | 279.376 | 412.790 | +1.434 | +134.877 |
| 49,152 | Yes | 3,072 | 279.290 | 280.502 | 415.030 | +1.235 | +135.722 |
| 65,536 | No | 1,024 | 368.544 | 369.958 | 548.813 | +1.338 | +180.317 |
| 65,536 | No | 3,072 | 370.579 | 372.614 | 550.899 | +1.971 | +180.346 |
| 65,536 | Yes | 1,024 | 369.642 | 370.410 | 547.766 | +0.806 | +178.179 |
| 65,536 | Yes | 3,072 | 370.362 | 372.998 | 550.042 | +2.701 | +179.802 |

All outputs were finite. The dV channels matched the incoming dV exactly. The largest dQK relative L2 difference was 0. Checks cover the initial results and replay after changing the gradients and invalidating the destination buffers. Compiler scheduling, attention, matrix multiplication and distributed overlap can all change the effect in a trainer. Use the separate [whole-layer measurements](README.md) and training controls for those questions.

[Raw samples](packing/test.jsonl) · [Console](packing/test.txt) · [Device](packing/status.txt) · [Implementation](test_packing.py)

Run `python -B audit_packing.py` to check all measurements. For a new H100 run with the [specified dependencies](../candidate-X/README.md), use `python -B test_packing.py "$SCRATCH/packing.jsonl"` with a fresh output path. No model weights or dataset are required.
