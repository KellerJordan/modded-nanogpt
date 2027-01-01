# Which change helps a complete Medium attention layer?

For a standalone copy of this control, run [the expansion step](../README.md#recheck-the-results-locally) before using the commands below.

[Follow-up on scalar gradients](gradients.md) · [Direct writes versus reading the previous row](placement.md) · [Packed projection gradient](packing.md) · [Compiler evidence](compiler.md)

A single H100 80 GB ran a 2×2 comparison of four compiled layers using identical synthetic activations, weights, upstream gradients and FA3. Each configuration includes input and output projections, optional value paths, attention, gates and the vector-Jacobian product. There is no optimizer or distributed communication. These are diagnostic layer times. Full training pairs are necessary for a speedrun.

- **Base** is [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457) at 63a7343, with the original selection of the first batch item.
- **R** uses our training-only QK transform and packed gradient on every layer. A key is placed at its final destination as it is produced.
- **S** keeps the original arithmetic and removes the singleton dimension with `squeeze(0)` just before FA3. We borrowed the idea of avoiding unnecessary batch-axis indexing from [#387](https://github.com/KellerJordan/modded-nanogpt/pull/387) and [#396](https://github.com/KellerJordan/modded-nanogpt/pull/396).
- **X** combines R and S. The trainer already asserts a single batch item. Evaluation in all variants retains the original view and computation.

## Observations

Median milliseconds per layer, with backward. The last column measures the extra time saved by combining the changes beyond the sum of the two separate savings, in microseconds. The contrast is 1,000 × (R + S − Base − X).

| Local tokens | Shift | QKV | Values | Base | R | S | X | Extra µs |
|---:|:---:|---|---|---:|---:|---:|---:|---:|
| 16,384 | No | BF16 | VE | 1.2414 | 1.2674 | 1.2656 | 1.2090 | 82.7 |
| 16,384 | Yes | BF16 | VE | 1.4286 | 1.3396 | 1.3884 | 1.2798 | 19.6 |
| 49,152 | Yes | FP8 | VE | 3.9104 | 3.6429 | 3.7785 | 3.4662 | 44.7 |
| 65,536 | No | FP8 | Plain | 4.9265 | 4.9900 | 5.0264 | 4.7204 | 369.5 |
| 65,536 | No | FP8 | VE | 5.1507 | 5.2446 | 5.2235 | 4.9971 | 320.2 |
| 65,536 | Yes | FP8 | VE | 6.1147 | 5.7849 | 5.9922 | 5.5794 | 83.0 |
| 65,536 | Yes | FP8 | VE + MUDD | 6.2093 | 5.8053 | 5.9569 | 5.5418 | 11.1 |
| 65,536 | No | BF16 | Plain | 5.6125 | 5.6626 | 5.6640 | 5.3700 | 344.2 |
| 65,536 | No | BF16 | VE | 5.8858 | 5.9289 | 5.9412 | 5.6701 | 314.1 |
| 65,536 | Yes | BF16 | VE | 6.5700 | 6.1663 | 6.3241 | 5.8981 | 22.3 |
| 65,536 | Yes | BF16 | VE + MUDD | 6.5276 | 6.1313 | 6.3384 | 5.8432 | 98.9 |

VE denotes a value embedding. MUDD adds a value and a precomputed gate from an earlier layer. The four combinations were measured in every round, in randomized order. Each median uses 15 samples of five CUDA graph replays after three discarded rounds. In each of 11 shapes X had the lowest median. In 162 of the 165 within-round comparisons X took less time than Base. These samples share inputs and hardware. They do not count as independent training runs. Some synthetic configurations deliberately stress combinations outside the training schedule.

The four large unshifted cases show a particularly strong interaction. Both individual changes cost time, yet X saves 0.15–0.24 ms per layer. A possible explanation is that a custom operation changes compiler fusion boundaries and makes it harder to absorb a gradient copy from selection. The timing contrast alone cannot identify a kernel or measure actual memory traffic.

## Numeric checks

The harness required matching shapes and dtypes, finite outputs and gradients, and exact agreement for the evaluation case. Perturbing input positions from 2,503 onward left the prefix exactly unchanged and changed later outputs in every training case. The maximum relative L2 error of X vs Base was 0.000186 for the output, 0.002640 for input gradients and 0.002076 for projection weight gradients. The pair of scale gradients reached 0.031279, a larger relative difference that warrants separate reporting. No bitwise training equivalence is claimed. Replacing the view alone preserved the forward result in these cases, while repeated backward computations can vary.

## Reproduction and exclusions

Inspect the [accepted samples](matrix/test.jsonl), [console](matrix/test.txt) and [device](matrix/status.txt) with `python -B audit_matrix.py`. Rerun from this directory using `python -B test_matrix.py "$SCRATCH/fresh.jsonl"` with one H100, PyTorch 2.10.0+cu128, the benchmark FA3 package and a new output path. The harness uses a compilation cache limit for the shape sweep only. Each trial training program keeps the parent's flags. The [test](test_matrix.py) extracts the actual attention definitions from [Base](../candidate-X/source/base/train_gpt_medium.py), [R](../candidate-R/source/trial/train_gpt_medium.py), [S](../candidate-A/source/base/train_gpt_medium.py) and [X](../candidate-X/source/trial/train_gpt_medium.py). S and X here supply just the definitions for the harness.

Our first four-way harness still sampled two arms per round, resulting in unequal sample counts. The automatic audit rejected it. We kept the [excluded samples](excluded/test.jsonl), [original output](excluded/test.txt) and [correction](excluded/correction.patch). The table uses the fresh balanced run only. The compiler may make different fusion decisions inside a full model, so we evaluate X against Base and against S in separate training jobs.

## Early integration failures

When first adapting the two-way attention diagnostic to the MUDD branch, the harness requested a gradient for a gate weight used only as a presence check. The next attempt lacked a math import for YaRN. Both stopped before a complete table. The corrected test excludes that unused gradient, exercises the actual precomputed gate and adds the missing import. Neither partial attempt contributed timings. The later unbalanced four-way diagnostic is separately documented above. The [additive projection](forecast.md) and [compiler observations](compiler.md) are supporting evidence only.
