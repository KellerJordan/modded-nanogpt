# Sensitivity of the two learned attention scales

The [initial layer study](README.md) measured a largest relative L2 difference of 3.13% for a pair of scalar gradients. They scale the QKV and output projections. We kept that observation and ran a separate diagnostic to see whether the difference appeared when only the FA3 view changed. All 30 cases completed on one H100. Neither experiment provides a bound on future runs.

## Paired tensors

Eight typical settings, one low-amplitude setting and one with five input rows set to zero were each repeated at seeds 28741–28743. The table compares X (training kernel plus view) with the original #457 attention layer. The denominator of each relative error is the norm of the corresponding reference tensor. The last two columns refer to the **same** case as the largest relative scale error in that row. With two components the scale norm can be small compared with that of a full matrix.

| Inputs | Samples | Largest output error | Largest input gradient error | Largest projection gradient error | Median scale error | Largest scale error | Absolute scale difference there | Reference scale norm there |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Typical | 24 | 0.0001901 | 0.0026406 | 0.0020735 | 0.0041442 | 0.0213771 | 4.0078 | 187.481 |
| Low amplitude | 3 | 0.0001497 | 0.0023480 | 0.0015878 | 0.0095515 | 0.0249967 | 0.5001 | 20.008 |
| Zero rows | 3 | 0.0001640 | 0.0022750 | 0.0014904 | 0.0034853 | 0.0069037 | 1.0000 | 144.849 |

In the 24 typical cases S (view alone) had identical outputs to Base and a maximum relative scale gradient difference of **1.81%**. X compared to S reached **0.70%**. X compared to R (fusion alone) had identical outputs and identical scalar gradients in all 30 cases. The largest X vs S scale difference across all cases was **1.40%**, on the input with zero rows. A view can change the compiled backward graph even if its forward values match exactly. These comparisons do not isolate the effects of different kernel reductions or repeated backward launches. We cannot attribute the differences to a small reference alone, and we do not claim bitwise equivalence of training.

## Boundaries and interpretation

In each case all four layers preserved the prefix when we replaced inputs from index 1,397 onward, exactly at the start of a document. Later outputs changed. In the 21 shifted cases the two stationary slices on that row also matched the previous unshifted key, and rotating slices came from the current row. This preserves the parent's convention of shifting over the flattened stream. It can carry information **from an earlier document**, never a later token in this shift. The synthetic controls use no FineWeb data. For the analytic indexing and adjoint check see [the CPU reference](../candidate-X/verify_layout.py).

See [all input settings, gradients and distances](scales/bench.jsonl), [console](scales/bench.txt) and [device](scales/status.txt). Recheck using `python -B audit_scale_grad.py`. On the specified H100 configuration with the same FA3 build, rerun with `python -B test_scale_grad.py "$SCRATCH/scales.jsonl"` using a fresh output path. The diagnostic is separate from all training timings.
