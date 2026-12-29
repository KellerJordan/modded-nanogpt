# Isolating the effect of the kernel when both versions use squeeze

For a standalone copy of this control, run [the expansion step](../README.md#recheck-the-results-locally) before using the commands below.

Both versions are based on [Track 2 #457](https://github.com/KellerJordan/modded-nanogpt/pull/457). Both replace the singleton batch selection with `squeeze(0)` during training. [#396](https://github.com/KellerJordan/modded-nanogpt/pull/396) and [#387](https://github.com/KellerJordan/modded-nanogpt/pull/387) motivated this detail. The candidate also uses the fused QK transform with producer-side key placement and packed dQKV. This comparison tests the marginal effect of that kernel with the view change held constant. It does not estimate the effect of squeeze alone.

The [incremental patch](delta.patch) here applies to the [squeeze control](source/base/train_gpt_medium.py). It does not apply directly to #457. Use `python -B verify_integration.py --mode all --squeeze` to check the source trees.

Planned exploratory seeds are 899 and 900, in opposite orders. Caches are separate. Use an empty scratch output path on one eight-H100 node in the same environment as the main trial. Run `python -B reproduce_medium.py --seed 899 --run --data "$DATA" --out "$SCRATCH/ablation-899"` and repeat for 900 with another fresh path. The default no-run preflight requires only Python. Use `python -B check_logs.py "$SCRATCH/ablation-899" "$SCRATCH/ablation-900"` to read the completed logs. Report these separately from the eight direct comparison pairs.
