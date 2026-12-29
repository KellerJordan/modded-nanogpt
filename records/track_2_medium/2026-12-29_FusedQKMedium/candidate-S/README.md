# Separate singleton-view comparison

For a standalone copy of this control, run [the expansion step](../README.md#recheck-the-results-locally) before using the commands below.

[Protocol](design.md) · [Patch](delta.patch) · [Parent](../candidate-X/source/base/train_gpt_medium.py) · [View only](../candidate-A/source/base/train_gpt_medium.py)

This secondary comparison measures the existing view idea in [#387](https://github.com/KellerJordan/modded-nanogpt/pull/387) and [#396](https://github.com/KellerJordan/modded-nanogpt/pull/396) on [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457). The trial removes a singleton batch axis at the FA3 boundary using squeeze for training. The diagnostic leaves the parent's normalization, rotation, key shift, derivatives, evaluation, optimizer, data, and timing unchanged. The only differences from #457 are visible in the patch.

Use the [paired runner environment](../candidate-X/README.md) in this directory, with one 8×H100 node. Every output must have a fresh path. The first two commands run without GPUs.

```bash
python -B verify_integration.py --mode off --squeeze
python -B reproduce_medium.py --seed 923
python -B reproduce_medium.py --data "$DATA" --seed 923 --out "$SCRATCH/view-923" --run
python -B reproduce_medium.py --data "$DATA" --seed 924 --out "$SCRATCH/view-924" --run
python -B check_session.py "$SCRATCH/view-923" "$SCRATCH/view-924"
python -B check_logs.py "$SCRATCH/view-923" "$SCRATCH/view-924"
```

These results are exploratory. Do not pool them with the eight primary 901–908 pairs. This directory uses the default matched comparison only.
