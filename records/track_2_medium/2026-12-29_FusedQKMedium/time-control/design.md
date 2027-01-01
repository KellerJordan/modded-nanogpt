# Timing versus quality control

This is a prospective supplementary sensitivity check, written after the first X pilot and before any X confirmation. The primary comparison stays at 4,150 steps per arm. It neither increases the step count of X nor compares times and losses from different runs.

For seed 889, #457 used 803.835 s and achieved 2.91703558. X used 787.475 s and achieved 2.91823769. A gain of 16.360 s might also be attainable simply by reducing training time. In the spirit of [#440](https://github.com/KellerJordan/modded-nanogpt/pull/440), compare X with a shortened version of #457 at an approximately equal time budget. This test is most relevant if X consistently loses accuracy.

Scale 4,150 by 787.475/803.835, rounded to a multiple of five, giving 4,065 updates. Use **4,040 scheduled steps + 25 extension steps** for the short control. The full X schedule is unchanged. The rescaled schedule moves the warmup boundaries and reduces the total number of training targets. Keep the same generator, input data, validation code, loss target and kernel flags. Do not tune the budget further with the confirmation results.

If run, compare on the same single node within each pair, odd seed 921 with X first and even seed 922 with the short control first. Report realized times, loss differences and limitations without extrapolating. The short control is exploratory and ineligible for inclusion in the eight-pair confirmation. A statistically precise claim of commensurate quality would require additional independent matched data. If fewer than two pairs are available, mark this test incomplete rather than inferring a quality advantage.
