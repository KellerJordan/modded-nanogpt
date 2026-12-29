# Whole attention layer check

For a standalone copy of this control, run [the expansion step](../README.md#recheck-the-results-locally) before using the commands below.

The [single-GPU test](../test_block.py) takes the actual attention definitions from each of the two trainers. It calls the same pinned FA3 implementation with irregular packed input lengths. It exercises query/key/value and output projections, value embeddings, MUDD, gates, YaRN and the backward path. There is no optimizer or language-model dataset in this test.

The six synthetic training cases passed the following checks. All outputs and gradients were finite. Replacing activations from position 2,503 onward left every earlier output exactly unchanged and changed later outputs. A separate evaluation case gave equal outputs. These are scoped tests of this attention layer. They do not independently validate the entire data pipeline or imply identical training trajectories.

| Tokens per device | Shift | QKV | Value path | Parent ms | Fused ms | Time saved |
|---:|:---:|---|---|---:|---:|---:|
| 16,384 | Off | BF16 | Plain | 1.1723 | 1.1932 | −1.78% |
| 16,384 | On | BF16 | VE | 1.4170 | 1.3284 | 6.25% |
| 49,152 | On | FP8 | VE + MUDD | 3.9321 | 3.6333 | 7.60% |
| 65,536 | Off | FP8 | Plain | 4.9250 | 5.0015 | −1.55% |
| 65,536 | On | BF16 | VE + MUDD | 6.4770 | 6.0299 | 6.90% |
| 65,536 | Off | BF16 | VE | 5.8070 | 5.9318 | −2.15% |

Each median covers 15 randomized rounds of 5 replays per arm after 3 discarded rounds. The local timings include backward. Multiple features change between rows. The within-row comparison measures the change at that specific configuration. In particular, one cannot isolate the effect of shift alone by subtracting different rows. These results motivate testing a selective dispatch and a separate view change. Compiler fusion and temporary gradients at the FA3 boundary may explain why standalone transform and attention-layer results differ.

**Numerics.** Maximum relative L2 error was 0.000171 for outputs, 0.002639 for input gradients and 0.002074 for projection weight gradients. The two scale coefficients, which involve a potentially cancelling reduction, reached 0.011283. All are reported in the [raw measurements](test.jsonl). Small tensor errors may accumulate during training. Whole-run loss is tested separately.

**Reproduce.** From the package root, run `python -B audit_block.py` to audit the saved [measurements](test.jsonl). Run `python -B test_block.py "$SCRATCH/new-block.jsonl"` on a single H100 in the specified FA3 environment to repeat the test. The output path must be fresh. [Printed results](test.txt) and [hardware](status.txt) are provided. The stand-alone test sets a compilation cache limit for this shape sweep. Training has exactly the parent's compilation settings.

**Earlier failed harness runs.** An early harness passed the precomputed gate without the gate weight presence marker, causing unused inputs to the autograd test. The next omitted the Python math module from the isolated YaRN namespace. Fixes were confined to this test harness. Neither the training implementation nor the acceptance thresholds changed.
