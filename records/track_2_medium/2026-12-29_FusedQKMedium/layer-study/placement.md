# Is the forward store placement responsible for the speedup?

**Only a very small difference** in this test. An implementation that rereads the previous K row and the proposed direct writes produced exactly equal Q and K outputs at all four sizes. A linear estimate using the paired medians gives **0.0021 s** over a 4,150-step run with four shifted layers. That is far smaller than the full change. The main claim should be about the entire training implementation.

We compare two full-width, BF16, shifted forward implementations in the same layout. One computes the previous head's RMS again, inspired by the access pattern in [#344](https://github.com/KellerJordan/modded-nanogpt/blob/c4c209d1a4715f1835710936e846344dc6287651/triton_kernels.py#L2027-L2040). The other uses the exact forward kernel in the candidate. Different layouts, datatypes and surrounding operations make this unsuitable for evaluating the original short-track code. No training, FA3, backward pass or inter-GPU communication occurs in this test.

| Local tokens | Reread μs | Direct μs | Median paired saving μs | Middle half μs | Faster rounds |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 50.4064 | 50.1872 | 0.2128 | 0.1456–0.2584 | 22/24 |
| 32,768 | 96.9920 | 96.8288 | 0.1408 | 0.0776–0.2240 | 21/24 |
| 49,152 | 143.7760 | 143.5712 | 0.2160 | 0.1352–0.2672 | 23/24 |
| 65,536 | 190.6288 | 190.5536 | 0.1056 | 0.0136–0.1936 | 18/24 |

One H100, two CUDA graphs per shape, ten replays per timed sample, four warmup rounds dropped and 24 paired samples retained. The first condition was balanced within successive pairs of rounds. A median of differences can differ from the difference of medians. Replays share a GPU, buffers and inputs. At this scale cache reuse, clock variability and measurement overhead can matter. We did not measure DRAM traffic. There is no basis here to claim a separate end-to-end record from the store placement.

Read the [individual measurements](placement/test.jsonl) and [device record](placement/status.txt) or run `python -B audit_placement.py`. To reproduce on the GPU, use `python -B test_placement.py "$SCRATCH/placement.jsonl"` in this directory with a fresh output and the specified H100 environment. See [the full layer](README.md) and [compiler evidence](compiler.md) for the other components.
