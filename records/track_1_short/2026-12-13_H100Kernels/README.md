# Track 1: H100 kernels and n-gram overlap on #416

One full unseeded run per version on the same 8x H100 80GB HBM3 node.
Times are the final `step:1049/1049 val_loss:` times, not the preceding training-only lines.

| Version | Time | Validation CE | Peak allocated |
| --- | ---: | ---: | ---: |
| [#416](baseline_416/b0713afa-a722-476c-bb52-615c23b39e34.txt) | 29.397 s | 3.2760 | 34,310 MiB |
| [This PR](this_pr/1a5ec6d2-d6d2-4cd4-9229-ff675ec3b073.txt) | 27.816 s | 3.2773 | 35,692 MiB |

Elapsed time fell by 1.581 s (5.38%). Peak allocation rose by 1,382 MiB.
These are individual observations, not estimates of the mean or a test of loss equivalence.

## Where the time changed

Differences of cumulative `train_time` at common log points, in milliseconds.
These are intervals, not isolated kernel ablations. The last row before the total
is the time between the last training line and the final loss line.

| Steps | #416 | This PR | Saved |
| --- | ---: | ---: | ---: |
| 1-275 | 4175 | 3932 | 243 |
| 276-600 | 8310 | 7888 | 422 |
| 601-850 | 9407 | 8919 | 488 |
| 851-975 | 4726 | 4467 | 259 |
| 976-1049 | 2586 | 2457 | 129 |
| Final timing increment | 193 | 153 | 40 |
| Total | 29397 | 27816 | 1581 |

## Implementation

- Short-window attention: flatten the packed sequence, reuse document bounds and specialize forward and backward tiles for the 64-wide QK layers. Retain the separate backward window and FA3 for the other paths.
- MoE and MLP: combine router scoring and dispatch preparation, fuse gate gradients with gradient gathering, and combine routed input gradients with the router contribution. Change the dense Gluon tile order and pipeline the backward epilogue.
- Projections and FP8: select cuBLASLt plans by shape, split the projection weight-gradient reduction, and refresh FP8 weights directly from strided banks. Pack both stratified CPLM gradient lookup values into one shared table.
- N-grams: apply signs during scatter. On non-update steps, overlap scatter with optimizer work and join before buffer reuse. Use 48 CTAs for the n-gram NCCL group.

The model, training objective, token streams, optimizer hyperparameters, 981 + 48 + 20 steps,
validation procedure and timer are unchanged from #416. No changes to `torch.compile`
or Inductor flags between versions. Both launches set `TORCHINDUCTOR_COMPILE_THREADS=1`.
Reductions and rounding **are not bitwise identical**.

## Checks and reproduction

[Startup checks](checks.txt) are the `check]` lines from the optimized run's stdout.
Maximum observed relative L2 errors against the reference paths: online attention
0.002604 (40 checks, rounded up), flat attention backward 0.000116 (64), split
projection gradient 0.000302 (32). These checks cover warmup inputs, not all inputs.

Use the default #416 setup and FineWeb shards, with Python 3.12.8, PyTorch 2.10.0+cu128,
Triton 3.6.0, FA3 and `libcublasLt.so.12`. Run separately at `2701354` and at this PR:

```sh
TORCHINDUCTOR_COMPILE_THREADS=1 python -m torch.distributed.run --standalone --nproc_per_node=8 train_gpt.py
```

Leave `TRAIN_SEED` unset and use the default `EXACT_LEVERS` (pre-scatter required).
The kernels target the default shapes and H100; cuBLASLt heuristic ordering can vary by version.
Both logs include the source at launch. Only the local data root was replaced with
`$DATA_PATH`. The submitted Python differs from the optimized log only in formatting
and comments, checked by comparing parsed syntax trees for all 67 files.
