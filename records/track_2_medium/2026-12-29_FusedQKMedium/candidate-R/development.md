# Development record

## Prior art

The [Track 1 implementation at 4ea6b93](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/qkv_rope.py#L72-L86) normalizes a previous input when the key offset is enabled. Its backward path already uses the next gradient and a special case at the first position. Previous [#344](https://github.com/KellerJordan/modded-nanogpt/pull/344) work covers substantial QK fusion. The contribution tested here is the combination of producer-side stationary stores, a direct packed gradient of the Medium projection, and an integration into the existing #457 training path. No first-in-literature claim is intended.

## Screening history

| Stage | Outcome | Decision |
|---|---|---|
| Initial shift kernel | The synthetic test failed. In one small-tile variant, the first program covered only four out of eight heads of token zero. | Drop the variant. Require coverage of all eight heads in the first tile of the specialized kernel. |
| Stacked QK outputs | The corrected stacked-output prototype was slower than the standalone baseline, including its gradient. | Investigate output layout rather than tuning the window schedule. |
| Separate outputs | Avoid the stacked gradient intermediate. The small standalone forward and backward test favored separate output legs. | Use one explicit V view and directly pack dV with dQ and dK. |
| Final isolated test | [Eight shape and offset cases](micro/test.jsonl), including full rank-local training sizes, reduced local elapsed time by 19.49–30.34%. | Lock the production implementation and compare to unmodified #457 on fresh training jobs. |

This is an exploratory search. Neither the early prototypes nor the one-device microbenchmark is a record run. Earlier experiments used different timing harnesses, so attributing their entire difference to the output layout would be unjustified. We also explored an unrelated Medium FP8 weight-bank change and unrelated short-track kernels. None of those changes is included in this paired comparison.

## Checks

- The CPU index test checks every token's destination and the inner-product identity for the transpose over integers. Per-channel and per-head addressing are checked additionally on the GPU.
- The isolated GPU test covers very short inputs, low-amplitude and zero rows, strided incoming gradients, random adjoints, and both shift settings. For short inputs the test uses a double-precision reference with the same fixed rotary tables. For complete production sizes it compares to a compiled PyTorch reference. Relative L2 at the largest observed error is below 0.000017 for the packed gradient on these inputs. V passes through unchanged.
- Static scope checks compare ASTs after accounting for the new import and log entry, the training branch, and the order of the independent V addition. The scalar schedule functions yield the expected sizes across 4,151 iteration boundaries.
- Numerical proximity at initialization does not imply identical trained weights. Use full training pairs to assess optimization quality. The explicit reset checks and equality of initial validation losses are additional safeguards.
- Two-arm screening jobs are separate from the prespecified confirmation series. Every confirmation job gets new host processes and CUDA contexts for each arm and separate compiler cache directories. The platform may reuse a physical node between jobs.

