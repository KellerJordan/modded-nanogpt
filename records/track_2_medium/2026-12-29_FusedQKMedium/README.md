# Track 2 · Fusing QK normalization, RoPE and gradient packing in GPT-2 Medium

[Measured results](comparisons.md) · [Speed and loss by seed](candidate-X/analysis/paired.svg) · [Analysis](discussion.md)

On 8×H100 80 GB, all **eight paired seeds** ran faster than #457 at 4,150 steps. Mean training time fell from **802.901 s to 786.589 s**, a saving of **16.312 s (2.03%)**. The paired 95% interval for the mean saving is 15.967–16.657 s. The candidate's mean validation loss was **2.91833827** with a one-sided 99% upper bound of 2.91938655 (p = 0.001039 against 2.92). All eight runs met the target individually. The parent averaged 2.91845194.

The timing follows #457 and excludes compilation, warmup and validation. Each pair ran on the same devices in separate processes. Six nodes served the eight pairs. Giving each node equal weight instead of each seed yields a mean saving of 16.254 s. See the [allocation details](candidate-X/allocations.md) and [all 16 logs](discussion.md).

Start with the [incremental patch](candidate-X/integration/from-457.patch). It adds one kernel module and edits the attention call site in the [parent from #457](https://github.com/KellerJordan/modded-nanogpt/tree/63a7343e5ab799b313be503cc3bd1c39ed424115). The model architecture, training schedule, data streams, validation path and timer follow the parent.

In training, the kernel normalizes and rotates the query and key heads. In four layers it also writes selected key channels one position ahead. The first key supplies two positions, so its backward pass sums two incoming gradients. The kernel packs the projection gradient in one pass. After the value gates, singleton views avoid extra batch-selection work in the compiled backward pass. The [kernel](candidate-X/source/trial/shifted_rope.py), [compiler observations](layer-study/compiler.md) and [checks of the shift at document boundaries](layer-study/gradients.md) cover different parts of this change.

![Training time saved and paired validation losses across eight seeds](candidate-X/analysis/paired.svg)

The data are from an independent cluster. See [upstream rules](https://github.com/KellerJordan/modded-nanogpt#rules) and the [Medium target](https://github.com/KellerJordan/modded-nanogpt#speedrun-track-2-gpt-2-medium). The project maintainers control official validation and acceptance.

## Recheck the results locally

Run from the top of this directory with Python 3.12 and Git. No GPUs or network access are needed. Keep Python assertions enabled.

```bash
python3 -IB verify.py
```

This reads the native logs, checks the logged code against the associated trainer, checks the reported losses, hardware descriptions and update counts, tests patch application and regenerates the main analysis in a temporary directory. The output should end in `PASS complete offline audit`. The optional check against an external Git checkout has [separate instructions](candidate-X/integration/README.md).

The [direct comparison table](candidate-X/analysis/pairs.csv), [synchronized clock readings](candidate-X/analysis/boundaries.csv), [summary](candidate-X/analysis/summary.json) and [all secondary comparisons](comparisons.md) come from the included evidence. For Track 2, use [check_logs.py](candidate-X/check_logs.py) and [audit_medium.py](candidate-X/audit_medium.py). They use the statistical functions in [pairs.py](candidate-X/pairs.py). Its standalone log parser is specific to Track 1.

The primary experiment in [candidate-X](candidate-X/README.md) is ready to run as checked in. The secondary experiments reuse identical source and parser files listed in [shared.csv](shared.csv). By default the verifier restores them in a temporary directory. To keep a standalone copy for rerunning secondary experiments, run `python3 -IB verify.py --expand /path/to/new-directory`. Inside that expanded copy, run `python3 -IB recheck29.py` directly.

## Run a fresh pair

Follow [environment and data preparation](candidate-X/README.md) first. Use an empty output location on a single 8×H100 node. Set `DATA` to the directory of original FineWeb shards and `SCRATCH` to an existing scratch directory. The normal FA3 path requires the pinned dependency, with an offline option in the runner. The bundled trainer and its runner do not require a local fork of the repository.

```bash
cd candidate-X
python3 -B reproduce_medium.py --data "$DATA" --out "$SCRATCH/pair-901" --seed 901 --run
python3 -B check_session.py "$SCRATCH/pair-901"
python3 -B check_logs.py "$SCRATCH/pair-901"
```

Each invocation launches two fresh distributed training processes in sequence. The same physical node serves both. Run once for each seed from 901 to 908 using a unique output directory. Odd seeds start with the candidate. Even seeds start with the parent. Seeds and run order were fixed in [the design](candidate-X/design.md). Training time as defined by the upstream benchmark is shorter than elapsed time, which also includes compilation, warmup and validation. Budget for both arms. No script in this archive submits jobs or handles credentials.

The six allocations used the included `reproduce_medium.py`, trainers, FA3 provider and data manifest. On the school cluster, a wrapper selected the preinstalled environment, supplied paths to the public shards and the pinned FA3 package, ran the pair in fresh local scratch and copied its logs to persistent storage. The last two allocations each ran two such invocations sequentially. The [execution notes](candidate-X/README.md#credits-and-limitations) describe local runtime settings. For a compatible installation with the same predownloaded FA3 package, append `--offline-fa3-dir "$FA3_DIR"` to the training command above.

## Which evidence answers which question?

| Question | Where to look |
|---|---|
| Is the combined version faster than the parent at the required loss? | [X, 901–908](candidate-X/analysis/pairs.csv) and its [robustness checks](candidate-X/robust_medium.py) |
| How do gradients return through a duplicated first key? | [Derivation](candidate-X/mechanism.md), [integer address test](candidate-X/verify_layout.py), [finite differences](candidate-X/check_math.py) and [device test](candidate-X/test_shift.py) |
| Does the kernel still help when both sides already avoid the batch selection? | [X versus view only](candidate-A/README.md) |
| Are the effects additive? | [All layers alone](candidate-R/README.md), [four shifted layers alone](candidate-V/README.md), [view only](candidate-S/README.md) and [the layer study](layer-study/README.md) |
| Could a shorter parent trade steps for comparable speed? | [Shortened schedule](time-control/README.md) |
| How much of the difference belongs to earlier contributors? | [Provenance](candidate-X/lineage.md), [prior source comparison](candidate-X/related.md), [original Record 18 compatibility patch](candidate-X/historical/upstream440.patch) and [distinct comparisons](comparisons.md) |
| Were earlier failures kept separate? | [Kernel development](candidate-X/development.md), [excluded synthetic measurements](layer-study/excluded/test.jsonl) and [discussion](discussion.md) |

For each complete run, open the numbered TXT files beside the linked per-pair `scores.jsonl`. The wrappers record the order and hardware in `status.txt`. Exploratory runs, standalone timings and the historical comparison are separate from the main statistical test. See the [MIT license](LICENSE). This work was carried out in the context of the Convex and Nonlinear Optimization course at Shanghai Innovation Institute with Codex assistance.
