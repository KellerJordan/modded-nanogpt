# What is already present in other PRs?

On December 29 at 13:16 UTC we enumerated [the upstream repository](https://github.com/KellerJordan/modded-nanogpt/pulls) through Git's public PR refs. The [snapshot](related.csv) covers 350 distinct PR numbers through #459. Several point to the same code. We examined the root `train_gpt_medium.py`, where the candidate would be integrated. We never executed a PR's trainer for this comparison.

| Root Medium file | PR heads | Distinct trainer sources |
|---|---:|---:|
| No such file | 55 | 0 |
| No matching shift indicator found | 58 | 13 |
| Two partial shift assignments and item-zero FA3 inputs | 237 | 12 |

All 12 shifted trainers have assignments to two stationary channel ranges. Four explicitly clone the source slices. All 12 pass `q[0], k[0], v[0]` to variable-length FA3. The candidate's training branch writes stationary K at its destination as it is normalized, directly assembles the projection gradient and passes singleton views to FA3. We found no identical integration in these files.

This is a bounded source comparison. It covers the root trainer in those snapshots. It does not cover every record folder, auxiliary kernel, branch, proposal or unpublished experiment, and says nothing about precedence beyond that set. In particular, the short-track code already fuses related operations. See [the credit table](lineage.md). The model idea was introduced by ClassicLarry in [#169](https://github.com/KellerJordan/modded-nanogpt/pull/169). Separate the model change in [#336](https://github.com/KellerJordan/modded-nanogpt/pull/336) from this implementation of the existing shift.

## Closest implementation precedents

We separately looked for fused implementations in a selection of 154 distinct Python files from PR snapshots starting at #169. The search included short-track training files, Triton modules and attention-related modules. We checked [ten examples](short-examples.csv) of the two QK normalization and rotation forward kernels that integrate the key offset. In each, the code loads the previous row and computes a second reciprocal RMS. See [#344 at its shifted load](https://github.com/KellerJordan/modded-nanogpt/blob/c4c209d1a4715f1835710936e846344dc6287651/triton_kernels.py#L2030) and [a later short-track example](https://github.com/KellerJordan/modded-nanogpt/blob/267a46d06fdc5e1d5d82c377864c0ce0be166275/track_1_short/perf/kernels/qkv_rope.py#L131-L143). The extra read and second normalization motivated writing to a different destination in the Medium kernel.

These examples show that fusion and using a shifted gradient were already known. Their head dimensions and packing can differ. A timing result for a matched reread implementation would only characterize our particular implementation pair. It cannot show that any of the original short-track submissions would have been faster with our layout.

## Supplemental record search

We also inspected files under `records/track_2_medium` for the same set of public heads. A total of 273 snapshots contained this directory. The [file index](medium-examples.csv) lists 64 distinct blobs from 21 record directory names, with one representative commit and path per blob. There were 34 Python sources, 23 Markdown documents and 7 patches. We skipped log, data, result, checkpoint, sample and cache directories and did not search training logs embedded in text files. This search depends on names and keyword patterns.

Seventeen files matched at least one search term. Eight of these were trainers with the key offset, including development variants for [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457). All eight used the two partial slice assignments and item-zero FA3 inputs. Four were duplicates of trainers found in the root comparison. The remaining nine hits included QK normalization, partial rotation and references to previous work. We found no additional implementation of direct K placement with the Medium integration in these files. No time savings are inferred from this search.

## Recheck

The [source check](check_related.py) parses Python without importing or running any of the compared trainers. With no arguments it checks the index alone. A local Git store with the referenced commits, top-level trees and trainer blobs enables the full check without network access.

```bash
python -B check_related.py
python -B check_related.py "$LOCAL_REVIEW_REPOSITORY"
```

The 12 shifted versions are represented by [#217](https://github.com/KellerJordan/modded-nanogpt/pull/217), [#248](https://github.com/KellerJordan/modded-nanogpt/pull/248), [#252](https://github.com/KellerJordan/modded-nanogpt/pull/252), [#261](https://github.com/KellerJordan/modded-nanogpt/pull/261), [#335](https://github.com/KellerJordan/modded-nanogpt/pull/335), [#427](https://github.com/KellerJordan/modded-nanogpt/pull/427), [#440](https://github.com/KellerJordan/modded-nanogpt/pull/440), [#441](https://github.com/KellerJordan/modded-nanogpt/pull/441), [#443](https://github.com/KellerJordan/modded-nanogpt/pull/443), [#449](https://github.com/KellerJordan/modded-nanogpt/pull/449), [#451](https://github.com/KellerJordan/modded-nanogpt/pull/451) and [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457).
