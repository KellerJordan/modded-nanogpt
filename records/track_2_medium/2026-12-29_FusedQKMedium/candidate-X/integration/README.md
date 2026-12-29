# Two ways to reconstruct the tested trainer

Use **one** patch in the root of a fresh checkout at the corresponding commit. No patch is needed to use the [paired runner](../reproduce_medium.py).

| Starting point | Patch | What it includes |
|---|---|---|
| [#457 at 63a7343](https://github.com/KellerJordan/modded-nanogpt/tree/63a7343e5ab799b313be503cc3bd1c39ed424115) | [Incremental diff](from-457.patch) | Our two training-file changes, +139/−8. This is the diff to review. The same edits appear in [delta.patch](../delta.patch) with a different directory prefix. |
| [Master at 4ea6b93](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71) | [Combined diff](from-master.patch) | The entire stack including #457 and its predecessors. Use only to reconstruct the same files in an independent checkout. The five-file delta includes substantial changes by other authors. |

The two diffs give identical trainer bytes and keep the [MIT license](../LICENSE). The combined diff does not import other PRs' records, commit histories or contributor lists. For a real upstream submission preserve their authorship and provenance, and prefer rebasing the small change onto an agreed parent. Do not apply both patches. If upstream has moved, resolve the base and rerun the comparisons on that base.

From the evidence directory, these checks read Git objects and perform patch tests in fresh temporary directories. Neither checkout is modified. Local repositories containing the pinned commits are optional.

```bash
python -B integration/verify.py
python -B integration/verify.py --master-repo "$MASTER_REPO" --parent-repo "$PARENT_REPO"
```

The first command works offline on the bundled parent. The second additionally checks the parent bytes against the PR root and tests the combined patch. Both paths compare every tested file after applying the patch, check Python syntax, then compare every original file after reversal. Strict whitespace checking is used for the incremental diff. Inherited whitespace from earlier work is preserved in the combined diff.

## Token streams and validation

Run `python -B integration/check_streams.py` from the candidate directory. This compares syntax trees without executing any trainer. It reconstructs the pinned master trainer in a temporary directory by reversing the combined diff. Compare four sources, the master trainer, the replay of Record 18, #457 and our candidate. For a direct check against [the archived training log](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/354be270-7d41-44b7-8064-f040923f024f.txt), add `--master-repo "$MASTER_REPO"`. That optional check applies [the compatibility patch](../historical/upstream440.patch) to the exact trainer prefix of the log. The archive contains code that differs from the root file.

* All four have the same shard loader, document finder, preloader, batch size function and generator for input, target and boundary tensors. The last two add a feature computed from a **copy** of the inputs. The first position gets a sentinel. Subsequent features use only the current and preceding inputs. Both matched arms inherit this feature. The historical schedule runs more steps and changes where batch size increases occur.
* Each evaluation restarts at the beginning of the validation shard. Five batches of 2,097,152 targets are split eight ways. The overlapping token at a rank boundary is an input and target on opposite sides of the boundary. Targets span indices 1 through 10,485,760 exactly once. The script compares the reduction, clock and evaluation branch, allowing for log precision, the added feature and a transposed output projection. The independent [scope check](../check_scope.py) requires the entire GPT definition, loader, training loop and validation code to match byte for byte across the **matched** arms.
* We check for direct compiler flag changes in the bundled trainers and modules. These static checks do not establish that different machines have identical compiler environments. The [paired runner](../reproduce_medium.py) uses one environment with separate caches and the [session audit](../check_session.py) compares run metadata.
