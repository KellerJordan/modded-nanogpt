# Batch size scan of PR #408's trainer: 0.25x to 2x tokens per step

An academic result, not a record: these runs change the batch size on purpose, which the rules forbid for records.

[Track 3 of modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization) trains
a GPT to a val loss of 3.28 at 524,288 tokens per step and counts the steps. I reran one strong trainer, from
[PR #408](https://github.com/KellerJordan/modded-nanogpt/pull/408), with fewer and more tokens per step to see how much the
step count depends on that choice.

![val loss against step at four batch sizes](batch_scan.png)

## Result

- Twice the batch reaches 3.28 at steps 1875 and 1900. The benchmark batch needs 2425 and 2445 on the same two seeds.
  That is 22% to 23% fewer steps for 55% more tokens.
- Half the batch is 0.112 higher at step 2430 and does not reach 3.28 by step 2900 (two seeds).
- The better lr depends on when you look. At all four batch sizes 0.7x the lr is ahead of 1.0x through the middle of the
  run and behind at the end. At 2x the target comes while 0.7x is still ahead: it gets there first, at step 1825 (one
  seed), and is behind at step 2430 (3.2035 against 3.1968).

| tokens per step | lr multiple | val loss at step 2430 | first step at or below 3.28 | runs |
|---|---|---|---|---|
| 131,072 (0.25x) | 0.5 | 3.5422 | not by 2900 | 1 |
| | 0.7 | 3.5317 | not by 2900 | 1 |
| | 1.0 | 3.5304 | not by 2900 | 1 |
| 262,144 (0.5x) | 0.7 | 3.3962 | not by 2900 | 1 |
| | 1.0 | 3.3923 | not by 2900 | 2 |
| 524,288 (benchmark) | 0.7 | 3.2848 | 2515 | 1 |
| | 1.0 | 3.2803 | 2425, 2445 | 2 |
| | 1.4 | 3.2868 | 2510 | 1 |
| 1,048,576 (2x) | 0.7 | 3.2035 | 1825 | 1 |
| | 1.0 | 3.1968 | 1875, 1900 | 2 |
| | 1.4 | 3.1979 | 1975 | 1 |

Val loss is the trainer's `val_ema_loss`. Its weight average starts at step 2040, so the 2x runs cross 3.28 on raw weights,
while the benchmark-batch runs cross with the average already helping them. If anything, that makes the 2x steps late.
Evals run every 5 steps from step 2400 and, in the 2x runs, every 25 steps from 1500 to 2400.

![0.7x lr minus 1.0x lr at four batch sizes](lr_lead.png)

The smaller the batch, the larger the lead of the lower lr, at every shared eval from step 750 on. It is also lost later: at
about step 2070 at 2x, 2155 at the benchmark batch, 2235 at 0.5x and 2370 at 0.25x. These are single runs at the same seed.
Comparing with the second 1.0x seed instead moves the first three 30 to 54 steps later and keeps their order.

## Setup

- Trainer: the 2430-step version in PR #408 (`20261124_rowgains_nojump_2430`, seed 5001 log). Open PRs have since gone
  lower. It contains the `p_before` aliasing its author later documented and found to make no measurable difference.
- Switches added through environment variables: `BATCH_MULT` (tokens per step), `LR_MULT` (the whole lr schedule, shape
  unchanged), `VAL_FROM` and `VAL_EVERY` (extra evals). The full code is at the top of every log.
- The schedule stays at 2900 steps for every batch size. 2x runs stop at step 2600, the two benchmark-batch runs at
  lr 1.0 stop at 2450 and come from an earlier copy of the script without the batch switches.
- 4x H100, torch 2.9. On the same seeds these benchmark-batch runs end 0.002 above the PR's own logs (torch 2.11).
- FineWeb shards 1 to 28, so the 2x runs never repeat a token.

## What this does not show

- The schedule was tuned for the benchmark batch. One tuned for 2x could reach 3.28 sooner than here, and one tuned for
  0.5x could do better than shown.
- No stable critical batch size comes out. Fitting S = S_min (1 + B_crit / B) (McCandlish et al. 2018) gives B_crit from
  0.5x to 4.1x the benchmark batch, depending on the loss level and on whether the 0.5x or the 2x runs are used.
- Nothing above 1.0x lr was run at 0.25x and 0.5x. Both runs were planned, and the computing time ran out first.
- Most cells hold one seed. Two seeds of the same setting differ by 0.0006 to 0.0025 at step 2430, so the gap between 1.0x
  and 1.4x lr at 2x is not resolved.

## Why it may matter here

A step saved by a better optimizer and a step saved by less gradient noise look the same in this benchmark. At this batch
size noise is expensive, so methods that average it well have room that they would not have at a larger batch. The lr runs
point the same way: a lower lr averages over more steps, and its largest lead grows from 0.027 at 2x to 0.047 at 0.25x.

The track's README says a fuller suite would cover several batch sizes. Rankings between optimizers may change with batch
size; this folder tests one trainer and does not answer that. The README also warns that the loss in the middle of a run says
little about the final loss. For lr that holds here at every batch size: the order seen at the end appears only after step
2070 to 2370 of a 2900-step schedule.

## Reproduce

`python3 analyze.py` recomputes the table and the other numbers from `code_logs/` and redraws both figures. Logs are named
by batch multiple, lr multiple and seed: `s025_m07_seed5001.txt` is 0.25x tokens, 0.7x lr, seed 5001.

## Computing time

We acknowledge EuroHPC JU for awarding the project ID EHPC-AIF-2026FL01-1174 access to MareNostrum 5 ACC hosted by BSC. All training runs used this allocation.
