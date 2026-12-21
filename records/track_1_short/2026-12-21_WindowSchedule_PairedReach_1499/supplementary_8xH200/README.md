# 8xH200 screens

Losses and relative times only: this box is about 31% slower per step than 8xH100. Every arm is one compiled process with per-trial seeds; `nll` is the final validation loss and `ms` the training time on this box.

`screens.csv` arms (all on PR #433, `4b03203`):

| Arm | What it is |
| --- | --- |
| `A_hit_adam` | + PR #423's hit-scaled sparse Adam |
| `B_hit_adam_paired_cap` | A + PR #423's paired-head reach cap |
| `C_candidate_stack_1523` | B + PR #421's window schedule (this record's code at PR #433's step count, validation window 20) |
| `D_candidate_1499` | C at 1,499 steps, validation window 28 (this record's configuration) |
| `E_window_variant_s1_1523` | C with PR #433's own early windows, then #421's final ramp |
| `E_window_variant_s2_1523` | C with the full 20-block window from 72% of training instead of 82% |
| `E_window_variant_s3_1523` | C with the full 20-block window from 62% of training |
| `F_window_variant_s2_1499`, `F_window_variant_s2_1495` | variant s2 at 1,499 and 1,495 steps, validation window 28 |

Other files:

- `pr433_step_trim.csv`: unmodified PR #433 (`base`) and plain step cuts of 8 (`g40`) and 12 (`g36`) steps.
- `pr433_eval_sweep.txt`: final-validation settings re-run on two trained, unmodified PR #433 models.
- `candidate_eval_sweep.txt`: the same for validation windows on two trained models of arm D.

Arms A to C ran in one job, D in a second, E in a third and F in a fourth, on the same machine.
