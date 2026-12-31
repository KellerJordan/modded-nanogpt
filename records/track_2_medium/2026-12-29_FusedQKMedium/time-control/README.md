# Can a shortened parent spend the same time more effectively?

For a standalone copy of this control, run [the expansion step](../README.md#recheck-the-results-locally) before using the commands below.

[Design](design.md) · [Only schedule change to #457](from-457-short.patch) · [Audit](audit_budget.py)

This separate diagnostic compares the full kernel + view trainer against #457 with 85 fewer scheduled steps. We set this budget using pilot 889, before collecting the eight primary confirmation pairs. The short control has 4,040 scheduled plus 25 extension steps, totaling 1,866,334,208 training targets. The candidate has 4,125 plus 25 and 1,905,262,592 targets. Both retain the original training data generator, initial validation, validation interval and final validation on 10,485,760 targets. The schedule rescaling changes the steps where context, batch size and learning rate change. A real timing comparison can differ from the simple proportional estimate. Treat this as an exploratory control, with no cross-run interpolation.

Use the same setup and original FineWeb files as the primary experiment. Each run needs a fresh output path. The two arms within a pair share their eight H100s for the entire allocation. All results live under the output directory. No platform API is needed.

```bash
python -B test_budget_parser.py
python -B reproduce_medium.py --seed 921 --data "$DATA" --out "$SCRATCH/short-921" --run
python -B reproduce_medium.py --seed 922 --data "$DATA" --out "$SCRATCH/short-922" --run
python -B audit_budget.py "$SCRATCH/short-921" "$SCRATCH/short-922"
```

The parser test uses obviously artificial, temporary records to exercise both run orders and 24 corruption cases. They are never included in a benchmark analysis. The paired comparison uses the same warmed-up initialization checks and native training clock as the direct reference. Do not combine a shortened control's time with any other model's loss.
