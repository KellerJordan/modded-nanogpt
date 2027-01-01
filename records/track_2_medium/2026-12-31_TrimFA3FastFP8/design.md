# Paired Medium timing plan

CPU and operator screening, mixed-trajectory profiling and development seeds 1001–1002 are exploratory. They do not count toward confirmation. The candidate must first complete an end-to-end run, pass component tests on all eight devices and show a mean saving of at least 10 seconds on the two matched development seeds. Freeze the exact candidate and its source hashes before the first confirmation process. New candidates require new confirmation seeds.

## Direct comparison

- A is the five unmodified Python files of [#460 at 3eddb98](https://github.com/KellerJordan/modded-nanogpt/tree/3eddb98237217c1dfe83aa81ea1024f2885a249a). B is the frozen child. Use fresh torchrun processes with one rank per H100 on the same eight cards. Reuse the existing node-local software setup and shared compiler caches across both arms. No profiler, replay harness, synthetic training data, added compilation flags or changes to the trainer clock.
- Run all eight pairs. Use seeds 911 through 918 in order. Odd seeds use AB and even seeds use BA, forming ABBA blocks. Retain all complete outcomes. Do not drop a pair because of its timing, final loss or order. For an interrupted pair keep the incomplete logs, document the cause and restart both arms of that seed. Verify all device identities before each launch. If the allocation is lost, track the allocation change explicitly and do not silently pool it as one.
- Each arm uses 4,150 updates, 1,905,262,592 training targets and validation on 10,485,760 targets at step 0, every 250 steps and the endpoint. Require the original warmup reset check and identical step-0 validation within each pair. Score the final validation line including training_time in milliseconds (logged as train_time). Do not use the approximate last training step or torchrun wall time.
- Primary effect is paired training seconds saved A − B. Require a mean saving of at least 10 seconds, a positive lower endpoint of a two-sided 95% Student interval and report two-sided paired and Welch tests, order-stratified means, a one-sided exact sign test and leave-one-out sensitivity. Welch ignores pairing. The sampling unit is one seed pair.
- Report the final loss mean and sample SD of both arms, paired B − A, a one-sided t test against 2.92 and the one-sided 99% upper bound for B. Require p < 0.01 for the candidate, including any change in accumulation precision. Preserve the schedule and inspect loss deltas. Do not shorten training. If diagnostics do not support a record, publish no claim and keep the complete campaign.
- Report formal peak allocated memory as the max over ranks for each run and mean across runs. No inference of bitwise identity over the entire training trajectory from component tests alone.

## Historical control

Run the Record 18 compatibility copy from #460 on the same devices for seeds 911 and 918. Compare only to B at the corresponding seeds as a separate same-hardware check, outside the eight adjacent A/B pairs. The compatibility patch pins the same FA3 binary, sets the seed and increases log precision. This historical gap includes intervening contributions. It is not the incremental effect of this change.
