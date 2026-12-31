# Distinct comparisons on eight H100s

Only the 901–908 row tests the prespecified joint speed and loss claim. Each row averages paired observations. A positive time saving favors the candidate. A positive loss change favors the control. The clocks measure training time from the native logs. The two arms in a pair share a node. Comparisons in separate rows need not share a node, driver or random seed.

| Candidate vs control | Seeds | Faster pairs | Control s | Candidate s | Saved s | Control loss | Candidate loss | Loss change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R vs parent | 878–879 | 2/2 | 802.4475 | 799.3115 | +3.1360 | 2.91866458 | 2.91830218 | -0.00036240 |
| V vs parent | 878–879 | 2/2 | 801.9655 | 796.3500 | +5.6155 | 2.91825557 | 2.91847968 | +0.00022411 |
| S vs parent | 923–924 | 0/2 | 801.6580 | 802.5125 | -0.8545 | 2.91873002 | 2.91924954 | +0.00051952 |
| X vs parent, pilot | 889–890 | 2/2 | 803.2150 | 787.0505 | +16.1645 | 2.91748762 | 2.91820562 | +0.00071800 |
| X vs view only | 899–900 | 2/2 | 803.3140 | 786.5160 | +16.7980 | 2.91883099 | 2.91875815 | -0.00007284 |
| R vs record 18 | 877 | 1/1 | 1038.3050 | 798.9550 | +239.3500 | 2.91759443 | 2.91824889 | +0.00065446 |
| X vs record 18 | 872–873 | 2/2 | 1042.5075 | 787.6525 | +254.8550 | 2.91772031 | 2.91810035 | +0.00038004 |
| X vs parent, confirmation | 901–908 | 8/8 | 802.9013 | 786.5892 | +16.3120 | 2.91845194 | 2.91833827 | -0.00011367 |
| X vs shorter parent | 921–922 | 1/2 | 783.9875 | 784.1850 | -0.1975 | 2.92114103 | 2.91860771 | -0.00253332 |

## What the controls isolate

- **R** changes the transform on every layer. **V** changes it only on four shifted layers. The same seeds were used in these two studies, in separate allocations. **X** combines the all-layer transform with singleton views at the FA3 call. The common parent is [#457](https://github.com/KellerJordan/modded-nanogpt/pull/457).
- **X vs view only** adds the custom transform while retaining the same view on both sides. These two seeds can support a marginal effect claim. The independent S pairs measure the effect of the same view change on the unmodified parent. The [layer experiment](layer-study/README.md) measures all four combinations with synthetic data and a different clock.
- **Record 18** uses a historical 4,740-step trainer. It differs in many ways from the 4,150-step stack in X and R. The full difference includes other contributors’ work. The [direct patch](candidate-X/integration/from-457.patch) is narrower.
- **Shorter parent** uses a preselected 4,065-step rescaled schedule. It has a similar target time budget. Actual time and quality can differ. See the [budget protocol](time-control/design.md). This is a sensitivity check with two seeds.

## All observations

| Study | Seed | First | Control s | Candidate s | Saved s | Control loss | Candidate loss | Loss change |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| R vs parent | [878](candidate-R/pilot/878/scores.jsonl) | control | 802.906 | 799.632 | +3.274 | 2.91837049 | 2.91808486 | -0.00028563 |
| R vs parent | [879](candidate-R/pilot/879/scores.jsonl) | candidate | 801.989 | 798.991 | +2.998 | 2.91895866 | 2.91851950 | -0.00043916 |
| V vs parent | [878](candidate-V/pilot/878/scores.jsonl) | control | 800.634 | 795.148 | +5.486 | 2.91830349 | 2.91814709 | -0.00015640 |
| V vs parent | [879](candidate-V/pilot/879/scores.jsonl) | candidate | 803.297 | 797.552 | +5.745 | 2.91820765 | 2.91881227 | +0.00060462 |
| S vs parent | [923](candidate-S/pilot/923/scores.jsonl) | candidate | 801.850 | 802.596 | -0.746 | 2.91852713 | 2.91924143 | +0.00071430 |
| S vs parent | [924](candidate-S/pilot/924/scores.jsonl) | control | 801.466 | 802.429 | -0.963 | 2.91893291 | 2.91925764 | +0.00032473 |
| X vs parent, pilot | [889](candidate-X/pilot/889/scores.jsonl) | candidate | 803.835 | 787.475 | +16.360 | 2.91703558 | 2.91823769 | +0.00120211 |
| X vs parent, pilot | [890](candidate-X/pilot/890/scores.jsonl) | control | 802.595 | 786.626 | +15.969 | 2.91793966 | 2.91817355 | +0.00023389 |
| X vs view only | [899](candidate-A/pilot/899/scores.jsonl) | candidate | 802.814 | 786.128 | +16.686 | 2.91817594 | 2.91833329 | +0.00015735 |
| X vs view only | [900](candidate-A/pilot/900/scores.jsonl) | control | 803.814 | 786.904 | +16.910 | 2.91948605 | 2.91918302 | -0.00030303 |
| R vs record 18 | [877](candidate-R/historical/877/scores.jsonl) | candidate | 1038.305 | 798.955 | +239.350 | 2.91759443 | 2.91824889 | +0.00065446 |
| X vs record 18 | [872](candidate-X/historical/872/scores.jsonl) | control | 1042.527 | 787.915 | +254.612 | 2.91713333 | 2.91862988 | +0.00149655 |
| X vs record 18 | [873](candidate-X/historical/873/scores.jsonl) | candidate | 1042.488 | 787.390 | +255.098 | 2.91830730 | 2.91757083 | -0.00073647 |
| X vs parent, confirmation | [901](candidate-X/confirmation/901/scores.jsonl) | candidate | 801.434 | 785.506 | +15.928 | 2.91773319 | 2.91844392 | +0.00071073 |
| X vs parent, confirmation | [902](candidate-X/confirmation/902/scores.jsonl) | control | 804.858 | 788.455 | +16.403 | 2.92025948 | 2.91905308 | -0.00120640 |
| X vs parent, confirmation | [903](candidate-X/confirmation/903/scores.jsonl) | candidate | 802.654 | 786.385 | +16.269 | 2.91902709 | 2.91943431 | +0.00040722 |
| X vs parent, confirmation | [904](candidate-X/confirmation/904/scores.jsonl) | control | 803.751 | 787.801 | +15.950 | 2.91955590 | 2.91901207 | -0.00054383 |
| X vs parent, confirmation | [905](candidate-X/confirmation/905/scores.jsonl) | candidate | 799.814 | 783.704 | +16.110 | 2.91783452 | 2.91802621 | +0.00019169 |
| X vs parent, confirmation | [906](candidate-X/confirmation/906/scores.jsonl) | control | 800.288 | 783.418 | +16.870 | 2.91664553 | 2.91685963 | +0.00021410 |
| X vs parent, confirmation | [907](candidate-X/confirmation/907/scores.jsonl) | candidate | 804.994 | 789.008 | +15.986 | 2.91719055 | 2.91692209 | -0.00026846 |
| X vs parent, confirmation | [908](candidate-X/confirmation/908/scores.jsonl) | control | 805.417 | 788.437 | +16.980 | 2.91936922 | 2.91895485 | -0.00041437 |
| X vs shorter parent | [921](time-control/pairs/921/scores.jsonl) | candidate | 783.819 | 784.270 | -0.451 | 2.92158890 | 2.91864514 | -0.00294376 |
| X vs shorter parent | [922](time-control/pairs/922/scores.jsonl) | control | 784.156 | 784.100 | +0.056 | 2.92069316 | 2.91857028 | -0.00212288 |

## Interaction in the exploratory pairs

The [exploratory plan](candidate-S/design.md) uses two estimates. Compare the extra saving from adding the kernel **with** the view (A) and **without** it (R). In the second estimate, subtract the parts R and S from the combined saving X in the two pilots. All values below are in seconds. X here excludes seeds 901–908.

| Interval | Order | R | S | X | A | A − R | X − R − S |
|---|---|---:|---:|---:|---:|---:|---:|
| All updates | Control first | +3.2740 | -0.9630 | +15.9690 | +16.9100 | +13.6360 | +13.6580 |
| All updates | Candidate first | +2.9980 | -0.7460 | +16.3600 | +16.6860 | +13.6880 | +14.1080 |
| All updates | Mean | +3.1360 | -0.8545 | +16.1645 | +16.7980 | +13.6620 | +13.8830 |
| 1,250–4,000 | Control first | +2.6800 | -0.7180 | +12.3220 | +12.8090 | +10.1290 | +10.3600 |
| 1,250–4,000 | Candidate first | +2.6520 | -0.5200 | +12.6980 | +12.5920 | +9.9400 | +10.5660 |
| 1,250–4,000 | Mean | +2.6660 | -0.6190 | +12.5100 | +12.7005 | +10.0345 | +10.4630 |

Within each column, control and candidate shared a node within each seed pair. Across columns the pairs come from different jobs and seeds. The two contrasts share R. Agreement is a consistency check, with no estimate of independence, per-kernel attribution or an interaction p-value.
