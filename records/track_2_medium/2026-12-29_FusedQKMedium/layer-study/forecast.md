# A falsifiable prediction for X

Recorded on December 29 while the first X pair was compiling, after seeing one R and one V training pair. The forecast for X is prospective. R and V are retrospective diagnostics. The measured protocol, loss target and acceptance criteria are independent of this arithmetic.

For each of the two QKV precision branches use the four largest [layer measurements](README.md). The parent has six ordinary layers without value embeddings, six ordinary layers with value embeddings, three shifted layers with value embeddings, and one shifted layer with both value embeddings and MUDD. Use the measured median differences with those multiplicities. Scale by the fraction of 65,536 local tokens when the batch is smaller. Add across steps. In the original approximation, the first 3,438 steps use the FP8 estimate and the last 712 the BF16 estimate. See the early-batch correction below. Window effects within each precision group, register pressure elsewhere, communication overlap, sequence distributions, and measurement noise are ignored. Per-device times are not multiplied by eight.

| Estimate in seconds | R vs Base | V vs Base | S vs Base | X vs Base | X vs S |
|---|---:|---:|---:|---:|---:|
| First 1,000 steps | 0.221 | 0.686 | −0.205 | 2.180 | 2.385 |
| 1,000–1,250 | 0.109 | 0.337 | −0.101 | 1.072 | 1.173 |
| 1,250–4,000 | 1.573 | 3.952 | −0.750 | 12.759 | 13.509 |
| Final 150 | 0.157 | 0.241 | 0.043 | 0.817 | 0.775 |
| All 4,150 | 2.060 | 5.216 | −1.012 | **16.830** | **17.842** |

For reference the first R pilot saved 3.274 s and the first V pilot saved 5.486 s. Based on the layer study, X should save substantially more than V in both execution orders. We expect most of the savings to accrue in steps 1,250–4,000. A result explained primarily by startup, a transient advantage on the second arm, or changes in evaluation quality would weaken this interpretation.

Recompute with `python -B predict.py`. Use `--confirm-X /path/to/analysis/pairs.csv` only after the complete X confirmation is available. The standalone transform forecast in the earlier development notes was based on a different experiment and did not include the view change.

## Subsequent projection-gate audit

After seeing the pilot at 889 and before starting seeds 901–908, we found a simplification in the original forecast's first 688 updates. The sentence above about the first 3,438 FP8 steps describes the schedule flag. The actual attention module also requires at least 49,152 tokens on the local device for an FP8 projection. Updates 0–687 and 3,438–4,149 therefore use BF16 and updates 688–3,437 use FP8. Both trainers have always used the same gates. This correction concerns the explanatory model only.

Keeping the original projection estimate intact, [precision_schedule.py](precision_schedule.py) separately computes the effect of using both gates. It changes 16.830 s to 17.092 s for X versus Base and 17.842 s to 17.924 s for X versus S. Both estimates for updates 1,250–4,000 are unchanged. We retain the original predictions for prospective scoring. This additional calculation is a sensitivity check. No training, timing, evaluation, dataset or acceptance rule was changed.
