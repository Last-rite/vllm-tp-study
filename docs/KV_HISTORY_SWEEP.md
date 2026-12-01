# Verifier-history signal and request sweep

## Design recorded before fresh outcomes

Fit on the 24 original training articles and rank models on the eight original validation articles. Exclude the eight previously examined test articles from fitting and selection. Use all eight previously unused articles in the pinned SQuAD release for a new evaluation. Keep the original positive training median gate and equal request/worker training weights. The primary setting is a new prefix and a new question with equal hit counts and both histories visible. Rank by validation excess rows, then by number of signal and interaction coefficients, then by row Brier score and stable model ID. Freeze one winning policy. The primary comparator has all router metadata, including prior-to-current question and prefix overlap, with zero verifier measurements. Keep a baseline with only ordinary current metadata and a one-bit policy as references.

Enumerate all subsets of seven pre-dispatch features derived from the earlier completed observation: pass bit; raw normalized score margin; log-transformed score; log L1 drift; log MSE; drift concentration (log of MSE divided by mean absolute drift squared); and the pass rate of neighboring aligned rows within four positions on either side, excluding the row itself. For each nonempty subset compare no interactions, question-difference interactions, prefix-difference interactions and both. All arms use the same request-weighted standardized L2 logistic fit. The 509 arms include the zero-signal comparator. Derived features share underlying measurements. Searching 509 arms on eight validation families is exploratory; only the single prespecified winner versus the comparator on fresh novel/new requests is the primary comparison.

Within each fresh family use two immutable passage donors and two distinct prior requests. Cross three target prefixes (new, repeating one prior request's prefix, and an extra 128 article tokens ahead of the same new prefix) with two target questions (new or the other worker's prior question). Alternate the recurring-prefix worker by family. The crossed recurring case combines the context and question of different prior requests, so no complete target repeats a historical request. The extension changes prefix length and absolute passage offset together. Compute fresh layer-five measurements for every variant; do not treat edited tokens as having the old labels.

Secondary replay controls retain both donors while withholding A's or B's history, neither, or neither withheld. Also restrict the available matched passage span on one side to its first 90% or 75%, alternating the truncated donor. Fresh rows outside the retained span must be counted. These are controlled residency masks on immutable KV, not measurements of eviction. Use primary-gate row counts throughout. Report absolute donor differences, excess over the better available donor, savings relative to the same baseline and paired uncertainty by article. Repeated conditions within an article are not new independent samples. Conditions and sweep-wide fresh rankings are descriptive. No claims about QA or latency.

Two additional descriptive slices use only pre-dispatch information. Before opening any fresh targets, set two cutoffs at the corresponding medians across the 24 training articles: matched passage length, and absolute difference between the two workers' prior passage pass fractions at the frozen gate. Compare the above-median and remaining new articles in the novel-prefix/new-question condition. Very small slice counts warrant replication.

## Reproduce the sweep

Start from the pinned CPU environment, original 40-family episodes and completed paired pilot as documented in KV_E1_CPU_PILOT.md. Use a fresh workspace and a fresh output directory. The new generator takes the remaining eight families from the same seeded article permutation. Regenerating the original episodes produced the same SHA-256 as E1. The scoring uses the existing BF16 layer-five reference and FP32 verifier.

```bash
D=../kv-e1-inputs
PY="$D/.pilot-env/bin/python"
W=$(mktemp -d)
O="$W/output"
"$PY" -m analysis.kv_history_requests "$D" > "$W/fresh.jsonl"
"$PY" -m analysis.kv_e1_probe prepare "$D" "$W/fresh.jsonl" "$W/paired"
"$PY" -m analysis.kv_history_sweep "$D" "$W/fresh.jsonl" "$W/paired" "$O"
"$PY" -m analysis.kv_history_slices "$D" "$W/fresh.jsonl" "$W/paired" "$O/predispatch.json"
"$PY" -m analysis.kv_history_reveal "$D" "$W/fresh.jsonl" "$W/paired" "$O"
mkdir -p "$O/observations"
cp "$W"/paired/*.targets.npz "$O/observations/"
"$PY" -m analysis.kv_history_report "$O"
"$PY" -m analysis.kv_history_overview "$O"
```

For just the analysis, copy the tracked directory `results/kv/history_sweep` to a temporary directory and run the last two Python commands on that copy. They read the archived predictions and 48 independently probed target outcomes. The eight real target shards and the compact historical-observation archive contain FP32 row measures in the order score, MSE, mean absolute drift. Store Qwen weights and generated prompt tokens outside Git.

`fits.json` contains the pooled coefficients and validation ranking for every arm. `sweep.json` adds fresh per-variant cost for every combination with both histories. `report.json` retains per-family actual counts, selected choices, and paired intervals under each availability condition. For a “90%” or “75%” worker, floor the fraction times the matched count and retain that leading span. Both policies use identical spans. `overview.json` records family-paired changes when request properties change, distinct placement-pattern counts and the prespecified slices.

## Assignment-swap diagnostic

After inspecting the fresh results, the rule “choose the worker opposite the recurring verifier-prefix owner” matched the oracle on every original recurring-prefix/new-question family, including a tie. For a follow-up, exchange the recurring prefix A/B within each of the same eight families. Keep the target question new and identical, the passage, donor KV, earlier measurements, model weights and threshold fixed. Save the learned choices and the opposite-owner rule before probing these eight additional requests. This follow-up is a within-family diagnostic motivated by the first result.

## Main results

Validation selected the one-feature log L1 drift addition. Six models tied at the minimum 0.375 excess rows per validation family. On the prespecified fresh new-prefix/new-question condition, metadata required 1,027 active rows over eight families and the selected L1 policy required 1,035. The better donor in hindsight required 1,023. L1 improved one decision, tied five and worsened two. Its mean saving was −1.00 rows with family-bootstrap interval [−3.25, 0.50]. All 508 arms that used verifier values lost to this metadata comparator on that condition. They produced only ten distinct vectors of A/B choices including the comparator. Model count therefore should not be interpreted as independent replication.

| Measured target prefix | L1 rows saved for a new question | L1 rows saved for a repeated question |
|---|---:|---:|
| New 40-token context | −1.000 | +1.375 |
| Earlier verifier context | +6.875 | +2.625 |
| New context extended by 128 tokens | −2.875 | −0.375 |

All savings are per request against the same zero-verifier-score comparator at equal hits and two visible histories. This comparator knows current metadata and prior-to-current lexical overlap. Against the simpler model that uses only current metadata, the original recurring-prefix/new-question gain drops from 6.875 to 2.625 rows. It is important to check the baseline when inferring a benefit of history.

| Signal set, with new question | New prefix | Recurring prefix | Extended prefix |
|---|---:|---:|---:|
| Previous pass bit | −2.000 | +5.500 | −3.375 |
| Previous margin | −1.250 | +5.125 | −2.750 |
| Prior L1 | −1.000 | +6.875 | −2.875 |
| Prior MSE | −0.750 | +6.875 | −2.500 |
| L1 + MSE | −1.000 | +6.875 | −2.875 |
| Neighboring pass rate | −2.000 | +7.125 | −3.375 |

These fresh arm-by-arm comparisons are descriptive. The model selected on validation remains L1. Averaging over the two question conditions within each family, prefix recurrence improved L1's relative savings by 4.5625 rows versus a novel prefix in the original assignment, interval [2.25, 6.8125]. Repeating the question changed average savings by only 0.2083 rows [−1.6667, 1.9583]. In each fixed-prefix comparison the earlier passage's MSE and L1 drift stayed identical across questions. The question changed the attention-weighted gate on 213/2,372 donor rows with a new prefix, 213/2,372 with a recurring prefix, and 235/2,372 with an extended prefix.

In the primary setting, withholding one history gave balanced mean savings of −1.6875 rows. Restricting one side to 90% or 75% coverage gave zero incremental savings when averaging the two truncation orientations. The above-median passage-length group gained 0.5 rows and the shorter group lost 2.5, with only four families in each group. The longer-request intervention itself combines absolute offset, length and extra article content. The prior-disagreement split gave losses on both sides. The conditions with larger observed gains should be replicated on independent families before changing the scheduler. These are layer-five-derived repair counts at the provisional gate.

## Mirrored-prefix outcome and research decision

On the eight mirrored requests the L1 policy saved 2.75 rows over the fitted metadata comparator, with paired interval [−0.50, 5.75]. Averaging the two assignments within each article gave 4.8125 rows saved [3.4375, 6.5000]. The table reports mean extra active rows above the better donor. Lower is better.

| Prefix assignment, new question | Fitted metadata | Prior L1 | Always choose the worker opposite the recurring prefix |
|---|---:|---:|---:|
| Original | 7.125 | 0.250 | 0.000 |
| Mirrored | 3.625 | 0.875 | 2.375 |
| Both, equal weight per family | 5.375 | 0.5625 | 1.1875 |

Across both assignments the incremental gain of L1 over that simple recurrence-aware rule is only 0.625 rows per request [−0.375, 2.250]. The rule was identified after seeing the original assignments and locked before the mirrored cases. Recurrence is worth following up, but the comparison does not establish how much verifier information adds beyond a suitably trained metadata router. Original training paired distinct prefixes, so exact recurrence is outside its training design. Run the same comparison with both prefix assignments represented in training and a new independent test set. Include near-recurrences, cold histories, unequal hits and a quality-calibrated gate before a system speed claim.

The follow-up command is `"$PY" -m analysis.kv_history_swap "$D" "$W/fresh.jsonl" "$W/paired" "$O"`. The stored swap choices and per-family counts are sufficient to recompute the table above. In total 56 real target prompts were measured on eight independent new families. Residency and visibility changes reuse measured row scores as explicitly labeled simulations.
