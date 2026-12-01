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
