# Does verifier margin pick a cheaper worker when metadata is close?

**A single historical verifier margin made the router more conservative on SWE-agent. It recovered most of the loss from using mean L1, but delivered no measurable advantage over routing by metadata alone.** The closeness rule made exactly the same margin-based placements as always allowing margin on all 325 test requests.

## Test results

Savings are mean active passage rows per request relative to the metadata-only policy. Positive values mean fewer rows. Each task or article gets equal weight. Each history policy below uses the same close-only override rule, ridge objective, and six metadata inputs. Intervals shown for the primary comparisons use 10,000 paired family-bootstrap resamples.

| Historical information available to the router | SWE-agent, 85 requests / 41 tasks | SQuAD, 240 requests / 24 articles |
|---|---:|---:|
| Mean L1 drift | −1.024 | −0.096 |
| Mean signed verifier margin | −0.035 [−0.226, +0.146] | −0.054 [−0.167, +0.021] |
| Fraction of rows that failed the earlier threshold | +0.575 | +0.133 |
| Mean margin and mean L1 | −1.260 | −0.046 |
| Mean margin and mean squared drift | −1.071 | −0.046 |

The primary paired comparison on SWE-agent favored margin over L1 by **0.990 rows** [−0.396, +3.402]. Margin and L1 picked different workers on seven requests. Margin picked a cheaper worker on four, a more expensive one on two, and an equally expensive one on one. On validation, margin versus L1 was −0.155 [−1.023, +0.410]. On SQuAD test, the same comparison yielded +0.042 [−0.179, +0.271].

### What the closeness rule did

* On SWE-agent, metadata was close on 32/85 requests. Margin changed six metadata choices there. One saved rows, two added rows and three tied. Among the 32 eligible requests alone the family-weighted saving was −0.064. Across the entire test set, margin still beat uniform random routing by 5.625 rows, close to metadata's 5.660.
* On SQuAD, 127/240 requests qualified. Margin changed 21 metadata choices, with three improvements, three regressions and fifteen ties. The eligible-only saving was −0.085 rows.
* Outside the eligible group the always-available margin model already chose the same worker as metadata for every validation and test request on both workloads. The cutoff therefore had no incremental effect on placement. This says nothing about the time a scheduler could save by skipping a feature read.

The fraction of previously failed rows is a simpler signal with positive test point estimates, but its SWE-agent validation result was −1.477 rows over metadata. The SWE-agent test interval for the same policy was [−0.646, +2.541]. Selecting that signal on the basis of its test mean would use the test data for model selection.

## What these signals mean

L1 summarizes the magnitude of prior value-vector drift. The earlier verifier score also weights drift by attention. For a row with score s and threshold τ, margin is the clipped value of (s/τ − 1). A positive value means the row failed. A score equal to τ passes. We average the clipped margins for each donor. The failed-fraction control uses only which side of the threshold each row fell on. All signals come from an earlier completed verifier observation. The current request's trailing question or future SWE-agent action is excluded from the routing features.

## Research decision and Nano5

The available benchmarks reuse one historical observation per donor and have informed multiple policy designs. Another cutoff sweep here would provide little independent evidence. A useful new policy experiment would compare one observation per donor with two genuinely earlier observations of the same donor generation. The proposed feature is whether those observations agree about which rows remain reusable. A comparison on identical target requests could distinguish an unreliable single observation from a history signal with little predictive value even after replication.

Before requesting a Nano5 allocation, count eligible repeated tool outputs and independent tasks on CPU using original ordered trajectories. Preserve chronology within a run, require distinct contexts, maintain separate donor histories, and split by task before fitting. The published N44 export contains constructed donor/prime/target roles and one prime per donor; it cannot supply two historical observations per donor. Only a feasibility-checked, frozen input manifest would justify a new single-H100 labeling pilot. This experiment made no Nano5 connection and consumed zero additional SU.

## Journal and reproduction

1. Pinned both primary comparisons and controls in `4457adc` before scoring. Kept the earlier training splits and thresholds and used Hengliao's clipped margin transform.
2. Fit every arm on training families only and froze the validation/test choices in `907f87c`. Reproduced the original metadata and L1 coefficients and all their held-out choices. Replayed the new choices before evaluating.
3. Checked 1,492,092 historical scalar measurements (raw verifier score, MSE and L1) against the original NPZ arrays. Verified the 1,290 target-worker costs through the parent audit, and independently reconstructed both primary contrasts for both splits and workloads. All 46 KV tests passed.

From the checkout root with the pinned teammate worktree specified in `docs/KV_NANO5_HISTORY_GATE.md`, run:

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_verifier_margin audit ../kv-hengliao-evidence
"$PY" -m analysis.kv_verifier_margin evaluate ../kv-hengliao-evidence
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

The lock files under `results/kv/verifier_margin/` contain the fits, cutoff, scales and per-request choices. The reports contain both the all-request comparisons and the eligible-only and ineligible-only diagnostics. This is exploratory evidence on previously analyzed H100 data. New hardware timings and answer-quality measurements would answer separate questions.
