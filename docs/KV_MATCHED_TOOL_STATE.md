# Does changing one donor's tool context create a routing opportunity?

**Changing one donor's near-passage context cost 0.532 ms on average. Metadata chose the faster donor in all 12 mirrored long-span comparisons.** The six-task family-bootstrap 95% interval for the cost increase was 0.234–0.854 ms. The same-donor timing noise statistic was 0.029 ms. A router allowed to use one independent block of A/B timings to choose the donor for the other block saved exactly 0.000 ms over metadata. Both verifier-history routers and the metadata-only common-suffix rule also saved 0.000 ms. [Per-task and per-condition results](../results/kv/matched_tool_state/summary.json)

## Experiment record

1. **Before selecting tasks.** We froze the length band, chronological inputs, mirror, controls, training data, independent timing blocks and promotion threshold in commit `aa78db8`. Our question was whether a faster donor exists that ordinary prefix metadata misses. Even a perfect verifier cannot recover placement time if metadata already selects the faster GPU replica. [Protocol](../results/kv/matched_tool_state/protocol.md)
2. **Before requesting GPU time.** The input builder found 81 qualifying tasks and took six unique repositories in the frozen task-hash order. Each selected task supplied one genuine recurring tool output and four chronological prompt views. We kept the same 1,024-token prompt length and 32 fresh end anchors. The six long spans admitted 269–350 rows. The changed donor differed from the stable donor only in the 128 tokens immediately before the passage. For each task the incoming request and its passage were identical across changed-A, changed-B and stable/stable. We also ran an exact-repeat control and admitted only 64 rows in the short-span control. Donor generations followed the donor tokens across the mirror. These edited prompts are a controlled workload. [Input inventory](../results/kv/matched_tool_state/cohort.json) · [Builder and invariants](../analysis/kv_matched_tool_state.py)
3. **Natural frequency check.** Across 918 distinct tasks in the three pinned SWE shards, 635 survived prior-task exclusion. Of these, 206 had a qualifying long observation with four full-length occurrences and an unused passage hash. For each such task we used the first eligible observation and compared the fourth occurrence's last 128 prefix tokens against the first two occurrences. Exactly one matched in 61/206 (29.6%), both in 90/206, and neither in 55/206. In 107/206, at least one of those earlier full prompts was token-for-token identical. This describes recurrence within the selected trajectories. It does not estimate how often two live cache replicas retain the passage.
4. **Before timing targets.** A separate H100 probe measured each worker's latest completed verification against its own donor. Only origin and prior views entered the probe. We then froze all 30 dispatch decisions in commit `b326466`. On every long intervention, all four policies picked the unchanged donor. The calibrated metadata predictor expected it to save 1.98–3.09 ms. The fitted history, carried failure fraction and metadata-only suffix rule all agreed. The observed H100 service gap and oracle headroom remained unknown at this point. [Frozen routes](../results/kv/matched_tool_state/lock.json)
5. **After completing the measurements.** Two sequential H100 jobs timed the 30 cases. Each case ran eight alternating A/B timing pairs and eight same-donor A/A pairs. We formed the mean of the two mirrored conditions per family before computing the interval. The two timing halves independently selected the same donor as metadata in every primary comparison. All six family-level differences against this oracle were zero, so resampling these families also produces zero. This describes the observed decisions on these six tasks; future tasks can have a different ranking. [First timing shard](../results/kv/matched_tool_state/batch1-evidence.json.gz) · [Second timing shard](../results/kv/matched_tool_state/batch2-evidence.json.gz)

## What changed on the H100?

| Task | Eligible rows | Executed rows, stable / changed | Extra prefill time on changed donor, averaged across the mirror |
|---|---:|---:|---:|
| forex-python-27 | 331 | 741 / 752 | +0.159 ms |
| ogn-lib-18 | 328 | 708 / 717 | +0.216 ms |
| nose2-410 | 307 | 721 / 753 | +0.694 ms |
| astroid-1616 | 269 | 763 / 783 | +0.912 ms |
| tools-python-467 | 350 | 741 / 772 | +1.121 ms |
| systemfixtures-9 | 305 | 739 / 742 | +0.089 ms |

The change added 3–32 executed rows. When donor A was changed it cost 0.536 ms on average. When B was changed it cost 0.528 ms. In the short control, where only 64 rows could be reused, the signed cost was +0.061 ms on average. The stable/stable and exact-repeat controls had mean absolute A/B gaps of 0.008 and 0.013 ms. The two mirror runs used the same H100 and swapped logical donor states. Physical GPU placement and live queuing were outside this experiment.

The calibrated metadata router predicted a larger gap than the measured one on all six tasks. It got the direction right, which sufficed to make the best placement at zero queue delay. The last verified fractions differed by 4.09 percentage points on average between donors, but neither frozen history model changed the placement. For this intervention the metadata-only common-suffix rule also identified the stable donor in every long comparison. This establishes a performance cost of changing recent context and gives us a simple baseline that any proposed history policy should beat.

## Correctness and resource use

Both workers in all 30 conditions passed the packed-executor checks. All 60 matched the same-mask reference with zero measured maximum next-token logit error and identical greedy continuations. Against full dense execution, 60/60 agreed on the first generated token and 41/60 agreed over the greedy continuation of up to 32 tokens (12/12 on exact repeats). Task-level output quality remains unmeasured. The prior probe and both timing jobs used one H100 each, sequentially, for 13, 126 and 124 seconds respectively, or 4 minutes 23 seconds of held GPU time. [Prior accounting](../results/kv/matched_tool_state/probe-accounting.txt) · [First shard accounting](../results/kv/matched_tool_state/batch1-accounting.txt) · [Second shard accounting](../results/kv/matched_tool_state/batch2-accounting.txt)

## Next decision

The tested change was easy for metadata to see. A more informative input is a recurring passage where both donors have similarly matching near-passage suffixes and similar metadata-predicted time, yet their completed verifications disagree. First count how often that joint condition occurs on fresh natural traces using only information available at dispatch. Keep the suffix and calibrated-metadata baselines. Freeze the thresholds and the expected faster donor before opening either target timing. If the input is too rare to matter in natural traffic, a deliberately matched synthetic pair can still isolate the mechanism; label the resulting claim accordingly. A two-GPU serving experiment needs a reproducible history-only benefit on unseen requests first.

## Reproduction

From the repository root, the following regenerates every reported result from committed content-free H100 evidence and runs the KV tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_matched_tool_report
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

To reproduce the input hashes and locked decisions on the research checkout with the original local shards and tokenizer, also run the roster and freeze stages.

```bash
"$py" -m analysis.kv_matched_tool_state roster
"$py" -m analysis.kv_matched_tool_state freeze
```
