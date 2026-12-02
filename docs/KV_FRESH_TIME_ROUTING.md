# From a lower count error to a better donor choice

**On 32 fresh tasks, carry-forward reduced per-donor row-count MAE by 61% relative to metadata, but gave no measurable prefill latency gain.** With the same service-time curve and decision threshold, metadata averaged **53.289 ms** and carry-forward **53.296 ms**. The preregistered saving was **−0.007 ms/request**, 95% paired task-bootstrap interval **−0.102 to +0.095 ms**. The policies chose different donors ten times. Carry-forward won five and lost five. Both selected the faster measured donor on 21/32 tasks. All tasks contributed to the primary endpoint. [Task results](../results/kv/fresh_time_routing/summary.json)

| Frozen routing policy | Per-donor count MAE | Active rows on selected donor | Mean prefill | Faster measured donor |
|---|---:|---:|---:|---:|
| Original metadata row-gap router | — | 939.156 | 53.369 ms | 20/32 |
| Direct carry, choose fewer predicted rows | 7.33 | 939.250 | 53.367 ms | 18/32 |
| Metadata with service-time curve | 20.04 | 939.625 | **53.289 ms** | 21/32 |
| Metadata + history with service-time curve | 8.21 | 939.906 | 53.298 ms | 19/32 |
| Carry-forward with service-time curve | **7.76** | 939.906 | **53.296 ms** | 21/32 |

The original router predicts only the *difference* between donor costs, so an absolute per-donor MAE does not apply. Direct carry uses the unadjusted historical failed fraction. The time-based carry arm averages over empirical training residuals. Relative to the original metadata row-gap router, direct carry saved **0.003 ms** (95% interval **−0.091 to +0.104**). Against metadata using the same time table, time-based carry reduced count error by **12.28 rows** (95% interval **3.77 to 22.54**); the latency interval still crosses zero. Removing one task at a time moves the estimated latency saving between −0.044 and +0.023 ms. Each repository given equal weight instead of each task yields +0.002 ms.

## Why the prediction and placement results differ

A retrospective diagnostic separates the mean count of the two donors from the difference between them. Carry-time predicted their mean within **7.13 rows** on average, versus **17.74** for metadata. Its absolute error on the signed A-minus-B gap was **13.37 rows**, versus **10.32** for metadata. The gap-error comparison is sensitive to one ReFrame request: removing it reverses which predictor has lower mean gap error. Among the 25 tasks with unequal realized row counts, metadata-time chose the smaller count 20 times and carry-time 16 times. The time curve can intentionally prefer more rows when those shapes execute faster.

* On **pre-commit-1364**, the direct forecasts for A and B were **999 and 968** rows. The realized counts were **998 and 966**. Metadata-time chose A, carry-time chose B, and B saved **1.152 ms**.
* On **reframe-2999**, the direct forecasts were **694 and 864**. The realized counts were **693 and 664**. Donor B's prior failed fraction was **56.2%**, but only **1.4%** failed on the new request. Donor A's fraction barely changed (9.6% to 9.3%). Carry-time chose A and lost **0.950 ms** to metadata-time's B.
* On **pydantic-860**, carry-time lost another **0.419 ms**. The ten changes together lost 0.228 ms over 32 arrivals. The two largest opposing effects came from decisions whose signed timing differences agreed in both halves of the repeats.

The median absolute A/B service difference was **0.160 ms**. The mean of per-task median absolute A/A differences was **0.040 ms**. An oracle-like diagnostic chose a donor using four timing pairs and scored it on the remaining four, then reversed the halves. It saved **0.073 ms/request** versus metadata-time (95% interval **0.005 to 0.172**). This shows limited reproducible placement headroom over the baseline for these idle local workers. Five requests recomputed all 1,024 rows on both donors.

## Correctness and research decision

All 64 donor executions matched the full-shape executor with the same reuse mask on final logits (maximum error zero) and on their greedy continuation of up to 32 tokens. Both primary policies matched ordinary dense inference on the first token for all 32 tasks. Entire continuations matched dense inference on 21/32 for metadata-time and 20/32 for carry-time. Software-task completion was not measured.

The preregistered promotion criterion failed. Keep metadata-time as the routing baseline and carry-forward as a count-forecast baseline. Use the existing paired records on CPU to study *when a worker's latest observation becomes stale relative to its competitor*. Compare historical-to-current prefix change on each worker and the change since the previous completed verification, where available. Evaluate whether these signals identify signed placement mistakes beyond the already-tested close-metadata gate. Any override learned here needs a fresh test. A full two-GPU latency comparison would be premature for this policy on this workload.

## Prospective design

The earlier SWE study estimated **19.77 rows** mean absolute error for metadata and **4.96** for carrying forward a donor's latest failed fraction. The unit there was a donor forecast. A router must choose between *two* donors for the same request. If both predictors choose the same donor, their service times are identical on that request even if their count errors differ. This experiment freezes placement and then measures the actual cost of choosing A and of choosing B on every new task. [Earlier count study](KV_SERVICE_CALIBRATION.md) · [Frozen protocol](../results/kv/fresh_time_routing/protocol.md)

**Workload.** The third pinned public SWE-agent trajectory shard supplied 32 new tasks across 26 repositories. We excluded previous N44 and chronological tasks and previous chronological output hashes. Each request had a repeated 48–512-token tool observation and two hypothetical resident donors. The seven ordered occurrences have distinct visible prefixes. All target prompts reached the 1,024-token cap. The final 32 visible tool tokens are fresh anchors; no subsequent assistant action enters the model. One observation per task receives equal weight. These are eligible recurring-tool requests, not a random sample of all arriving traffic. [Cohort](../results/kv/fresh_time_routing/cohort.json)

**Five policies.** The original metadata router predicts the difference in failed-row counts from prefix shape and token overlap. Direct carry compares each donor's last observed failed fraction and chooses the smaller forecasted row count, with ties going to original metadata. The other three arms predict a *distribution* of counts. They respectively use metadata, metadata plus the latest failed fraction, or carry-forward with a historical forecast-error distribution. For every possible count they look up the measured service time and average. To override original metadata, the other donor must save at least 0.1 ms in expectation. All three time-based arms share the same fallback. The four-way distinction between count error, direct carry placement, expected service and measured service is important for interpreting this study.

**Timing.** Both donors face exactly the same target, on one idle H100 with model weights and target-aligned donor KV resident. The clock covers fresh verification, selection, upper-layer work, cache construction and next-token logits. CPU routing, queueing, target-specific donor alignment, decoding and cross-device access are outside the clock. The runner alternates donor order and interleaves identical donor A/A controls. The primary endpoint is metadata-time service minus carry-time service. A positive value means carry-forward reduced prefill latency. The unit of uncertainty is the task, not each of the eight timing repeats. [Runner](../harness/kv_paired_run.py)

## Engineering journal

1. Commit `92be0c2` fixed the primary contrast, fallback, cohort rule and promotion criterion before any new measurements. The carry, metadata and combined count models still use the previous 96 training tasks and residuals from five task-disjoint folds. The refactored code reproduced the earlier sealed predictions exactly.
2. Job 513420 measured every count from 604 to 1,024 on one training prompt and checked 94 counts on a second training prompt, different donor and different row permutation. On the 93 adjacent validation-grid differences the measured curve's mean absolute error was 0.041 ms versus 0.302 ms for a straight line. The frozen acceptance threshold was 0.4 ms and improvement over the line. The table passed. The 831→832 step cost 4.619 ms on the calibration case and 4.596 ms on the independent validation case. The table contains measured values at every integer in range. [Raw curve](../results/kv/fresh_time_routing/grid-samples.json) · [Input protocol](../results/kv/fresh_time_routing/grid-input.json)
3. Job 513432 computed only the most recent prior verifier observation for both donors. Its file contained 64 historical score arrays and no held-out target. At commit `dacf56d` all 32 placements were fixed and reproduced locally before submitting the first paired target job. On 31 tasks every count in all six forecast distributions was inside the service table. For DVC-4125 at least one distribution reached 588, so the time arms took the fallback. Carry-time differed from metadata-time on ten tasks. [Frozen decisions](../results/kv/fresh_time_routing/lock.json)

4. Four sequential eight-task timing allocations (513433, 513435, 513436 and 513437) completed all fixture and target checks. Each run also verified two historical score arrays against the full model, with zero maximum error. The paired phase collected 1,024 synchronized service samples. All six jobs together held a single H100 for **471 seconds (7 min 51 s)**. A separate local calculation rebuilt the primary mean directly from the AB pairs and reproduced every policy mean from the frozen placements.

## Reproduction

From the repository root, replay the final comparison using the compressed execution evidence in Git. It contains timing repeats and verification results. The raw generated text and token IDs are excluded.

```bash
export OPENBLAS_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_fresh_results
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

To reproduce the dispatch lock, put the third public trajectory shard at `../kv-tool-timing-work/shard2.parquet` beside the earlier local inputs, create `../kv-fresh-time-work`, then run the following. The acquisition used shard SHA-256 `fc28c2ab014c6c90d72026dda9cf8753e37b4b7b128c05c4232980cdcc99f3f7`. These steps use the committed development times and historical verifier arrays and need no GPU.

```bash
"$py" -m analysis.kv_fresh_inputs roster
"$py" -m analysis.kv_fresh_policy audit
```

The audit must reproduce 32 sealed placements per arm, with 31 requests covered by all forecast distributions. Each timing job's input checksum list identifies the exact test payload and checkpoint. [GPU batch evidence and accounting](../results/kv/fresh_time_routing/)
