# Does verifier history save H100 time on repeated software-tool output?

On 24 held-out SWE-agent tasks the metadata router averaged **52.661 ms** per prefill. Adding the latest historical failed-row fraction when metadata was close averaged **52.678 ms**. Positive savings favor history. The estimated saving was **−0.017 ms** per task, with a 95% paired task-bootstrap interval of **−0.510 to +0.380 ms**. All 24 tasks passed the predeclared execution controls and contributed to the estimate. The experiment did not meet the criterion for taking this policy directly to a live two-replica trial. [Frozen protocol](../results/kv/causal_tool_timing/protocol.md) · [Task-level results](../results/kv/causal_tool_timing/summary.json)

## What the experiment measures

Each task supplies one tool output that appeared seven times in a recorded trajectory, with different prompt prefixes. Two earlier occurrences populate hypothetical local donor caches. For each donor, its last completed verification supplies a fraction: the number of eligible rows whose attention-weighted L1 value drift exceeded a threshold, divided by the number tested. Metadata describes prefix position, token overlap and common suffix for the origin and that last verification. Two normalized ridge models predict the difference in current failed-row counts between the donors. The router uses the model with the historical fraction when the metadata-only predicted gap is at or below the training median. Both policies choose the donor with the smaller predicted cost. [Policy and fit](../analysis/kv_causal_tools.py)

The final 32 tokens of the tool output serve as fresh attention queries. Every token supplied to the model was already visible when the tool result arrived. Using the next assistant action would require information from the future. The selector restricted the sample to recurring outputs. This experiment cannot estimate how often such requests occur in ordinary traffic. All 24 test prompts reached the 1,024-token cap. At fixed prompt and output lengths the span starts at the same position across a task's cropped views, so the positional-offset feature did not distinguish those donors. Longer histories, cold requests, different cache budgets and live queues remain open. [Cohort and input hashes](../results/kv/causal_tool_timing/cohort.json)

We refit the threshold and both models on 96 tasks from shard 0. The 24 test tasks came from shard 1, excluded every task in the earlier N44 and chronological-pilot cohorts, and shared no task or selected output hash with training. A first allocation produced training scores and historical test scores. Git recorded all 24 test decisions before either donor was timed. We measured both donors on the same H100 within each request, with eight alternating-order pairs and eight same-donor control pairs. The clock covers prefill, including verification, row selection, upper blocks, cache assembly and next-token logits. The donor is already resident and aligned for the target. CPU routing, key realignment, queueing and decoding latency fall outside the clock. [Frozen decisions](../results/kv/causal_tool_timing/input-manifest.json) · [Executor](../harness/kv_paired_run.py)

## Where the time went

Ten requests met the close-metadata condition. History changed six placements, producing four faster prefills and two slower ones. Across all requests the mean upper-layer row count fell from **935.875 to 931.000**, a saving of **117 rows total** or **4.875 rows per request** (95% task-bootstrap interval **−0.042 to +11.958**). The changed placements alone saved 19.5 rows on average but lost 0.070 ms on average. The following differences all use metadata minus history.

| Changed task | Metadata rows | History rows | Rows saved | H100 ms saved |
|---|---:|---:|---:|---:|
| Pyrr-88 | 1,009 | 1,012 | −3 | +0.094 |
| pybids-492 | 1,019 | 1,011 | +8 | −0.130 |
| pint-pandas-204 | 831 | 832 | −1 | −4.572 |
| DocumentTemplate-55 | 726 | 667 | +59 | +2.434 |
| python-sdk-272 | 986 | 984 | +2 | +0.033 |
| dvc-6565 | 998 | 946 | +52 | +1.724 |

Across the 17 tasks with unequal row counts, the smaller placement was faster 13 times. The signed A-minus-B row and service differences had a Spearman correlation of 0.636 across all 24. The median absolute donor time gap was 0.177 ms. The mean of the per-task median absolute same-donor differences was 0.030 ms. Selecting a donor by its measured time in four repeats and scoring it in the other four, then reversing the halves, saved **0.175 ms** on average versus metadata (95% interval **−0.002 to +0.449**). This measures how much of the donor advantage was reproducible under this service workload. It is a retrospective benchmark for opportunity. Omitting one task at a time moves the primary mean saving between −0.124 and +0.181 ms. [Auditable measurements](../results/kv/causal_tool_timing/)

Both donor routes on all 24 tasks produced the same final logits as the full-shape reference implementing the same reuse mask, and the same greedy continuation through up to 32 tokens. Comparing each policy against ordinary dense inference gives a different quality check. Both matched the dense first token on 24/24 tasks. Metadata matched the entire dense continuation on 17/24, history on 19/24. We did not execute the generated software actions or measure downstream task success.

## Engineering journal

1. Fixed the prompt boundary, roster selection, reporting denominator and decision criterion in commit `105696c`. A local test changed the future action and checked that the prompt stayed identical. Froze the 96/24 roster in `4b0410f`.
2. One H100 computed 432 score arrays in job 513089. Held-out inputs in this job contained only donor origins and their historical verification prompts. Fitted the median-positive row threshold (0.00054601545) and close-metadata cutoff (6.21754 predicted rows) locally. Frozen decisions are at `ab04041`.
3. Timing job 513090 hit its wall limit. It left 14 complete timing blocks and checks for the fifteenth task. Before inspecting additional outcomes, recorded the continuation indices in `682498e`. Job 513337 ran the remaining ten in their original order. The duplicate fifteenth-task checks agreed, both fixtures passed, and four historical-control arrays (756 rows total) matched the full model's threshold decisions and scores exactly. Every included request has all 32 ordered measurements. Both timing jobs ran on hgpn01. Slurm recorded 16, 371 and 98 allocated seconds respectively for calibration and the two timing jobs, totaling **485 H100-seconds**. [Accounting](../results/kv/causal_tool_timing/slurm-accounting.txt)
4. In the largest loss, the 832-row donor was slower than the 831-row donor in all eight pairs, by 4.48–4.63 ms. A separate CUDA-event sample located 4.47 ms of the difference after row selection, in the upper layers and output head. This association suggested a controlled shape measurement. We froze its conditions in `70e2d67` before collecting them. [Shape protocol](../results/kv/causal_tool_timing/shape-protocol.md)

## Holding everything fixed except the extra row

Job 513349 tested the pint-pandas prompt and the first other eligible prompt in frozen roster order, savoia-11. Within each fixed prompt and donor we grew a nested mask by one eligible row at a time. We repeated this with rows taken from the start of the matched span and with rows selected in a seeded permuted order. Both layouts retained all required fresh positions. Each condition had eight repetitions with counterbalanced order, giving 448 timed forwards. The program wrote both complete task records. Slurm subsequently marked the allocation TIMEOUT at 190 seconds; the cause of the delay after the final write was unverified. We rechecked the output hash after the job ended and audited the expected order and count of every sample. All four jobs together held one H100 for 675 seconds (11 min 15 s, allocation-level accounting). [Diagnostic accounting](../results/kv/causal_tool_timing/shape-accounting.txt)

| Change in active rows | Range of median wall-time changes across 8 conditions |
|---|---:|
| 829 → 830 | −0.011 to +0.084 ms |
| 830 → 831 | −0.021 to +0.050 ms |
| **831 → 832** | **+4.488 to +4.570 ms** |
| **832 → 833** | **−3.813 to −3.715 ms** |
| 833 → 834 | −0.026 to +0.073 ms |
| 834 → 835 | +0.003 to +0.101 ms |

All 64 within-round comparisons at 832 versus 831 were positive, from +4.369 to +4.664 ms. Upper-block and output-head event times reproduced the jump (condition medians +4.491 to +4.558 ms). Adding a single fresh row was sufficient to reproduce the large cost on this H100 executor. The observation covers two 1,024-token prompts at batch one. Identifying the responsible operator or kernel would require finer profiling. Forced masks serve only as a timing intervention. [Condition estimates](../results/kv/causal_tool_timing/shape-summary.json) · [Measurements](../results/kv/causal_tool_timing/shape-samples.json.gz)

## Policy decision and next experiment

Keep verifier history as a candidate signal and change the target it predicts. Two donors with a predicted difference of one active row could be at 830 versus 831 or at 831 versus 832. These measurements give those transitions very different costs. Moreover, smaller row count won on only 13 of 17 unequal-row requests. A single linear conversion from rows to milliseconds would miss both effects.

1. Measure service time versus absolute active count on development prompts, using a spread of prompt lengths, row counts, donors and mask layouts. Reserve entire prompts for validation. Repeat across lengths and independent sessions to learn which timing changes are reproducible.
2. Use metadata to predict each donor's distribution of absolute active counts. Add historical failed fraction as the experimental feature. Integrate each predicted distribution against the same measured service-time curve. A distribution lets the policy account for the risk of crossing a costly count. Keep the existing row-based policy and a metadata-only time-based policy as comparators; the latter isolates the value of history from the value of the new timing model.
3. Freeze the predictors and an expected-benefit threshold on development data. Test on fresh tasks with paired donor timings, report all eligible requests, compare quality, and estimate donor choice headroom. Treat the current SWE timing cohort and the diagnostic prompts as development evidence for future policy revisions. Advance to the physical two-GPU donor swap when the new comparison demonstrates an advantage; a live test still needs queue and cache-placement measurements.

## Reproduction

From the repository root, the following commands replay both summaries from the committed evidence without a GPU or raw trajectory text:

```bash
export OPENBLAS_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_causal_tool_report
"$py" -m analysis.kv_tool_shape_report
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

Expected outputs include 24 timed tasks, six placement changes and a mean saving of −0.0173793 ms. The shape report prints eight condition medians for the 832-minus-831 contrast. To rebuild the frozen token inputs and decisions locally, provide the two pinned parquet shards, tokenizer and N44 family roster at the paths in `analysis/kv_causal_tools.py`. Run `python -m analysis.kv_causal_tools inputs` and then `python -m analysis.kv_causal_tools freeze` using the same environment and committed calibration scores. The evidence archives preserve timing repeats, active row indices, layer shape checks and original file hashes. The local copy of the raw generated text and token IDs is in the working directory outside Git. [Calibration input builder](../analysis/kv_causal_tools.py) · [Timing audit](../analysis/kv_causal_tool_report.py) · [Shape audit](../analysis/kv_tool_shape_report.py)
