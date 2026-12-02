# Can we predict H100 prefill time from the number of active rows?

A measured timing curve transferred between two SWE prompts on one H100. For 36 held-out changes in active-row count, its mean absolute error was **0.048 ms**, compared with **0.555 ms** for a linear model. A second check found that a donor’s last failed fraction was informative about its next active-row count. On 24 previously studied chronological tasks, metadata alone missed by **19.77 rows** on average, metadata plus history by **5.63**, and carrying forward the historical fraction by **4.96**. These are component measurements. An end-to-end routing speedup remains unverified. [Timing results](../results/kv/service_calibration/summary.json) · [Count results](../results/kv/service_calibration/count-summary.json)

## Transferring a measured timing curve

We selected two different tasks from the original 96-task SWE training set in a fixed order using only visible lengths. For the first task (pygame-menu-357, donor A) we measured prefill service at 15 active counts per prompt length. For the second (BuildingsPy-249, donor B) we changed the prompt, donor and nested mask permutation while retaining the same dimensions. Each prompt length had three five-count bands centered on N−192, N−128 and N−64, and six counterbalanced repeats per count. Both prompts retained the complete visible tool output. We measured the time change between neighboring shapes by subtracting the median times for consecutive counts within each band.

For the straight-line baseline, we fitted service time against count on the 15 development measurements at each prompt length. Its slope predicts the time change for adding one row. The lookup predictor uses the measured development difference at the exact same two counts. Each length contributes 12 one-row contrasts. The test is transfer to another input at dimensions seen during calibration.

| Total prompt tokens | Linear predictor error | Measured-curve error |
|---|---:|---:|
| 512 | 0.235 ms | 0.089 ms |
| 768 | 0.422 ms | 0.024 ms |
| 1,024 | 1.009 ms | 0.031 ms |
| **All 36 changes** | **0.555 ms** | **0.048 ms** |

For a 1,024-token prompt, increasing the active count from 831 to 832 cost 4.479 ms in development and 4.438 ms in validation. The corresponding 895→896 transition cost 1.769 and 1.704 ms. Even the sign varied by shape: at 512 tokens, 383→384 *saved* 0.444 and 0.344 ms. Conditions shared a node, software stack, batch size of one and GPU model. Forced masks bypassed the verifier threshold decision. We have two tasks and one session; neither between-device portability nor generalization to unmeasured counts has been established. [Frozen inputs](../results/kv/service_calibration/inputs.json) · [540 measurements](../results/kv/service_calibration/samples.json)

## Can a router locate a donor on that curve before dispatch?

For the earlier chronological SWE workload, the router knows how many rows are required fresh and how many are eligible for reuse. The uncertain quantity is the fraction of eligible rows that will fail verification:

```text
active rows = required fresh rows + eligible rows × current failure fraction
```

We fit a simple model for this fraction on both donors of each of 96 training tasks. Available features were prefix position, token overlap and common suffix against each donor origin and last verified prompt, plus eligible share. We compared metadata alone, metadata plus the donor's historical failed fraction, and a simple forecast that carries that fraction forward. For each method we estimated uncertainty with out-of-fold training residuals, holding out entire tasks. We added these residuals to each new point forecast, clipped to the legal range and converted to integer counts. The table evaluates the distribution mean and equal-tail 80% interval. Both donors on each of 24 earlier evaluation tasks are included.

| Dispatch predictor | Mean absolute error | Donors within one row | Coverage of 80% interval | Mean interval width |
|---|---:|---:|---:|---:|
| Metadata | 19.77 rows | 2/48 | 37/48 | 56.7 rows |
| Metadata + latest failed fraction | 5.63 rows | 9/48 | 38/48 | 16.9 rows |
| Carry forward the latest failed fraction | 4.96 rows | 18/48 | 38/48 | 14.3 rows |

Adding history reduced absolute prediction error by **14.15 rows**, with a 95% paired task-bootstrap interval of **8.43 to 20.67**. Carry-forward had the lowest observed error here. This cohort was already studied, contains only 1,024-token prompts with seven occurrences of an identical tool observation, and does not establish performance for ordinary arrivals. Good absolute count estimates alone do not guarantee the right worker choice. In particular the history interval still spans about 17 rows, while a one-row change can cost several milliseconds.

**Coverage limits the next policy test.** Only 2 of 48 realized donor counts from the old SWE cohort landed on measured grid points. Both belonged to the same request. Computing a two-donor time comparison for the remaining 23 tasks would require extrapolating beyond the measured counts. We have therefore not assigned a latency saving to these forecasts. [Frozen predictions](../results/kv/service_calibration/count-lock.json)

## Decision and engineering journal

1. Commit `1dd2564` froze the timing design and endpoint; `ce6ce7e` fixed the input manifest, generator and scoring code. Nano5 job 513391 completed all 540 timed forwards on one H100 in 51 allocation seconds. Checksums match the remote output. [Slurm accounting](../results/kv/service_calibration/slurm-accounting.txt)
2. After the curve transferred, commit `160a66a` specified a retrospective absolute-row feasibility study. Commit `d719a3b` froze every donor forecast before the new evaluator joined it to the existing target counts. All features and residuals used to construct those forecasts came from dispatch-visible inputs and training outcomes. [Count protocol](../results/kv/service_calibration/count-protocol.md)
3. The next policy experiment should calibrate a denser service table over the count ranges forecast from **development** traffic, independently check its interpolation error and use an explicit fallback where coverage is poor. For each donor average the measured service cost over its predicted count distribution. Compare metadata alone, the carry-forward baseline and metadata plus history on fresh tasks. The primary result should be measured paired H100 milliseconds with every eligible request in the denominator. Schedule a two-device physical swap if the one-device evidence warrants it.

Replay the timing comparison from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
(cd results/kv/service_calibration && sha256sum -c output-sha256)
"$py" -m analysis.kv_service_calibration report
"$py" -m analysis.kv_absolute_rows evaluate
```

The two commands reproduce the tables from checked-in measurements and sealed predictions. With the original local chronological roster present, `python -m analysis.kv_absolute_rows audit` also reconstructs those predictions. [Question-similarity study](KV_QUESTION_TRANSFER.md)
