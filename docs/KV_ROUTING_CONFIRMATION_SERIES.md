# From a historical failure fraction to a measured H100 routing decision

**On the final 24 untouched tasks, exact-count routing saved 0.153 ms per request versus the repeat-aware recency policy (0.33%).** The 95% family-bootstrap interval was +0.012 to +0.334 ms. The lower bound fell below the preregistered same-donor noise threshold of 0.036 ms. The result supports a conditional routing hypothesis and falls short of the criterion for a two-GPU trial. Across earlier independent tests, general carry-forward lost time on changed contexts, every exact verifier mask reproduced, and Nsight explained a 4.58 ms timing discontinuity. [Final decisions and measurements](../results/kv/exact_policy_confirmation/summary.json)

![H100 timing differences by routing policy and cohort](../results/kv/exact_policy_confirmation/service-comparisons.png)

## What the policies know at dispatch

Two replicas hold distinct donor generations for the same interior tool output. On arrival, each worker advertises its completed verifier observation for its own generation. Each observation includes how many eligible rows failed. A prompt, origin generation, matched-row mapping, anchors, model, verifier configuration and threshold together define the verification being repeated. The experiments assume that the origin KV remains resident and that earlier verification records survive even when the full KV for the earlier target is unavailable. Prompt histories came from real SWE trajectories; worker assignment, residency and zero queue delay were constructed.

The calibrated metadata policy forecasts per-worker service from prefix and shape features and a measured H100 time curve. The carry policy treats the donor's latest failure fraction as a forecast for the current request, with the previously calibrated error distribution. The exact-count policy uses a stronger fact when a historical prompt matches completely. If a worker previously failed F of N eligible rows on this same verification, the number of rows sent to the upper layers is 1,024 − N + F. It evaluates the hardware curve at that integer. Workers without a matching record retain their metadata forecast. A challenger must beat the metadata route by at least 0.1 ms of predicted service to switch. All policies saw the same donor states and queue conditions.

The simple repeat-and-recency comparator chooses the matching donor when exactly one has a matching prior and the newer donor when both match. It can use prompt identity and chronology without recording verifier outcomes. It is a stronger attribution test than comparing against metadata alone.

## 1. Does history transfer when the context changes?

The replication used the remaining 102 task representatives from the previous 150-task ambiguity screen. In 32/102 the donors' last failed-row fractions differed by at least ten percentage points. Carry-forward changed the metadata decision on 15/102. A fixed hash order and unique repository/passage rule selected 12 eligible tasks for the H100 timing pilot, including seven on which the policies agreed.

Carry-forward averaged **47.577 ms** versus **47.512 ms** for calibrated metadata. Its five switches won twice and lost three times. All five involved a target different from both latest verification prompts. Mean saving was **−0.065 ms** with a family-bootstrap 95% interval of **−0.371 to +0.231 ms**; negative saving means slower. Always choosing the newer donor averaged 47.458 ms. History's largest win saved 1.139 ms on sqlglot; its largest loss cost 1.292 ms on flake8-bugbear. The repeat-split faster-donor oracle recovered an estimated 0.105 ms/request over metadata in this sample. [Frozen choices](../results/kv/ambiguity_replication/lock.json) · [Paired H100 measurements](../results/kv/ambiguity_replication/summary.json)

## 2. When does an old verification remain valid?

Three independent shards yielded 122 naturally ambiguous task representatives. Of these, 76 had a target different from both historical prompts, 26 matched one, and 20 matched both. We selected 16 tasks per stratum without inspecting any target forward. The historical-only H100 run and policy lock preceded a separate run that revealed target verifier flags on both donors. Within this balanced sample we observed 48 exact donor-prompt pairs and 48 changed donor-prompt pairs. These equal group sizes are by design.

| Across 48 donor-prompt pairs per group | Exact match | Changed context |
|---|---:|---:|
| Entire historical mask reproduced | 48/48 | 0/48 |
| Individual flags that changed | 0 / 16,354 | 870 / 15,684 |
| Mean absolute error using the last failed-row count | 0 rows | 15.33 rows |
| Median absolute count error | 0 rows | 7 rows |

A separate set of paired service measurements on the prespecified 12-task roster gave **45.167 ms** for exact-count routing and **45.446 ms** for calibrated metadata. Four of the five switches saved time. Mean saving was **+0.279 ms** [95% interval +0.024, +0.673]. Its lower bound fell below the predeclared 0.030 ms same-donor noise threshold. The margin over simply choosing the newer donor was +0.024 ms [−0.015, +0.085]. The repeat-split oracle's mean gain over metadata was +0.284 ms. This pilot motivated an independent comparison against a competitor with explicit knowledge of exact repeats. [Separate protocols and measurements](../results/kv/exact_history_transfer/protocol.md) · [All donor outcomes and timing](../results/kv/exact_history_transfer/summary.json)

## 3. What changes at 832 active rows?

Eight alternating, uninstrumented comparisons on the original calibration task measured a **4.578 ms mean increase** going from 831 to 832 active rows. Nsight Systems then recorded four additional pairs on the same H100. Both shapes launched exactly **2,568 GPU kernels per invocation**. We matched all 20,544 traced kernels to their CPU launch ranges. Summed GPU kernel time increased from **45.004 to 49.533 ms**, a 4.529 ms difference. The profiler run did not supply any routing-policy outcome.

| Where summed GPU time increased | Additional ms per prefill |
|---|---:|
| Query and attention output projections | +1.927 |
| MLP up, down and gate projections | +1.963 |
| Key and value projections | +0.624 |
| All work outside the annotated upper-layer linear projections | +0.015 |

The kernel-name breakdown shows several matrix multiplication implementations disappearing or appearing as the row count changes. The upper-layer linear projections account for about 99.7% of the measured GPU-time increase. The trace identifies where the increase occurred; the vendor library's internal choice rule was unobserved. This explains why a router can make a timing error even when its row-count prediction is only one row off near this boundary. It is a calibration observation for this executor, shape and H100 software stack. [Ordinary wall timings](../results/kv/shape_trace/ordinary.json) · [NVTX/CUDA attribution](../results/kv/shape_trace/summary.json)

## 4. Does reusing the mask itself save time?

Eight other tasks from the mechanism study had never been timed in its placement pilot. Both arms ran on **the same donor**. One performed normal verification. The other looked up the earlier bitmap under a SHA-256 key binding the prompt, generation, mapping, anchors and model/verifier identity, unpacked it, and passed the active indices into the existing forced-mask executor. The timed call included building the key, looking it up, unpacking and preparing indices. A changed token, generation, mapping or threshold missed the cache in the controls.

The bitmap payload occupied 36–53 bytes per case. Each entry also needs its 32-byte digest key and index storage. Warm-cache execution preserved the active indices, next-token logits, every layer's K and V tensors, and the greedy continuation on all eight tasks. Yet it averaged **45.993 ms** versus **45.869 ms** for normal verification. Replay was slower on every task, costing **0.123 ms** on average [95% cost interval 0.094, 0.152]. The experiment measured the net effect of this implementation. Individual CPU lookup, copying and GPU savings were not separately timed. The final routing test therefore reused the historical count for scheduling and kept normal verification for execution on both arms. [Safety checks and raw timings](../results/kv/verified_mask_replay/mask-results.json) · [Paired analysis](../results/kv/verified_mask_replay/summary.json)

## 5. Can exact-count routing beat a repeat-aware baseline on a final holdout?

The last three untouched shards supplied 129 metadata-ambiguous task representatives. Of these, 30 matched one prior and 16 matched both. We took 24 unique repositories and passage hashes in the prespecified order, with 18 one-match and six two-match requests. Seven routes differed from the repeat-aware recency baseline before any target timing. Both arms ran the standard verifier. All 24 requests contributed to each mean.

| Final policy | Mean measured prefill | Mean saving from switching to exact-count routing |
|---|---:|---:|
| Calibrated metadata (suffix rule made the same choices) | 46.464 ms | +0.199 ms [−0.036, +0.575] |
| Always choose the newer donor | 46.461 ms | +0.197 ms [−0.031, +0.556] |
| **Repeat-aware recency, primary competitor** | **46.418 ms** | **+0.153 ms [+0.012, +0.334]** |
| Exact-count routing | 46.265 ms | Reference |
| Carry-forward (fitted history made the same choices here) | 46.235 ms | −0.030 ms [−0.064, +0.001] |

Five switches beat the primary competitor, two lost time, and seventeen placements agreed. Removing any one task left a positive mean saving, with a minimum of +0.089 ms. The preregistered rule also required the lower bootstrap bound to exceed the 0.036 ms A/A statistic. That part failed. The interval and the noise threshold answer different questions; both were specified before timing.

With **one matching prior**, exact-count routing won all four changes against the repeat-aware competitor, saving 0.181 ms averaged across 18 tasks. The largest gain was 1.634 ms on quom. With **two matching priors**, it won one switch and lost two, saving 0.071 ms averaged across six. These small subgroups explain where the measured effect came from. The single-match interval was +0.003 to +0.423 ms and the two-match interval was −0.091 to +0.315 ms.

A diagnostic of the signed A-minus-B time gap clarifies the remaining problem. Where both workers had exact historical counts, the curve's gap prediction had 0.084 ms mean absolute error. With only one exact count, the corresponding error was 1.221 ms. Substituting both *realized* counts retrospectively reduced it to 0.064 ms on those same 18 tasks. The unknown donor's current repair work still matters even when the other donor's count is known exactly. Carry-forward's slightly faster secondary mean on this cohort also argues against declaring a universally best estimator. [Per-task routes, timing, and prediction errors](../results/kv/exact_policy_confirmation/summary.json) · [Final protocol](../results/kv/exact_policy_confirmation/protocol.md)

All 48 final donor runs matched the same-mask reference with zero measured next-token logit error and identical greedy continuations. Compared with dense execution, 48/48 first tokens and 25/48 continuations agreed. The earlier 12-task replication and 12-task exact pilot each had 24/24 same-mask matches, with 14/24 and 15/24 dense continuation matches respectively. These checks establish executor fidelity to the selected masks. Task-level answer quality remains open. Across this series Slurm recorded **9 minutes 52 seconds of held single-H100 time**. These are single-device paired counterfactuals with empty queues; physical two-GPU serving and client p95 remain unmeasured.

## How common is this input?

We replayed the CPU input filter on every observation, including later qualifying arrivals from the same task. This descriptive coverage analysis uses observable prompts only. The count covers long repeated interior spans with two distinct donor origins, a target different from both origins, close suffix lengths, a metadata service gap within 0.50 ms and at least one matching completed verifier prompt.

| Source shards | Counted arrivals | Metadata-ambiguous partial reuse | One matching verification | Two matching verifications |
|---|---:|---:|---:|---:|
| 3–5 | 519,979 | 686 | 94 | 35 |
| 6–8 | 503,046 | 453 | 66 | 40 |
| 9–11 | 504,252 | 810 | 96 | 38 |
| **Total** | **1,527,277** | **1,949** | **256** | **113** |

Thus 369/1,949 (18.9%) of ambiguous partial-reuse arrivals, or 369/1,527,277 (0.0242%) of all counted observations, met the exact-history condition. These are event counts from the pinned SWE trajectories under the stated construction. They do not measure live cache residency. Other workloads and broader span or ambiguity ranges can have different coverage. Any performance claim based on the selected exact-match requests should keep this coverage alongside it. [First three shards](../results/kv/ambiguity_replication/event-coverage.json) · [Second three shards](../results/kv/exact_history_transfer/event-coverage.json) · [Final three shards](../results/kv/exact_policy_confirmation/event-coverage.json)

## Research decision

Keep the count as routing metadata when the previous verification matches exactly and keep the standard execution path in this prototype. The hardware result supports predicting milliseconds from integer active-row counts on the measured configuration. Generic reuse of a stale failed fraction has weaker evidence, and the CPU bitmap path currently costs time. A placement win over the strongest repeat-aware baseline remains below the team's promotion criterion.

For a further study, prioritize a trace where a long-lived interior donor survives after a previously verified target's full KV has been evicted. Measure that residency and compare with ordinary exact-prefix KV caching first. For one-match cases, test whether the observed donor's known repair count improves the estimate of the other donor's cost, fit only on separate tasks and retain the repeat-aware recency competitor. The scientific question is whether enough eligible arrivals combine real cache availability, a meaningful time gap and a dispatch-visible advantage to justify physical device and queue experiments.

## Experiment order and reproduction

The first protocols were committed at `ae184f6`, the 102-task input manifest at `bea0a11`, and the replication choices at `66acc59`. The independent mechanism choices were locked at `570cfaa` before the target reveal. The same-donor execution experiment was specified at `b5af736`; its inputs were sealed at `0eac542`. The final policy and comparator were specified at `210ee92`, the fresh cohort was fixed at `bce9fb6` and all final choices at `4ec3c87`. Each job used one H100, four allocated CPUs and the dev partition. All GPU allocations were sequential.

From the repository root the following checks use committed, content-free measurement evidence. They also verify the sealed H100 historical probe and target masks, worker choices and output hashes where applicable.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_replication_results replication
"$py" -m analysis.kv_replication_results exact
"$py" -m analysis.kv_mask_replay report
"$py" -m analysis.kv_final_results
"$py" -m analysis.kv_confirmation_figure
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

On the original workstation, the raw Nsight Systems report and its SQLite export are in the sibling `kv-shape-trace-work` directory. To open the timeline or audit the attribution again, use these commands. In the timeline, expand the NVTX ranges named `shape/831/...` and `shape/832/...` and their `linear/...` subranges.

```bash
nsys-ui ../kv-shape-trace-work/shapes.nsys-rep
"$py" -m analysis.kv_shape_trace_report ../kv-shape-trace-work/shapes.sqlite
```
