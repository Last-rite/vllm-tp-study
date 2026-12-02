# Does recent verifier history identify the faster GPU?

**December 3 decision.** Keep calibrated metadata as the default on this SWE workload. We tested two ways of using the last completed donor verification. Weighting it by prefix similarity cost 0.075 ms per arrival against metadata with the same prefix and age information. Using it to price waiting jobs saved an estimated 0.079 ms at medium-load p95 in simulation. Neither result met its prespecified criterion for a GPU run. Both experiments ran locally on saved H100 measurements.

## Experiment 1. Can the router recognize stale history?

For a donor, take the last 512 tokens before the reusable span in the new request and at the donor's latest completed observation. Let q be the fraction of distinct tokens in the union that appear on both sides. A score of 1 means the token sets agree; their order can still differ. M is the donor's existing metadata service forecast. C is the service forecast made by carrying its latest failed-row fraction forward and applying the same hardware time curve.

Both policies receive a common correction to M based on q and the age in trajectory positions. The candidate adds α × q × (C − M) for each donor. We learned α and the common correction from **signed A-minus-B service time differences**. Only the prior verification is visible at dispatch. A different decision must improve predicted service over the original row-based metadata choice by at least 0.1 ms. Reconstructing the inputs reproduced all 32 fresh tasks' sealed service forecasts and calibrated routes.

We partitioned the 56 tasks from 44 repositories into five repository-held-out folds for the new fit. There were supported time forecasts for 54 tasks. The other two kept the frozen fallback and counted in all placement means. The original 96-task row predictors and development time curve were held fixed. These are retrospective development results on previously studied cohorts. The confidence intervals resample the saved out-of-fold outcomes and do not capture retraining uncertainty or variation from a new hardware run.

| Policy | Mean selected H100 service, ms/request |
|---|---:|
| Original calibrated metadata | 53.020 |
| Metadata with the prefix and age correction | 52.978 |
| Same correction plus a constant history blend | 53.071 |
| Same correction plus prefix-weighted history | 53.053 |
| Carry the last failed fraction forward through the time curve | 53.085 |
| Earlier close-only history rule | 53.055 |

Against the matched metadata policy, 3 switches saved 1.460 ms and 4 lost 5.662 ms. The other 49 placements agreed. The mean saving was **−0.075 ms** with a repository-bootstrap 95% interval of **[−0.283, +0.049] ms**. The largest loss was 4.572 ms on pint-pandas. Against untouched calibrated metadata, the weighted policy lost 0.033 ms/request. On the 54 covered pairs, the mean absolute error in the A-minus-B time gap was 0.565 ms for matched metadata and 0.589 ms for weighted history. The 13 longer spans (at least 256 eligible rows) had one changed route, which lost 0.950 ms. Training on the early cohort and testing the fresh one after purging common repositories gave α = 0 and identical decisions to matched metadata. In reverse, history cost 0.170 ms/request.

Prefix similarity contained some information about staleness. Among 40 tasks where q differed across donors, the higher-q donor had a more accurate last fraction in 17, a less accurate one in 11, and the same error in 12. The other 16 tasks had equal q. On ReFrame-2999 the current prefix had q = 1.00 on A and 0.294 on B. B's failure fraction fell from 56.2% to 1.4%. Lowering confidence in B's history made sense, yet the weighted router still picked A, costing 0.950 ms. **Detecting that a past observation is unreliable does not tell us which direction the current service cost moved.**

A local Python microbenchmark measured 115 µs/request to recompute both existing context feature vectors from tokens and 0.106 µs/request for the additional scalar mix using cached features. These medians cover the indicated loops only. The common metadata inputs were already available to both arms. The primary result missed the promotion threshold even before charging any incremental time. [Protocol](../results/kv/context_reliability/protocol.md) · [Frozen dispatch inputs](../results/kv/context_reliability/inputs.json) · [All folds, fits and per-task decisions](../results/kv/context_reliability/summary.json)

## Experiment 2. Can history predict the wait at each GPU?

We simulated two first-come, first-served replicas. Both policies estimated the incoming request and currently executing job with identical metadata. We changed only the predicted service of jobs already waiting, using the frozen metadata-plus-history forecast. Each policy then routed the same arrivals and accumulated its own queues. An additional diagnostic supplied exact future service solely for the waiting jobs. That diagnostic measures the leverage available to this particular greedy policy.

The service pairs came from the 24-task and 32-task H100 cohorts. All prompts had 1,024 tokens. Across the 112 measured donor services, the mean was 53.34 ms and the standard deviation was 3.51 ms. Each cohort used 32 paired arrival seeds in each regime. The first two shuffled passes warmed the queues and the next ten were scored. Each cohort received equal weight. Confidence intervals measure arrival and ordering uncertainty conditional on these same tasks. The simulator assumes two resident donors, serial prefills and fixed service costs. Its latency ends at prefill completion. Live client time to first token, batching, cache evolution, answer quality and two-device contention remain unmeasured here.

| Arrival pattern | Metadata p95, early / fresh | P95 saved by history | Relative saving, paired-seed 95% interval |
|---|---:|---:|---:|
| Idle | 55.77 / 56.27 ms | 0.000 ms | 0.000% [0, 0] |
| Medium | 179.44 / 189.30 ms | +0.079 ms | +0.047% [−0.083%, +0.185%] |
| Bursts of eight | 218.79 / 220.54 ms | +0.072 ms | +0.032% [−0.033%, +0.110%] |

At medium load, 42% and 43% of arrivals saw at least one replica with a waiting job, but the routes across policies differed for only 1.76% and 2.98% of arrivals. On the common metadata schedule, the mean absolute error in total wait at replicas with waiting jobs improved from 2.28 to 1.88 ms in the early cohort and worsened from 1.36 to 1.41 ms in the fresh cohort. Even granting the greedy router exact costs for its waiting jobs gave a pooled point saving of only 0.121 ms at medium p95, or 0.055%. The prespecified target was 5%. Waiting jobs were common enough to exercise the policy. More precise estimates rarely changed the eventual tail latency in this experiment. [Protocol](../results/kv/queued_service/protocol.md) · [All 192 paired trials and summaries](../results/kv/queued_service/summary.json)

## Next experiment

Change the input in a controlled way before changing the estimator again. Build matched recurrent-tool or retrieval requests with the same reusable passage, target position and donor generations. Hold one donor's surrounding prefix stable while changing the other's tool state, then mirror A and B. Include stable/stable, exact-prefix repeat and short-span controls. Record the fraction of a natural stream meeting each condition to keep a conditional win interpretable. Select on dispatch-visible conditions before inspecting either donor time. A count gap can justify a timing pilot only when the measured hardware curve covers the prompt shape.

The first hardware question for an eligible new regime is how much reproducible time metadata leaves on the table. On one H100, use independent alternating AB/BA blocks to select and evaluate the faster donor, include A/A noise controls, and retain every request in the prespecified population. If there is repeatable headroom, freeze the policy and test on untouched tasks before a device-swap or two-replica benchmark. A history policy can make a service claim when a dispatch-visible signal recovers that headroom at acceptable quality. The current fixed-length SWE replay supplies no basis for a 5% GPU serving claim.

## Reproduction

From the repository root, these two commands use committed data and reproduce the two summaries. The additional context audit rebuilds frozen inputs and requires the original local token rosters under the sibling work directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_context_reliability evaluate
"$py" -m analysis.kv_queued_service audit
"$py" -m analysis.kv_context_reliability audit
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

The focused tests change held-out times, swap worker identities, perturb suffixes and alter future service in a fixed queue state. They also verify that identical forecasts reproduce identical routes and latencies.
