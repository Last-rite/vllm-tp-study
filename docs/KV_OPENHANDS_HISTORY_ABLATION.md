# Separating request-context history from verifier feedback

Verifier feedback reduced the mean absolute error in predicting failed rows by **13.76 rows per donor** on 146 repository-held-out tasks. On 26 separate coding-agent issues with recorded replay waits, the deployed selective policy saved **0.55 ms per request** against its matched text-only control (95% issue interval −0.28 to +1.93 ms). One DVC veto accounted for the positive mean. Remembering the last request's text and geometry alone cost **1.08 ms per request** against the origin-only router. The CPU analysis used zero SU. The follow-up H100 allocation used **0.40 SU**. [Completed timing results](../results/kv/openhands_loops/openhands-ablation-replay-results.json)

## What changed across the three routers

| Arm | Information available for each resident donor |
|---|---|
| A, origin | Current span size, current and origin lengths and positions, and similarity between the two contexts before the shared span |
| B, last request | A plus the previous completed request's geometry and similarity to the current pre-span context |
| C, verifier feedback | B plus the fraction of rows the donor failed on the previous request and its interaction with prior/current similarity |

Each arm refits the same ridge estimator and monotone calibration, uses the same conversion to predicted milliseconds, and compares fresh and verified execution on both workers. Equal profitable net gains use the same context tie-breaker. C is the feedback predictor applied to every decision. We also evaluated the previously deployed selective veto and donor tie rule with its own matched on/off comparison.

## Prediction accuracy on 146 separate tasks

The repository-held-out long-agent panel has two measured donors for each task. We calculated absolute failed-row error per donor, averaged the two donors within each task, and resampled whole tasks to calculate paired 95% bootstrap intervals. These are raw row forecasts before the serving calibration.

| Arm | Mean absolute error per donor | Change in error from adding the new information |
|---|---:|---:|
| A | 55.05 rows | — |
| B | 55.95 rows | 0.91 more rows of error (95% interval −0.02 to +1.85) |
| C | 42.19 rows | 13.76 fewer rows of error (95% interval +4.96 to +22.86) |

The relative error reduction from B to C is 24.6%. This supports the narrower claim that a donor's earlier verifier result helps predict its next failure count on this panel. The interval for adding only the previous request's context includes zero. [Models and calibration](../results/kv/openhands_loops/history-ablation-fit.json)

## Original archive on the 26 OpenHands issues

The original roster contains one eligible 4K cropped request per issue. Service came from one H100 and waits came from replay. An unchanged action contributes exactly zero to the paired comparison. Where a new policy picks a donor with no recorded timing, its paired saving is unknown. Every route with a next-token check agreed with dense execution. At replay waits the check covers all 26 choices for A and deployed selective history, and 25 choices apiece for B, C, and the matched selective control.

| Increment at recorded queue waits | Identical actions | Changed actions | What the saved H100 timings establish |
|---|---:|---|---|
| B over A | 24 | Two fresh → verify | Verifying on Conan issue 13788 cost 11.42 ms. The DVC issue 9395 worker-1 verification is unmeasured. |
| C over B | 24 | One fresh → verify, one verify → fresh | Both changed comparisons need a missing donor timing. One is Conan issue 12397, the other is DVC issue 9395. |
| Deployed selective feedback on vs. off | 22 | Three donor switches, one verify → fresh | The switches together cost 2.44 ms. The fresh veto must save more than 2.44 ms on DVC issue 9395 to produce a positive mean. |

The missing DVC measurement answers two different questions. Both original replay queues were equal on that issue. Let *x* be the milliseconds saved by verifying worker 1's donor versus fresh. Then B's total saving over A is *x* − 11.42 ms, and the deployed selective rule's total over its matched control is −*x* − 2.44 ms. Divide by 26 for their respective means. On this sample both comparisons cannot have a positive mean simultaneously. The published 16.28 ms DVC veto saving was relative to **worker 0's donor**. Substituting it for worker 1 would give the wrong answer.

With all waits set to zero, B versus A changed once, C versus B four times and deployed selective feedback eight times. The available timings still leave at least one changed route unmeasured in each comparison. These retrospective policies were evaluated on issues whose earlier aggregate results were known. Ordinary prefix caching on cumulative prompts and live two-worker client latency remain separate experiments. [Per-issue measurements, missing route IDs and sensitivity](../results/kv/openhands_loops/history-ablation-results.json)

## Follow-up measurement design

For the three replay-wait comparisons, only two additional verified routes are required. Measure worker 1's donor on `iterative__dvc-9395` and worker 0's donor on `conan-io__conan-12397`. Keep the original origin and target token hashes, dense control, warmup, eight interleaved timing repetitions and next-token check. The first route alone resolves B versus A and the deployed on/off comparison. Adding worker 1 on `conan-io__conan-12397` and worker 1 on `iterative__dvc-4066` also resolves the equal-wait sensitivity. These are measurements that complete this retrospective cohort. An independent prefix-aware evaluation still needs new issues and ordinary prefix execution.

## Completed H100 comparison

Job 515449 ran for 29 seconds on one H100. Across eight interleaved timing rounds, verifying DVC worker 1 cost **16.68 ms** relative to fresh (paired range 14.30–19.88 ms). The receiver accepted 295 of 2,048 candidate rows. Verifying Conan worker 0 cost **3.56 ms** (range 2.10–5.88 ms) and accepted 687 rows. Both routes agreed with dense on the next token. The upper-attention reference and optimized receiver differed on 10 and 31 thresholded row decisions respectively. The timing comparison uses the optimized receiver on every route. [Raw timing, masks and logits diagnostics](../results/kv/openhands_loops/openhands-ablation-replay-raw.json) · [Slurm receipt](../results/kv/openhands_loops/openhands-ablation-replay-accounting.json)

| Change at recorded waits | Mean ms saved per eligible request | 95% issue-bootstrap interval | Actions changed |
|---|---:|---:|---:|
| B adds last-request text and geometry to A | −1.08 | −2.80 to 0.00 | 2/26 |
| C adds verifier feedback to B on every decision | +0.50 | −0.41 to +1.92 | 2/26 |
| Deployed selective feedback versus its matched text-only control | +0.55 | −0.28 to +1.93 | 4/26 |

B turned fresh into verification twice and lost on both. C avoided B's DVC loss but introduced the smaller Conan loss. As a descriptive comparison, C cost **0.58 ms per request** relative to A, with slower routes on two Conan issues. The deployed selective policy saved 16.68 ms on DVC and lost 2.44 ms in total across the three donor switches. Excluding DVC, its mean was **−0.10 ms** over the other 25 issues. All five policies had zero next-token disagreements over 26 recorded-wait choices. Whole-output quality and live client latency require other measurements.

With equal waits, selective feedback saved **0.59 ms** per issue (−0.27 to +2.02 ms) and B cost **0.64 ms** versus A (−1.92 to 0.00 ms in savings). C versus B still lacks the two equal-wait-only routes. For the next independent study, keep ordinary prefix caching available and measure how often the veto finds expensive verification on cumulative prompts. Report donor selection separately so a rare successful veto cannot mask its cost. [All completed comparisons](../results/kv/openhands_loops/openhands-ablation-replay-results.json)

## Which part of the design beats fresh execution?

On the same 26 cropped eligible requests, the origin-only router saved **13.63 ms/request** over shortest-wait fresh (95% issue interval 9.12–18.03). It chose verified execution 18 times. Full-context metadata saved **12.56 ms** (7.27–17.51) with 20 verifications. Selective history saved **13.13 ms** (8.36–17.76) with 19 verifications. These are directly measured paired contrasts, each against fresh. Medians of paired route differences can differ from differences of separately aggregated medians.

As a retrospective diagnostic, apply the selective router's already sealed equal-wait choices to the actual modeled replay waits, holding donor availability fixed. It chooses the longer queue nine times. Giving the router the modeled waits changes those nine actions and saves 28.10 ms/request over that queue-blind variant (10.79–46.83). The informed router always picks a worker tied for shortest wait on this sample. This identifies the cost of ignoring waits on the frozen trace. Whether a learned worker choice improves on always taking a shortest queue still requires a matched test. The always-verify policy on the shortest queue, with the original parity for ties, lacks timings on six of 26 requests.

The proposed design forecasts accepted rows for each resident interior span, translates that forecast to expected verifier savings on the target hardware, and compares worker and execution mode before dispatch. History is an optional input. Published work provides precedents for hit-rate scheduling with selective recomputation, for context-conditioned chunk reuse, and for prefix-aware load balancing. Our candidate contribution is how a per-donor forecast enters the worker and mode decision. An external comparison should give all reuse-capable routers the same executor and compare against ordinary prefix execution on cumulative prompts. [KVShare](https://arxiv.org/html/2503.16525v2) · [Cache-Craft](https://arxiv.org/abs/2502.15734) · [Preble](https://arxiv.org/abs/2407.00023)

## Does choosing the mode beat always verifying on the same worker?

For each arrival, keep the worker chosen by selective history and force verified execution on that worker. When selective history itself chose verification, the two actions are identical. When it chose fresh, the paired saving is the time of forced verification minus fresh on that worker. This isolates the execution-mode decision at fixed placement. The contrast is retrospective and holds the cache and queues fixed.

On the 12 constructed rereads with equal queues, mode choice saved **7.49 ms/request** (95% issue-bootstrap interval 2.54–12.99), choosing fresh six times. On the eight recorded discovery issues at replay waits it saved **6.15 ms/request** (0.49–14.00), choosing fresh three times. In both cases both donors were timed on a single H100. [Constructed measurements](../results/kv/openhands_loops/measured.json) · [Discovery measurements](../results/kv/openhands_loops/natural-measured.json)

On the 26 held-out issues, 19 actions already use the same verified route. Of seven fresh choices, two have timings for the same worker's forced-verification alternative. Together those two fresh choices saved **20.25 ms**. Five forced routes lack timings, so the full mean remains unknown. A shortest-queue worker with an independent parity tie rule is a different comparator and lacks six timings. Ordinary prefix caching was modeled for coverage on the cumulative trace. A subsequent H100 pilot executed both continuations on a cumulative request. Its prespecified numerical control stopped the run before timing. [Cumulative-prefix pilot](KV_CUMULATIVE_PREFIX.md)

## Reproduction

From the study checkout with the existing private trace inputs and original measurement receipts available locally:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_history_ablation fit
"$py" -m analysis.kv_openhands_history_ablation lock
"$py" -m analysis.kv_openhands_history_ablation report
"$py" -m analysis.kv_openhands_missing_routes prepare
"$py" -m analysis.kv_openhands_missing_routes report
"$py" -m analysis.kv_openhands_fresh_comparators
"$py" -m unittest discover -s tests -q
```

## Engineering journal

1. The December 3 coding-agent report compared two complete routers with different lexical tie rules. I traced both to the same development fit. Several inputs in that fit depend on the previous request even when their names describe geometry. The origin-only arm must remove those inputs as well as the explicit prior-context similarity. I fixed the three arms, routing rule, missing-outcome treatment and secondary selective-policy comparison before generating new choices. [Protocol](../results/kv/openhands_loops/history-ablation-protocol.md)
2. All three fits used 79 development tasks and 158 donors. I reconstructed both earlier models and their calibrations from the original training data. The calibration frame contains 621 arrival observations covering 612 distinct cases, so I retained the original repetition weights. The three arms have 12, 21 and 23 inputs. Replacing the prior prompt or changing its result left the restricted inputs invariant where required. None of the 26 focal prompt hashes appeared in the development prompt bank or among the calibration targets.
3. Before joining focal timings, I sealed all 26 action sets. At recorded waits the first addition changed two choices and the second also changed two. The existing selective on/off pair changed four choices. The timing analysis keeps all unchanged requests in the denominator and distinguishes unavailable alternative timings from zero savings. [Sealed choices](../results/kv/openhands_loops/history-ablation-choices.json)
4. After sealing, I joined the archive and checked the changed actions by donor and issue. The missing DVC timing is for the opposite donor from the one in our previous positive result. A search across saved KV raw JSON receipts found none of the four missing route IDs for the combined replay and equal-wait panels. The row-error result is fully measured on the separate long-agent panel. The selective switches can be priced individually. We can resolve the remaining primary mean differences with the two listed replay routes. [Pricing and prediction results](../results/kv/openhands_loops/history-ablation-results.json)
5. A second run reproduced the sealed fit, choices and report. A separate calculation from the raw route times reproduced all 156 paired differences or missing flags. All 161 repository tests passed, including checks for prior-input leakage, queue-aware ties and unavailable timings.
6. For the H100 follow-up I selected exactly the two donor IDs absent at recorded waits. Their existing choices were frozen in commit `6bfa3ce`. Both routes fit in one allocation with a two-minute ceiling. I kept the previous receiver, model manifest, warmup, balanced timing order and dense next-token control so the added measurements can be compared with the archived routes. [Follow-up protocol](../results/kv/openhands_loops/openhands-ablation-replay-protocol.md)
7. Both verified routes lost to fresh in each of eight rounds. Joining them completed all recorded-wait comparisons without changing a previously priced action. A separate calculation reproduced all 156 per-issue differences or missing flags across both wait settings. Under equal waits two optional routes remain unpriced. All 161 tests passed, and regeneration of the earlier archive report preserved its sealed values.
