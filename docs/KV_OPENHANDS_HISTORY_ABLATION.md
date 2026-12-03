# Separating request-context history from verifier feedback

Verifier feedback reduced the mean absolute error in predicting failed rows by **13.76 rows per donor** on 146 repository-held-out tasks. Remembering the previous request's text and geometry alone increased mean error by **0.91 rows**. On the separate 26 coding-agent issues, each addition changed the route twice at replay waits. Two missing donor timings prevent a full-cohort latency estimate. This was a local analysis of saved H100 measurements and used **0 SU**.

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

## Routing on the 26 archived OpenHands issues

The original roster contains one eligible 4K cropped request per issue. Service came from one H100 and waits came from replay. An unchanged action contributes exactly zero to the paired comparison. Where a new policy picks a donor with no recorded timing, its paired saving is unknown. Every route with a next-token check agreed with dense execution. At replay waits the check covers all 26 choices for A and deployed selective history, and 25 choices apiece for B, C, and the matched selective control.

| Increment at recorded queue waits | Identical actions | Changed actions | What the saved H100 timings establish |
|---|---:|---|---|
| B over A | 24 | Two fresh → verify | Verifying on Conan issue 13788 cost 11.42 ms. The DVC issue 9395 worker-1 verification is unmeasured. |
| C over B | 24 | One fresh → verify, one verify → fresh | Both changed comparisons need a missing donor timing. One is Conan issue 12397, the other is DVC issue 9395. |
| Deployed selective feedback on vs. off | 22 | Three donor switches, one verify → fresh | The switches together cost 2.44 ms. The fresh veto must save more than 2.44 ms on DVC issue 9395 to produce a positive mean. |

The missing DVC measurement answers two different questions. Both original replay queues were equal on that issue. Let *x* be the milliseconds saved by verifying worker 1's donor versus fresh. Then B's total saving over A is *x* − 11.42 ms, and the deployed selective rule's total over its matched control is −*x* − 2.44 ms. Divide by 26 for their respective means. On this sample both comparisons cannot have a positive mean simultaneously. The published 16.28 ms DVC veto saving was relative to **worker 0's donor**. Substituting it for worker 1 would give the wrong answer.

With all waits set to zero, B versus A changed once, C versus B four times and deployed selective feedback eight times. The available timings still leave at least one changed route unmeasured in each comparison. These retrospective policies were evaluated on issues whose earlier aggregate results were known. Ordinary prefix caching on cumulative prompts and live two-worker client latency remain separate experiments. [Per-issue measurements, missing route IDs and sensitivity](../results/kv/openhands_loops/history-ablation-results.json)

## Smallest follow-up measurement

For the three replay-wait comparisons, only two additional verified routes are required. Measure worker 1's donor on `iterative__dvc-9395` and worker 0's donor on `conan-io__conan-12397`. Keep the original origin and target token hashes, dense control, warmup, eight interleaved timing repetitions and next-token check. The first route alone resolves B versus A and the deployed on/off comparison. Adding worker 1 on `conan-io__conan-12397` and worker 1 on `iterative__dvc-4066` also resolves the equal-wait sensitivity. These are measurements that complete this retrospective cohort. An independent prefix-aware evaluation still needs new issues and ordinary prefix execution.

## Reproduction

From the study checkout with the existing private trace inputs and original measurement receipts available locally:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_history_ablation fit
"$py" -m analysis.kv_openhands_history_ablation lock
"$py" -m analysis.kv_openhands_history_ablation report
"$py" -m unittest discover -s tests -q
```

## Engineering journal

1. The December 3 coding-agent report compared two complete routers with different lexical tie rules. I traced both to the same development fit. Several inputs in that fit depend on the previous request even when their names describe geometry. The origin-only arm must remove those inputs as well as the explicit prior-context similarity. I fixed the three arms, routing rule, missing-outcome treatment and secondary selective-policy comparison before generating new choices. [Protocol](../results/kv/openhands_loops/history-ablation-protocol.md)
2. All three fits used 79 development tasks and 158 donors. I reconstructed both earlier models and their calibrations from the original training data. The calibration frame contains 621 arrival observations covering 612 distinct cases, so I retained the original repetition weights. The three arms have 12, 21 and 23 inputs. Replacing the prior prompt or changing its result left the restricted inputs invariant where required. None of the 26 focal prompt hashes appeared in the development prompt bank or among the calibration targets.
3. Before joining focal timings, I sealed all 26 action sets. At recorded waits the first addition changed two choices and the second also changed two. The existing selective on/off pair changed four choices. The timing analysis keeps all unchanged requests in the denominator and distinguishes unavailable alternative timings from zero savings. [Sealed choices](../results/kv/openhands_loops/history-ablation-choices.json)
4. After sealing, I joined the archive and checked the changed actions by donor and issue. The missing DVC timing is for the opposite donor from the one in our previous positive result. A search across saved KV raw JSON receipts found none of the four missing route IDs for the combined replay and equal-wait panels. The row-error result is fully measured on the separate long-agent panel. The selective switches can be priced individually. We can resolve the remaining primary mean differences with the two listed replay routes. [Pricing and prediction results](../results/kv/openhands_loops/history-ablation-results.json)
5. A second run reproduced the sealed fit, choices and report. A separate calculation from the raw route times reproduced all 156 paired differences or missing flags. All 161 repository tests passed, including checks for prior-input leakage, queue-aware ties and unavailable timings.
6. For the H100 follow-up I selected exactly the two donor IDs absent at recorded waits. Their existing choices were frozen in commit `6bfa3ce`. Both routes fit in one allocation with a two-minute ceiling. I kept the previous receiver, model manifest, warmup, balanced timing order and dense next-token control so the added measurements can be compared with the archived routes. [Follow-up protocol](../results/kv/openhands_loops/openhands-ablation-replay-protocol.md)
