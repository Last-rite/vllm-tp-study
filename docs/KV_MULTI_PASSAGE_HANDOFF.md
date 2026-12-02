# A two-passage experiment that can change the routing decision

The natural trace supplied 24 new-session requests in which both replicas hold two usable passages. Each request has the same raw number of available passage tokens on each worker. All 48 chosen passage IDs are different across these requests. Those IDs appeared individually in earlier studies. We assigned 48 new support article titles, rendered every role consistently by component ID and excluded all overlapping focal IDs and sessions from policy fitting. This left 39 training articles. None of the 24 target trace prompts was an earlier evaluation target. Two were an earlier input in another role, and 28 of 144 distinct prior prompts appeared in an earlier input role. These are concentrated, recurrent public trace geometries with independent support content. [Trace overlap inventory](../results/kv/overnight_residency/multi-passage-cohort.json)

A single request must choose one replica for both passages. For each span, a model predicts the difference in repair rows between sending that request to A and sending it to B. Sum those two signed differences and dispatch to the cheaper replica. Equal sums use the combined origin-prefix suffix match. A comparison rule sees just the longer of the two passages. All other tokens are fresh in this controlled comparison. Each worker has its own causal donor and historical request for each span, and both spans use the same current target and final 32 anchor tokens. [Policy definition](../analysis/kv_multiple_policy.py)

At the stricter threshold the signed metadata model predicts opposite worker preferences on the two spans in **15/24** cases. Summing changes its choice on **6/24**; for row metadata, it changes **8/24**. The two aggregate metadata models disagree on **11/24**. These choices were locked before collecting historical or current verifier vectors for these prompts. They establish that composition can change the decision. The policy's actual repair savings on these inputs are pending. [Pre-dispatch choices and both thresholds](../results/kv/overnight_residency/multi-passage-metadata-lock.json)

## Reproduce the local stage

Run from the project checkout with its pilot environment and public source data available in the existing adjacent directories.

```bash
kv_python=../kv-e1-inputs/.pilot-env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$kv_python" -m analysis.kv_multiple_cohort
"$kv_python" -m analysis.kv_multiple_policy fit
"$kv_python" -m analysis.kv_multiple_metadata
"$kv_python" -m analysis.kv_multiple_policy smoke
"$kv_python" -m analysis.kv_multiple_policy history
```

Expect 24 requests, 48 spans, 39 training articles, 48 new support titles, and a local history payload with 48 span records. The synthetic functional check exercises 288 decisions, 288 selected-cost checks, 96 independent metadata checks and invariance to argument order on 48 request/threshold pairs. Only hashes and anonymized geometry are in Git. The generated tokens are under `../kv-overnight-residency-work/multi-passage/`. [Input checksums](../results/kv/overnight_residency/multi-passage-device-history-inputs.sha256) · [Functional validation](../results/kv/overnight_residency/multi-passage-functional.json)

## Collect real labels in two stages

Nano5 job 513894 is the older end-to-end queue trial. Collect its result first. A separate history/reveal experiment on this new cohort would use one H100 at a time and two jobs capped at three minutes each. The following are the order of operations for that later experiment, after authentication and the allocation decision.

1. Use `"$kv_python" -m analysis.kv_overnight_device submit history --layout multi-passage` and, after completion, `"$kv_python" -m analysis.kv_overnight_device collect history --layout multi-passage`. A successful collection writes the Slurm receipt and 96 genuine prior arrays under `results/kv/overnight_residency/`. Every prior array contains the row verifier score, MSE and L1.
2. Run `"$kv_python" -m analysis.kv_multiple_policy lock` and `"$kv_python" -m analysis.kv_multiple_policy reveal`. The first command checks the hardware receipt and seals every decision. The second binds the current-target job's input to that decision file's SHA-256.
3. Submit and collect that job using the corresponding `reveal --layout multi-passage` commands. Run `"$kv_python" -m analysis.kv_multiple_policy report`. The report sums disjoint realized repairs for the two spans, with one worker selection and one paired observation per request. It compares both metadata models, L1, and the largest-span controls. A row-count result can motivate full executor timing if quality and headroom justify it.

The history stage has been prepared locally. This handoff records no GPU submission or hardware result for the 24 requests. [Preregistered endpoints](../results/kv/overnight_residency/multi-passage-cohort-protocol.md)

The packed executor now accepts disjoint spans from different source prompts on the same worker. A local Qwen3 control compares its assembled K/V with an independently gathered full-shape reference row by row. Across 32 FP32 cases, including two and 31 upper layers, both worker directions, common and separate source prompts, and four mask patterns, every selected row, active query/MLP shape and three-token greedy output agreed. Maximum logit error was 2.38e−7. Reproduce this check with `"$kv_python" -m analysis.kv_multi_origin_control`. The model uses random small-width weights on the CPU. A full-model H100 correctness and timing validation is still required before a service-performance claim. [Tensor assembly and numerical results](../results/kv/overnight_residency/multi-origin-control-results.json)

The closest H100 control that can be run from the archive divides **one contiguous passage** into two halves with the same source context. Across the 17- and 96-article studies the halves favored different workers on 5/17 and 15/96 targets at the stricter threshold. Even perfect separate choices for each half would save only 0.41 and 0.26 repair rows over the best whole-passage worker. The 24 new inputs differ in that their two source contexts can vary independently on each worker. Check the size of the realized opposing advantages when labels arrive. [Single-origin reference](../results/kv/overnight_residency/within-passage-conflict-results.json)

### How common is the staged condition on a routed trace?

In the finite-service replay with the remaining-work queue, the preselected 24 request ordinals could acquire different cached origins and previous prompts on each worker. At 64K and 70% offered load, one of the 24 had both focal spans available at a queue tie; its donor histories differed from the frozen experiment. Zero reproduced its entire original donor state at a tie. Among all 34,987 arrivals, 95 had a tie and at least two eligible spans; 11 met the bounded model-input and equal-coverage criteria. The 25%-load counterpart had 84 bounded events, 78 with new sessions. Keeping distinct sessions and passage IDs within a new cohort gave 19 examples at 25%, five at 70% and one at 95%. The workload is promising for a conditional low-load test. The exact service law and cache routing matter when estimating its prevalence. Preserve the 24 as a static policy comparison; use a dynamically reconstructed cohort for a deployment claim. [Exact source-identity checks and candidate ordinals](../results/kv/overnight_residency/multi-passage-online-results.json)

An exact set-packing calculation raised the maximum mutually disjoint new-session sample to **23, six and one** at 25%, 70% and 95% modeled load. Excluding the 48 focal IDs of the staged cohort leaves five, one and zero. Requiring both focal IDs to be outside all 177 earlier single-passage IDs leaves zero at all three loads. These are limits on this trace and geometry filter. For a genuinely unseen-passage replication in this setting, reserve another trace period or dataset before model fitting. [Explicit rosters, exclusions and integer upper bounds](../results/kv/overnight_residency/online-roster-results.json)

The compact joint scorer is available in `harness/kv_multi_dispatch.py`. Reproduce its local parity and timing check with `"$kv_python" -m analysis.kv_multi_dispatch_cost`. Expect 576 matching decisions at numerical tolerance 0.001 rows. During the overnight run the history call took 2.36 ms median on one laptop CPU core, compared with 2.17 ms for matched row metadata and 1.00 ms for signed metadata. These numbers use borrowed numeric histories for cost measurement. Real decisions for the new cohort still require the history-only collection. [Observed CPU costs](../results/kv/overnight_residency/multi-dispatch-cost-results.json)
