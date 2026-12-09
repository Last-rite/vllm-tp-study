# Donor-Aware Dispatch rebuttal evidence

This memo uses the two-page review digest and the submitted, anonymous *Donor-Aware Dispatch* PDF. “Local” means Dynamo's selected replica with the same local reuse estimator and executor. Positive milliseconds below mean less prefill time for Joint than for the named comparator. All new computations used local CPU replay or previously collected GPU timings.

## How much of the workload benefits? · ZSxk, DrPw, eGaQ

The original two-replica replay covers **41,148 admitted turns, 213,899,113 prompt tokens, and 180,680,832 usable exact-prefix tokens on the native route**. The token-weighted prefix hit rate is **84.47%**. **37,152 turns (90.29%)** hit at least one 16-token prefix block. A turn averaged 5,198 prompt tokens and 4,391 matched tokens. This denominator includes every admitted request, including the ones on which the policies agree. The reconstructed prefixes, donor flags and identities of eligible arrivals agree with the archived decisions. We also reproduced 310 eligible anywhere, 196 eligible remotely, 147 Joint placement changes and 144 Guard placement changes.

For the repeated-attempt question, we joined the H100 panel to *every* admitted turn's recorded attempt count. Both columns below use the whole subgroup in the denominator.

| Recorded attempts per issue | Admitted turns | Turns with donors | Joint changes per 1,000 turns | Estimated GPU prefill saved per admitted turn vs Local |
|---|---:|---:|---:|---:|
| 1 | 5,351 | 0 | 0 | 0 ms |
| 2 | 26,831 | 139 | 2.98 | 0.194 ms [0.157, 0.232] |
| 8–10 | 8,966 | 171 | 7.47 | 0.539 ms [0.445, 0.634] |

Figure caption for the [two-panel plot](attempts_and_savings.pdf). Left shows a census of placements. Right shows subgroup estimates from the prespecified hash sample of sole-donor moves, plus the census of six switches between donors. We measured 14 of 80 sole-donor moves in the two-attempt group and 10 of 61 in the 8–10 group. Bars are approximate 95% finite-population sampling intervals conditional on those sample counts and this trace. They omit uncertainty across future workloads. At most two sibling attempts ran concurrently in the primary replay. Issues with more recorded attempts can differ in other ways. Report this as a retrospective subgroup association. The 0.244 ms paper-wide estimate retains the original 141/24 sampling weight. The subgroup estimates use the known population and sample size *within each subgroup*. [Source sampling protocol](../docs/KV_FINAL_GPU_EXPERIMENT_SPLIT.md) · [Subgroup calculations](paired_evidence.json)

**Why the headline is small.** On 24 sampled moves to a sole donor, 23 saved time, averaging 71.27 ms against Local. On 23 protected stays, 22 saved time, averaging 116.19 ms **against Fallback**, which would have moved. Local also stayed on these turns. The primary all-turn estimate versus Local was +0.244 ms [0.212, 0.275]. The six two-donor switches cost 4.78 ms each on average. QuALITY's −0.927 ms per arrival is a real workload reversal. The median span covered 29% of sampled QuALITY prompts versus 69% on contracts. These numbers support pricing the work forfeited on a move and reporting the frequency of beneficial moves. [Archived paired service and leave-one-repository-out estimates](../results/kv/openhands_final/timing.json)

**What percentage of baseline prefill is 0.244 ms?** The archive estimates the numerator because the difference is zero whenever the two actions agree. The mean absolute Local service time over all admissions still needs a representative timing sample. The absolute ordinary-time fit has a −39.41 ms intercept and returns a negative absolute estimate on 29,112/41,148 native prefix snapshots (70.75%). Its intercept cancels when computing replica differences. Clipping those estimates would silently introduce another estimator. The reviewer's 0.4% corresponds to a roughly 61 ms denominator. Treat that percentage as unverified.

I froze a [192-turn baseline timing panel](baseline_timing_panel.json) covering 17 nonempty strata defined by prompt length, prefix fraction and Local's actual ordinary/verify decision. Select up to 12 lowest salted hashes per stratum before collecting timing. The frame contains 41,002 ordinary decisions and 146 verified decisions. Reconstruct the native snapshots including actual donor origin for verified cases. Use the paper's H100 model, precision, timing boundaries and warm-up. Compute mean Local service as the sum of each stratum mean multiplied by its population share. Report the percentage as 100 times the unrounded 0.243507 ms divided by that mean. Propagate sampling uncertainty from both estimates. This sample targets a mean. It cannot identify client p99. [Replay and panel builder](replay_evidence.py)

## Capacity, donor definitions and Figure 1 · eGaQ, DrPw

Each GPU in the primary CPU replay had separate 32,768-token prefix and interior budgets. This gave the interior directory 16 complete 2,048-token entries. It is a controlled capacity, not an estimate of the physical limit. At 147,456 bytes per Qwen3-8B BF16 KV token, each pool corresponds to 4.5 GiB before overhead. The separate vLLM deployment study reported approximately 392K tokens per replica. Our enlarged setting models 384,000 token slots per worker in total. The engines and physical allocation overheads differ.

We varied each budget independently, retaining admission, timing of completed writes, source worker and issue interleaving. For each capacity we reconstructed every prefix and donor.

| Prefix / interior budget per replica (tokens) | Native prefix token hit | Turns with an eligible donor anywhere | Turns with donors on both replicas | Original Fig. 1 turns with identical prefix lengths and eligible donor origins on both workers |
|---|---:|---:|---:|---:|
| 32,768 / 32,768 | 84.470% | 310 | 32 | 47/47 |
| 32,768 / 192,000 | 84.470% | 310 | 32 | 47/47 |
| 192,000 / 32,768 | 84.485% | 309 | 32 | 43/47 |
| 192,000 / 192,000 | 84.485% | 309 | 32 | 43/47 |

Increasing the interior budget alone had no effect on these opportunity counts. Increasing the prefix budget let exact-prefix reuse cover more tokens. This result describes four-issue replay groups whose caches start empty. Sustained mixed-tenant traffic could have a different working set. Four of the original 47 Figure 1 comparisons changed inputs at the larger prefix setting. To update the **0.244 ms**, rescore the full set of decisions, identify changed routes/origins/prefixes, and remeasure affected timing strata. Comparing 309 against 310 cannot recover a service time. [CPU counters](cache_sensitivity.json)

**Where a donor starts and when it is evicted.** For OpenHands the renderer uses the first token starting inside the latest tool response. It requires the complete 2,048-token candidate plus a 32-token tail to fit in that response. The replay looks up matching content within the issue, requires a different preceding context and excludes candidates that overlap the worker's usable prefix. Exact prefixes use 16-token chained blocks. Completed writes refresh block recency, and eviction removes the least recent blocks, with deeper blocks evicted first among blocks from the same completion. The per-worker interior store evicts the least recently used donor entry upon overflow. Writes and successful touches become visible at completion. Repeating the same text under the same preceding context cannot create an eligible cross-context donor by itself. [Renderer](../analysis/kv_scale_render.py) · [Prefix cache](../analysis/kv_cache_residency.py) · [Donor store](../analysis/kv_openhands_replay.py)

**Variable-length donors.** Use the original tool message and tokenizer offsets to locate the true start and end independently for 512, 1,024, 2,048 and 4,096 tokens. Stored primary start positions are censored by the 2,080-token requirement. Holding total interior tokens fixed changes the number of slots with span length, so include a fixed-slot control. Produce two views: all turns eligible at each length for workload prevalence, then the intersection of turns eligible at all tested lengths for a within-request comparison. Plot paired move-minus-stay service against forfeited prefix tokens divided by donor length. Include a bin on both sides of one and report the number of observations. A shorter-span ablation on other workloads already exists. It cannot establish where the OpenHands crossover lies.

## How does the opportunity scale to more replicas? · ZSxk, eGaQ

I reconstructed the neutral closed-loop workload generator from the original trajectories. At two replicas it matched the original source worker, arrival, completion and ordering of **all 114,461 events** before admission and exclusions. At four and eight replicas the same per-stream dependencies, think times, least-outstanding-request writer and simulated service quantum produce new completion clocks. Only completed writes enter a cache. All settings admit the same 41,148 turns with the same prompt tokens. Candidate decisions are evaluated against a common history within each setting. No GPU timing model enters these results.

For comparable routing rates across replica counts, take the uniform average over tied longest-prefix workers. For each possible native worker, count whether any other worker holds an eligible donor. For Guard, stay if the native worker has a donor, else choose the eligible remote worker that sacrifices the least prefix and apply the published length rule. Two-replica rates using actual archived ties were 196 remote turns (0.476%) and 144 Guard moves (0.350%). The comparable tie-averaged values at two replicas are 193 and 141, respectively.

| Replicas | Tokens in each of the two pools per worker | Eligible anywhere (turns) | Remote donor (% of turns) | Guard changes worker (% of turns) | Native exact-prefix token hit |
|---|---:|---:|---:|---:|---:|
| 2 | 32,768 | 310 | 0.469% | 0.343% | 84.47% |
| 4 | 32,768 | 314 | 0.638% | 0.499% | 84.50% |
| 8 | 32,768 | 332 | 0.724% | 0.569% | 84.48% |
| 4 | 16,384 | 316 | 0.641% | 0.495% | 84.48% |
| 8 | 8,192 | 332 | 0.728% | 0.566% | 76.86% |

The last two rows preserve the two-replica cluster-wide capacity. More replicas made existing donors more likely to be remote while changing total eligibility relatively little. At eight replicas with fixed total cache, exact-prefix hits also fell to 76.86%. A higher opportunity count cannot establish a lower service time. We have neither live queue measurements nor measured Joint speedup on four/eight H100s. The offered workload groups just four issues with at most two concurrent streams per issue. This evaluation estimates opportunity in that setting.

A second run raised available streams per issue from two to four, holding per-worker capacity fixed. At 2/4/8 replicas, eligible-anywhere counts were then 276/285/310, versus 310/314/332 at two streams. More recorded attempts in a real issue and more simultaneous streams are different interventions. Wider concurrency can let a sibling arrive before its donor completes. The counts show that opportunity did not increase monotonically with fan-out on this clock. [All ten settings](replica_sensitivity.json) · [Neutral clock and replay](replica_replay.py)

## The guard and the learned fits on other traces · DrPw

I applied the published OpenHands guard unchanged to the archived **2,048-token** ContractNLI and QuALITY decisions. When native has a donor the guard uses it. Otherwise it follows a remote donor only if the sacrificed prefix is shorter than the donor. All differences from Joint on these two datasets were *between two verified donors*. Every required action had archived GPU support in the census or sampled strata.

| Workload | Arrivals | Guard–Joint disagreements | Timed | Estimated Joint saving vs Guard per admitted request |
|---|---:|---:|---:|---:|
| ContractNLI | 1,037 | 181 | 181 | +0.207 ms |
| QuALITY | 2,086 | 842 | 24 | +0.0015 ms |

The ContractNLI result measures ranking across two resident donors. The QuALITY estimate divides a 23-turn sample representing 841 equal-prefix choices and one other timed choice by the full arrival count, with the original stratum weights. It gives little evidence for a ranking advantage. Both policies made the same sole-donor decisions on these workloads, so neither comparison validates the **prefix-loss threshold** in the near-threshold regime. Both datasets had already been studied. Present this as a frozen-rule cross-workload reanalysis. [Reproducible comparison](document_guard.py) · [Results by stratum](document_guard.json)

The 16 development cases for each timing fit are separate from the primary evaluation. The later OpenHands panel excluded prior timing IDs. Table 5 reports Joint versus Local at +0.239 and +0.231 ms per common admitted turn at the two context caps and +0.060 ms on newly admitted turns. Use the submitted table's adjusted denominator (33,003 after 43 previously timed IDs are removed). Guard and Joint rarely chose different actions in that panel. It is evidence of a transfer of the **Joint–Local** comparison, with little power to rank Guard and Joint. [Adjusted denominator and weighting](https://github.com/Last-ri../blob/09392de/paper/README.md) · [Timing archive](https://github.com/Last-ri../tree/7330346/results/kv/openhands_long)

For a stronger test, freeze all coefficients, the guard and its tie rule. Screen a new issue-disjoint corpus of real sibling attempts before opening timing labels. Sample on observable geometry, including the sparsely covered band of 0.2–0.8 donor lengths forfeited and the neighborhood of one. On the same snapshot time native ordinary, donor ordinary and donor verified. These identify both the measured opportunity cost and local reuse saving. Report sign accuracy, MAE for each term, and actual excess service relative to the fastest measured action. Separately report the prevalence-weighted Guard–Joint effect. Oversampling near the threshold improves resolution there but requires reweighting for an all-traffic claim.

## Busy donors and client tail latency · ZSxk, Uuus, eGaQ, DrPw

Let Q(w) be estimated time until a newly dispatched request can start work on worker w, using only state visible at arrival. Compare Q(w)+O(w) for ordinary and Q(w)+O(w)−g(w) for verified service. Equivalently use d_load(w)=Q(w)+O(w)−min_v[Q(v)+O(v)]. Dispatch should reserve predicted work immediately and reconcile it at completion, so successive arrivals do not all see the same idle donor. This is a proposed extension. The published policy measured idle-snapshot service.

A retrospective sensitivity uses measured service on the prespecified 24 moves to a sole donor. If the remote GPU starts 0, 25, 50, 75 or 100 ms later than native, the move still beats staying on **23, 23, 21, 13 and 2 of 24** respectively. This holds service fixed and changes only extra wait. Shared queueing, batching and future cache state require an online run. [Counterfactual arithmetic](paired_evidence.json)

The team previously reported an inconclusive near-capacity live ContractNLI run at 16 requests/s. An older three-seed Poisson experiment measured a different history policy. Its client p95 worsened even when mean service improved. Separate these from any new Joint result. For a live rebuttal run, compare Local, the submitted Joint, and queue-aware Joint under identical arrival timestamps, snapshots at start, engine, batching, verifier and warm-up. Calibrate saturation first and use open-loop Poisson at approximately 50%, 75% and 90% of baseline capacity. Use multiple paired arrival seeds, counterbalance arm order, reset between arms, and let each policy evolve its own cache during measurement. Record arrival, dispatch, worker start, first token, verification choice and worker identity. Report median/p95/p99 client TTFT, wait and service separately, throughput, unfinished requests at the deadline, peak load imbalance and uncertainty across paired runs. Aim for at least 10,000 measured requests per policy/load for roughly 100 observations in the upper 1%; with a smaller pilot, show tail event counts and avoid a precise p99 claim. [Earlier pilot protocol](../results/kv/overnight_residency/live-pilot-protocol.md)

## Two GPUs, transfer and prior work · eGaQ, DrPw

**TP=2 with verified reuse already ran.** On two H100s with Qwen3-8B BF16, the archived executor ran 24 passage episodes, six at each length, three timed repeats after warm-up. The verifier reduces the per-head scores across ranks to agree on the active rows. The timing table reports medians. The last column is the median of paired episode-level savings, which can differ from the ratio of column medians.

| Donor tokens | TP=2 dense | TP=2 verified | Paired saving vs TP=2 dense |
|---:|---:|---:|---:|
| 512 | 25.42 ms | 27.99 ms | −9.7% |
| 1,024 | 34.28 ms | 28.63 ms | +16.5% |
| 2,048 | 58.75 ms | 31.23 ms | +46.3% |
| 4,096 | 119.78 ms | 37.93 ms | +68.3% |

Both ranks chose the same rows. This answers whether selective execution pays on a sharded model; an end-to-end TP-versus-two-replicas result on OpenHands would require the same request stream, physical GPUs, memory policy, and output controls under both deployments. [Pinned per-length table](https://github.com/Last-ri../blob/685944f/results/analysis/kv_tp2/by_length.csv) · [Correctness and timing summary](https://github.com/Last-ri../blob/685944f/results/analysis/kv_tp2/summary.json)

**Fifth action.** Existing two-H100 transfer data include up to 396 GB/s direct NVLink and an approximately 0.7 ms estimate for packed reusable rows of a 1,000-token passage. This is a transport benchmark. A full BF16 2,048-token donor across all 36 layers is 288 MiB before metadata. How much must move depends on whether verification occurs at source or destination. Do not use the currently accepted-row mask for free before dispatch. Implement native-prefix ordinary, donor-resident verified, and native-prefix plus transferred donor on common snapshots. Include packing, synchronization, transfer, reassembly, verification and output validation inside the measured action. Test protected stays, profitable moves and the cutoff neighborhood, counterbalance card orientation and separate unloaded from contended NVLink. Time same-worker ordinary on both replicas to isolate the known receiver effect. This answers whether the fifth action wins and provides parameters for a transfer-aware policy. [Measured transfers](https://github.com/Last-ri../blob/685944f/results/raw/kvxfer_h100_20261129-213304.csv)

**Nebula.** It already prices queueing, compute and transfers, tracks position-independent segments, and supports parallel prefill. Our narrower contribution is pricing a competing exact prefix against the service saved by **verified** reuse on a resident replica and attributing the difference with same-replica controls. The transfer experiment tests one mechanism. To claim a system comparison, run upstream Nebula with its supported adapters and document the enabled features, model, requests, effective cache bytes, hardware, load and output semantics. Where methods cannot share a verifier, report acceptance/quality and separate policy effects from executor or engine differences. Published Nebula percentages on another workload cannot be subtracted from ours. [Nebula paper](https://arxiv.org/abs/2611.09474) · [Official implementation](https://github.com/redai-studio/Nebula)

**Qwen3-1.7B.** Table 1 measures prefix caching and TTFT for that model. The companion serving simulation uses an assumed reuse cost. Neither measures that model's verified acceptance, move crossover or Guard–Joint gap. Start with the same independent episode IDs and donor geometry on both models, log tokenizer differences, define the probe layer and acceptance criterion, and verify forced-fresh logits against the corresponding dense path. Separate the frozen 8B estimator transferred to 1.7B from a 1.7B model recalibrated on distinct development issues. Report accepted fraction, relative output quality, measured move savings by prefix loss/span, and Guard–Joint service with an interval. A lack of disagreements is a result about coverage, not a precise tie. [Deployment simulation assumptions](https://github.com/Last-ri../blob/685944f/docs/KV_SERVING_SIM.md)

**Formatting · Uuus.** The submitted PDF has 11 pages, with references beginning on page 10, anonymous authors and Letter paper. The reviewer does not identify a specific violation. Two embedded Type 3 fonts are present (reported on pages 2–9). Verify figure and caption sizes against the actual course template and replace Type 3 glyphs where practical. An unspecified formatting comment does not establish that these fonts were the reviewer's concern.

## Recommended spend and order

1. **Measure the 192 frozen baseline turns first.** This answers a direct reviewer question about the meaning of 0.244 ms, and uses the existing receiver and a single H100. Rebuild and qualify snapshots on CPU first. Reuse the original dual-card conventions on a verification subset to check device sensitivity. Include the 41,002 ordinary baseline turns through sampling weights even though they dominate agreements.
2. **Collect one genuinely independent test of the guard on sibling attempts.** Keep natural issue groups, publish their denominators, and oversample the ambiguous prefix-loss region before timing. Use the same pairs to test span length and the changed 384K-cache cases wherever the input is identical. Add the transfer action on a prespecified subset if the receiver can validate it. Each goal has a distinct estimand and comparator.
3. **If enough GPU time remains, run the paired load crossover.** This is the clearest new systems evidence and the most expensive of the three. A pilot can demonstrate correct queue accounting. A p99 claim needs adequate run-level replication and tail samples. If resources permit only one short GPU job, prioritize the denominator. If resources permit one substantial deployment study, prioritize the load crossover.
4. **Then consider model and system breadth.** Repeat the clean action panel at 1.7B if the smaller-model claim is important. A true upstream Nebula comparison needs substantially more integration and should stand on its own. Use the existing TP=2 and transfer measurements immediately. No new Nano5 allocation was used for this memo.

## Reproduce the CPU results

The handoff includes the neutral arrival clock, prefix-block identities, issue/attempt order and document donor masks. Run the four CPU analyses from a clean checkout using the [teammate instructions](README.md). The replay checks all primary eligible IDs against the archived decisions and reproduces 147 Joint moves and 144 Guard moves. The E1 preparation step reconstructs the sampled prompts and verified donor origins from pinned public sources.
