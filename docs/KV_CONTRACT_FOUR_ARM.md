# Four frozen routing policies on ContractNLI

## Workload and comparison

All four policies saw the same 7,191 arrivals across 423 training contracts, in release order, using the public SCROLLS question-first prompts. Each contract has 17 review questions. Mean prefill service is the primary endpoint. The test holds the two idle workers' prefix lengths and donor availability fixed at each decision. Request order, native baseline draws, candidate spans, selectors, checkpoint, verifier, sampling rule and GPU budget were sealed before timing. The estimator was trained on earlier work. No ContractNLI examples were used to refit it. Dataset selection used this training split, so validation and test splits remain independent opportunities for replication. [Design](KV_CONTRACT_FOUR_ARM_PROTOCOL.md) · [Dataset discovery](KV_SCROLLS_INPUT_SCREEN.md)

| Version | Placement | Mode on the selected worker |
|---|---|---|
| A* | NVIDIA Dynamo 1.6.0 | Verify any eligible interior donor, otherwise use ordinary prefix prefill |
| A+ | Same Dynamo choice as A* | Frozen text estimator chooses ordinary prefill or verification |
| B | Jointly compare both workers and both modes | Same frozen text estimator as A+ |
| C | Same joint search as B | Add the frozen historical verification veto and donor tie rule |

The A* arm combines an upstream router with the project's worker and verifier. No claim is made about timings of the complete NVIDIA serving engine. The outcome covers matched-state prompt processing. It excludes request queueing, router CPU time, answer decoding and the longer-term effect of allowing each policy to evolve its own caches.

## Decision audit before paired timing

The local Dynamo selector made all 7,191 baseline placement decisions. Its tie draws differed from the discovery screen's deterministic placement on 839 arrivals. With the discovery tie rule substituted, the current code exactly reproduces all 3,416 previously reported 512-token switches and all 1,609 at 2,048, including their request IDs and chosen workers. Under the sealed native Dynamo draws, A+ and B selected different workers on 3,259 and 1,523 arrivals, respectively. This distinguishes tie sensitivity from a scheduler change. [Native draws](../results/kv/contract_four_arm/dynamo.json) · [Replay audit](../results/kv/contract_four_arm/audit.json)

The first GPU phase measured 178 distinct earlier verifier observations, the entire set that could affect the frozen decisions. Twelve sampled forced-fresh controls passed. Every observation refers to an earlier request on the same worker and donor generation. Some were used by multiple later requests. At 512, C changed 189 B decisions. The median previous failed fraction over these uses was 76.17%. At 2,048, C and B agreed everywhere. A diagnostic that falls back to ordinary prefill on every marginal decision with a qualified prior reproduces all of C's decisions at 512 on this dataset. This supports testing the effect of the veto, while attribution to the numerical value of the prior requires a workload on which the two rules disagree. [Earlier verifier measurements](../results/kv/contract_four_arm/past-raw.json) · [Chronological audit](../results/kv/contract_four_arm/audit.json)

The sealed timing panel contains 188 distinct requests drawn from 139 contracts. It oversamples disagreements. Each estimate weights its sampled requests by the total number of arrivals in that request's span and disagreement stratum. Both physical H100s run every selected path. Identical actions on the same request share a measurement. [Panel and stratum counts](../results/kv/contract_four_arm/service-panel.json)

## Paired H100 prefill results

| Version | 512-token candidate | 2,048-token candidate |
|---|---:|---:|
| A* — Dynamo with fixed eligible verification | 90.43 ms | 77.45 ms |
| A+ — Dynamo with worker-local mode selection | 90.22 ms | 77.45 ms |
| B — joint placement and mode selection | 89.71 ms | 75.35 ms |
| C — joint selection with historical feedback | **89.64 ms** | **75.35 ms** |

The entries are design-weighted means per incoming request for each span. Pair comparisons within a column use the same requests and physical cards. The two span settings used separately sampled timing panels. The timing sample contained 144 request/span pairs at 512 tokens and 44 at 2,048. The confidence intervals below cover request sampling in this fixed dataset. They do not cover generalization to unseen contracts, new hardware or production queues. [Weighted estimates and physical-card checks](../results/kv/contract_four_arm/results.json) · [Raw timing rounds](../results/kv/contract_four_arm/service-raw.json)

| Paired comparison | 512 tokens, ms saved per arrival [95% interval] | 2,048 tokens, ms saved per arrival [95% interval] |
|---|---:|---:|
| A* → A+, worker-local mode selection | 0.202 [0.174, 0.230] | 0, same actions |
| A+ → B, joint selection | 0.509 [0.186, 0.832] | 2.101 [0.428, 3.775] |
| B → C, historical veto or tie-break | 0.075 [0.065, 0.086] | 0, same actions |
| A* → C, complete policy | 0.786 [0.462, 1.110] | 2.101 [0.428, 3.775] |

**At 2,048 tokens the 2.71% saving comes from joint placement.** B and C made identical decisions, and A* and A+ made identical decisions. Moving to the other worker to verify when Dynamo's worker would have used ordinary prefill accounted for an estimated 1.86 ms of the 2.10 ms per arrival. This category contained 382 requests. All four sampled requests ran faster. The other 1,141 changes switched between workers that could both verify. Eleven of 16 sampled changes ran faster, contributing an estimated 0.24 ms per arrival. The four timed ordinary-to-verify switches make the magnitude of that mechanism especially uncertain. Interchanging logical worker-to-card assignments gave overall savings of 2.20 and 2.00 ms per arrival.

**At 512 tokens C saved 0.87% against A*.** Joint selection contributed 0.509 ms and the history rule 0.075 ms per arrival. History switched 189 of 7,191 requests from verification to ordinary prefill. C was faster on all 60 sampled switches. Weighting back to those 189 requests gives 2.87 ms saved per switched request. The same-split ordinary control was faster than C by 6.64 ms per arrival on average at 512 tokens. At 2,048 C saved 15.94 ms relative to ordinary on its chosen worker. The comparisons with A* and A+ are comparisons with reuse-capable baselines. The same-worker control addresses a different question about whether verification paid for its cost.

Both cards agreed on accepted row counts for every sampled verification path. The design-weighted first-token agreement between C and A* was 97.61% at 512 and 98.94% at 2,048. Full contract-classification accuracy was not measured. The two-card forced-fresh audit sampled earlier observations and checked every focal verified path on card zero. Twelve of twelve sampled historical checks passed. All 44 focal checks passed at 2,048. At 512, 200 of 201 passed. On the exceptional request, worker 1 had a 16-token cached prefix and worker 0 had zero. Removing the entire request and reweighting the remaining 7,190 requests gave 0.786 ms saved for C versus A* and 0.076 for C versus B. The primary estimates above retain the request. [Sensitivity analysis](../results/kv/contract_four_arm/control-sensitivity.json)

A supplementary control uses the same Dynamo worker and keeps ordinary prefix caching enabled on every request. At 512 tokens it averaged 85.95 ms against 89.64 ms for C. The point estimate for C was 3.69 ms slower, and the paired 95% sampling interval for time saved was −7.72 to +0.34 ms. At 2,048 the same control averaged 93.86 ms against 75.35 ms for C, an estimated 18.51 ms saved [11.56, 25.45]. Each comparison uses the same sampled requests within its span. The two ordinary-only mean estimates differ because the timing samples and weights differ. These numbers distinguish the incremental 2.71% routing result against a reuse-capable baseline from the larger gain against ordinary execution. [Ordinary-only paired control](../results/kv/contract_four_arm/ordinary-control.json)

## Numerical follow-up and cost

A separate one-H100 diagnostic replayed the exceptional 806-token prompt twice at each prefix length. With zero cached tokens, all KV tensors and all four sets of logits matched exactly. With 16 cached tokens, all KV tensors matched, but the first logits differed by up to 0.0625 on both repetitions. The subsequent three teacher-forced logit comparisons were exact. All 16 greedy-token comparisons agreed. This identifies a reproducible numerical difference in the forced-fresh control. It does not identify its kernel-level cause or establish equality of generated legal answers. [Raw diagnostic](../results/kv/contract_four_arm/control-raw.json) · [Summary](../results/kv/contract_four_arm/control-summary.json)

| Slurm job | H100s | Elapsed | Estimated SU |
|---|---:|---:|---:|
| 516169, historical observations | 2 | 46 s | 1.28 |
| 516171, paired service | 2 | 262 s | 7.28 |
| 516174, numerical follow-up | 1 | 25 s | 0.35 |
| **Total including follow-up** | | | **8.90** |

The previous shared-pool estimate was 52.50 SU. Subtracting the unrounded 8.90 SU gives about 43.60 SU remaining on the same accounting basis. [Historical accounting](../results/kv/contract_four_arm/past-cost.json) · [Service accounting](../results/kv/contract_four_arm/service-cost.json) · [Diagnostic accounting](../results/kv/contract_four_arm/control-cost.json)

## Reproduction

From the checkout root, the local analysis environment and the committed decision, sampling and device records suffice to regenerate the timing estimates. No GPU is needed to read or reanalyze the recorded run.

```bash
export PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_contract_report
"$py" -m analysis.kv_contract_controls summarize
```

For a fresh research replication in a separate checkout, run the stages of `analysis.kv_contract_four_arm` in order: `frame`, `native`, `features`, `past`, and, after collecting the historical observations, `service`. The GPU stages use `analysis.kv_contract_jobs submit past`, `collect past`, `submit service` and `collect service` with the existing offline Slurm environment. The sealed native draws allow an exact replay when upstream prefix ties occur. `analysis.kv_contract_audit` checks the source screen, history provenance and the presence-only decision control. [Experiment code](../analysis/kv_contract_four_arm.py) · [Service analysis](../analysis/kv_contract_report.py)
