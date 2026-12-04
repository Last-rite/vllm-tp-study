# ContractNLI held-out replication on two H100s

## Results

At a 2,048-token span, joint selection saved **2.60 ms per arrival (3.25%)** versus either Dynamo baseline. The estimate in discovery was 2.10 ms (2.71%). The 95% sampling interval within validation was **2.37 to 2.82 ms**. Resampling whole contracts gave **1.61 to 3.75 ms**. Swapping the physical cards gave 2.61 and 2.58 ms. C and B chose identical paths on every request at this span. The increment therefore comes from considering both workers and modes. [Validation results](../results/kv/contract_validation/results.json) · [Discovery results](KV_CONTRACT_FOUR_ARM.md)

| Version | 512-token prefill | 2,048-token prefill |
|---|---:|---:|
| A* · Dynamo with fixed eligible verification | 91.17 ms | 79.80 ms |
| A+ · Dynamo with worker-local mode selection | 91.09 ms | 79.80 ms |
| B · Joint worker and mode selection | 90.99 ms | 77.20 ms |
| C · Joint selection with verifier history | 90.94 ms | 77.20 ms |
| Ordinary prefill on Dynamo's selected worker | 91.13 ms | 95.60 ms |

Compare arms within the same column. Each span has a different timing sample. Both columns estimate the mean over the same 1,037 arrivals. The measurements cover prefill service on matched idle worker snapshots. They exclude queueing, dispatch time, decoding and policy-dependent cache evolution.

| 2,048-token change from A+ to B | Validation occurrences | Timed / won | Mean saving on that type | Contribution per incoming request |
|---|---:|---:|---:|---:|
| Ordinary prefill → verify on the other worker | 53 across 31 contracts | 30 / 30 | 47.94 ms | 2.45 ms |
| Verify → verify on the other worker | 181 across 32 contracts | 32 / 19 | 0.83 ms | 0.15 ms |

The 30 ordinary-to-verification timings spanned 20 contracts and supplied about **94%** of the weighted gain. The 32 donor-to-donor timings spanned 19. The comparison with ordinary-only Dynamo also favored C at 2,048, by 18.39 ms per arrival. The smaller 2.60 ms figure isolates the contribution relative to a reuse-capable baseline on this workload. [Timing strata](../results/kv/contract_validation/service-panel.json) · [Ordinary-only control](../results/kv/contract_validation/ordinary-control.json)

At 512, A+ avoided 22 verifications versus A* and saved 0.075 ms per arrival (95% contract interval 0.014 to 0.168 ms). The C veto helped on all 17 of its changed requests across six contracts, by 2.72 ms on average. Across all arrivals, that was 0.045 ms (contract interval 0.013 to 0.086). A simple rule that vetoed every marginal decision with an eligible prior reproduced all 1,037 C decisions. Joint selection at 512 saved an estimated 0.104 ms versus A+ (contract interval −0.381 to +0.498). The entire C policy saved an estimated 0.224 ms versus A* (contract interval −0.261 to +0.624). Those latter intervals include zero.

## Legal-label accuracy and numerical checks

| Span | A* | A+ | B | C | Ordinary on Dynamo's worker | C minus A*, percentage points [95% contract interval] |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 52.14% | 52.14% | 52.14% | 52.24% | 52.24% | +0.10 [0.00, +0.29] |
| 2,048 | 30.27% | 30.27% | 30.10% | 30.10% | 30.81% | −0.17 [−1.78, +1.46] |

The 2,048-token result is compatible with either a small improvement or a small accuracy loss. Six of 82 sampled predictions changed between A* and C. Two became correct, three became wrong and one changed between wrong answers. At 512, one of 49 predictions changed and became correct. Both cards produced the same classification on every sampled arm. Because the two timing panels have different requests and weights, their absolute accuracies have considerable sampling uncertainty. At 2,048 the 95% contract intervals for A* and C individually were approximately 16–47% and 16–46%, respectively. The validation majority class, entailment, accounts for 519/1,037 labels (50.05%). These data support the paired latency claim, with limited evidence about answer quality. An absolute-accuracy equivalence or deployment-quality claim would need a stronger answer protocol and a larger paired quality sample. [Gold-label analysis and contract intervals](../results/kv/contract_validation/validation-inference.json)

All **165/165** focal forced-fresh comparisons passed, as did both sampled historical checks. Both H100s agreed on the number of accepted KV rows for every measured verification path. The 512-token presence-only control again matched all numerical-history decisions. [Raw service evidence](../results/kv/contract_validation/service-raw.json) · [Historical observations](../results/kv/contract_validation/past-raw.json)

## Allocation

| Nano5 job | H100s | Allocated seconds | Estimated SU |
|---|---:|---:|---:|
| 516209, historical verifier outcomes | 2 | 32 | 0.89 |
| 516221, paired timing and legal labels | 2 | 271 | 7.53 |
| **Total** | | | **8.42 of 14.00** |

Using the previous shared-pool estimate, approximately **35.18 SU** remain. This is allocation-based accounting. [Historical receipt](../results/kv/contract_validation/past-cost.json) · [Paired-service receipt](../results/kv/contract_validation/service-cost.json)

## Design and decision audit

The validation split contains 1,037 requests, 17 hypotheses per contract and 61 contracts. All requests fit the existing context limit. The longest contained 6,418 tokens. We found zero shared contract IDs, request IDs or exact contract bodies with the discovery split. We used the released question-first prompts in release order, with empty initial caches. The official test split remained sealed. This holds out documents while retaining the benchmark's 17 recurring legal hypotheses. [Locked protocol](KV_CONTRACT_VALIDATION_PROTOCOL.md) · [Document overlap](../results/kv/contract_validation/document-overlap.json)

A* uses the actual Dynamo 1.6.0 placement and verifies any eligible interior match on that worker. A+ uses the same worker and can skip verification based on the fixed text estimator. B uses the estimator to compare both workers and both modes. C adds the existing verifier-history rule. All arms share ordinary prefix prefill, the Qwen3-8B checkpoint, the verifier and the same worker snapshots. Only earlier observations on the same worker and donor generation can influence C. The historical Slurm job supplied all 17 distinct required observations. All four choices were sealed before focal GPU timings. [Placement draws](../results/kv/contract_validation/dynamo.json) · [History audit](../results/kv/contract_validation/audit.json)

The earlier 2,048-token result was sensitive to four timed ordinary-to-verification switches. We drew these transitions separately from switches between two eligible verification workers. On validation the former occurred on 53 arrivals and the latter on 181. We drew 30 and 32 for paired timing and included 20 agreements. At 512 we sampled 49 request/span pairs, including all 17 B-versus-C changes. In total the panel covered 131 pairs, 129 unique requests and 48 contracts. We independently reconstructed every sampled ID from its hash. Predictions and timing use the same prefills. Only prompt tokens, frozen choices, verifier inputs and the common three-class readout were sent to the H100s. Gold labels were joined locally after collection. [Sealed sampling panel](../results/kv/contract_validation/service-panel.json)

The estimates weight each stratum by the number of validation arrivals it represents. The within-frame interval describes random sampling of requests. The separate descriptive contract interval resamples whole contracts 5,000 times. To account for unequal request sampling, each contract contributes its known counts per stratum times the estimated stratum mean, plus inverse-probability-weighted sample residuals. This linearized cluster interval assumes the observed contracts represent comparable agreements. The probabilities describe sampling uncertainty and exclude other workloads, queueing effects, and calibration of future deployments.

## Reproduction

To regenerate the metrics from the recorded job outputs, use the pinned local validation archive and the existing experiment environment. The label readout uses a common fixed continuation scored outside the timing interval, with three single-token choices. Its exact wording is in the protocol.

```bash
export KV_CONTRACT_SPLIT=validation PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_contract_report
"$py" -m analysis.kv_contract_validation_report
```
