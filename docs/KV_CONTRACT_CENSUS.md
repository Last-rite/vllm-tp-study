# Complete paired timing of changed placements on ContractNLI

Across 1,037 held-out contract-review requests, joint selection saved **2.62 ms of prefill per arrival** relative to choosing the mode after Dynamo selected the worker. Estimated mean prefill fell from **79.56 to 76.94 ms (3.29%)**. Every one of the 234 worker changes was timed on both H100s. The other 803 arrivals selected the same execution path. The 95% interval from resampling whole contracts was **1.70 to 3.66 ms saved**. The earlier partial panel estimated 2.60 ms. [Combined results](../results/kv/contract_census/results.json)

| Comparison | Mean prefill saved per arrival | 95% contract interval | Interpretation |
|---|---:|---:|---|
| Joint selection over Dynamo placement with local mode choice | 2.62 ms | 1.70 to 3.66 | Full incremental routing effect against a reuse-capable baseline |
| Donor-aware fallback over the same local baseline | 2.41 ms | 1.54 to 3.43 | Switch only when Dynamo's worker lacks a donor and the other worker has one |
| Joint selection over the donor-aware fallback | 0.21 ms | 0.13 to 0.29 | Additional value from choosing between two eligible donors |
| Joint selection over ordinary-only Dynamo | 18.44 ms | 10.80 to 27.08 | Combined effect of verified reuse and placement, estimated using the sampled agreements |

The fallback accounted for **92.1%** of the routing gain. Joint selection saved time in aggregate on each of the 32 contracts where it changed a route. The other 29 contracts had identical paths throughout. Dropping any one contract left the full-frame mean saving between **2.38 and 2.66 ms**. Reversing the physical card assignment gave **2.65 and 2.59 ms** saved. The incremental donor-ranking effect was positive on 30 contracts, negative on two, and zero on 29. History changed zero routes at this span.

![Mean prefill savings for the full workload and distribution of paired savings for all 234 changes.](figures/kv-contract-census.png)

The horizontal intervals in the left panel resample the 61 contracts. In the right panel, a positive saving means that joint selection completed prefill sooner. The two kinds of worker change have very different effect sizes.

| Change from local to joint selection | Earlier panel, wins / timed | New run, wins / timed | All wins / timed | Mean saved on a changed request |
|---|---:|---:|---:|---:|
| Ordinary prefill to verification on the other worker | 30 / 30 | 23 / 23 | **53 / 53** | **47.23 ms** |
| Verification on both workers, different donor | 19 / 32 | 100 / 149 | **119 / 181** | **1.18 ms** |

The newly measured ordinary-to-verification changes saved 46.30 ms each, compared with 47.94 ms in the original sample. New donor-to-donor changes saved 1.26 ms each, compared with 0.83 ms originally. Both types contributed positive savings in the new run. [Original raw measurements](../results/kv/contract_validation/service-raw.json) · [Extension raw measurements](../results/kv/contract_census/service-raw.json)

## Legal answers and numerical controls

Joint selection changed the constrained three-choice prediction on **28 requests** relative to A+. Ten became correct, twelve became wrong, and six moved between wrong options. Across all 1,037 requests, that is **two fewer correct answers, or −0.19 percentage points**, with a 95% contract interval of **−1.16 to +0.87 points**. The fallback made three answers correct and three wrong relative to A+, for zero net change. Ranking the donors produced the remaining two-answer difference. This measures one fixed classification readout. The interval admits both a quality cost and a gain across comparable contracts.

Across all 254 timed arrivals at this span, the cards agreed on every constrained prediction and on every accepted-row count. All **422/422** forced-fresh numerical comparisons passed. Only 20 agreement requests had their answers measured, so absolute classification accuracy remains an estimate. A+ scored 29.19% and B scored 29.00%, below the 50.05% validation majority-label rate. The exact paired answer change is much better determined than either absolute accuracy. The measured latency advantage supports a claim about prefill service on this workload. End-to-end legal QA performance requires a stronger readout. [Accuracy and controls](../results/kv/contract_census/results.json)

## Scope

The workload contains 1,037 released validation questions across 61 contracts, in release order. The comparison uses a 2,048-token candidate span and a snapshot of the same two idle workers for each request. Exact-prefix caching, the verifier, the Qwen3-8B model and the source prompt stay fixed across arms. At this span, the fixed-verification policy A* and local mode selector A+ agreed everywhere. Joint selection B and its history-enabled version C also agreed everywhere. The result therefore measures the contribution of placing requests using interior-donor information. [Original decisions and definitions](KV_CONTRACT_VALIDATION.md)

The donor-aware fallback starts with the native Dynamo 1.6.0 worker choice. It switches only when that worker has no eligible donor and the other one does. It attempts verification whenever its selected worker has a donor. This rule was proposed after the initial timing panel and frozen before measuring the remaining switches. It reproduced all 53 moves from ordinary prefill to verification. B additionally changed donors for 181 requests where both workers could verify. [Sealed extension protocol](KV_CONTRACT_CENSUS_PROTOCOL.md)

## Measurement and reproduction

The first run timed 30 of the 53 ordinary-to-verification changes and 32 of the 181 donor changes. The extension scores the remaining 23 and 149 respectively against the same three-choice legal answer readout. The receiver executes both alternatives on each card, warms up each action, times two repetitions, and excludes the answer readout from prefill timing. The paired per-request saving is the mean across cards of the difference between the action medians. The numerator for a routing comparison sums these savings over its changed requests. The denominator is 1,037, including 803 arrivals with identical execution. Each contract contributes 17 arrivals. The descriptive intervals resample whole contracts 5,000 times.

The 20 timed agreements from the original panel still represent the 803 agreements when estimating absolute latency, relative percentage improvement, absolute answer accuracy, and the comparison with ordinary-only prefill. Two H100 observations of an action represent one request. The estimates characterize service on matched snapshots, with queueing, transport, decoding and future policy-dependent cache contents outside the timer. [Original panel](../results/kv/contract_validation/service-panel.json) · [Extension manifest](../results/kv/contract_census/service-panel.json)

From the repository root, the following commands verify the frozen request roster and reproduce the estimates and figure from the recorded device outputs and local validation archive. The protocol and request roster were committed as `0e42644` before GPU timing.

```bash
export KV_CONTRACT_SPLIT=validation PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_contract_census prepare
"$py" -m analysis.kv_contract_census_report
```

Nano5 job `516437` completed in **531 seconds on two H100s**, for **14.75 SU of the 18 SU ceiling**. The 172 new requests all completed on both cards. All receiver and model-file checksums matched the original job. The previous shared-credit estimate implies roughly **13.9 SU remaining**, subject to other account activity. [Slurm receipt](../results/kv/contract_census/service-cost.json) · [Input checksums](../results/kv/contract_census/service-inputs.sha256)
