# When routing to a cached document span pays off

On held-out QuALITY questions, choosing the worker and prefill mode jointly **added 0.93 ms per incoming request (0.43%)** relative to choosing the mode on Dynamo’s selected worker. The descriptive 95% article-bootstrap interval for that added time was **0.25 to 1.68 ms**. On held-out ContractNLI the identical comparison **saved 2.60 ms (3.25%)**, with a 95% contract interval of **1.61 to 3.75 ms saved**. Both measurements used a 2,048-token candidate span and the same frozen policies. The contrast identifies a limit to the placement result we observed on contracts. [QuALITY inference](../results/kv/quality_validation/validation-inference.json) · [ContractNLI replication](KV_CONTRACT_VALIDATION.md)

## The four policies on QuALITY

| Policy | Worker and mode rule | Verifications among 2,086 arrivals | Mean prefill per arrival | Four-choice accuracy |
|---|---|---:|---:|---:|
| A* | Dynamo chooses the worker. Verify whenever that worker has an eligible donor. | 1,782 | 218.12 ms | 46.52% |
| A+ | Same worker. Its text-based cost estimate selects ordinary prefill or verification. | 1,782 | 218.12 ms | 46.52% |
| B | The text-based estimate compares prefill modes on both workers. | 1,900 | 219.05 ms | 48.62% |
| C | B with the frozen rule for consulting earlier verifier outcomes. | 1,900 | 219.05 ms | 48.62% |
| Ordinary-only control | Dynamo chooses the worker. Use ordinary prefill with exact-prefix caching. | 0 | 203.99 ms | 48.27% |

A* and A+ picked identical actions throughout. The history rule had zero eligible decisions to change, so B and C also coincided. Ordinary-only prefill was fastest, saving 15.06 ms against C. Swapping the two physical cards assigned to the logical workers gave the same direction for the primary placement comparison, with B slower by 0.72 and 1.13 ms. A* and A+ combine the native Dynamo placement decision with our common executor. Ordinary-only is a separate control for the value of approximate reuse itself. [Decision audit](../results/kv/quality_validation/audit.json) · [Timing](../results/kv/quality_validation/results.json) · [Ordinary-only control](../results/kv/quality_validation/ordinary-control.json)

## Which worker changes mattered?

Each row below isolates one kind of A+ to B action change. The per-arrival column multiplies its mean saving by how often it occurred across the entire workload. Positive values mean B ran faster. A win counts a timed request whose paired two-card mean favored B.

| Dataset and change | Occurrences / arrivals | Timed | B faster | Mean saved per switch | Saved per arrival |
|---|---:|---:|---:|---:|---:|
| ContractNLI · ordinary → verification | 53 / 1,037 | 30 | 30 | +47.94 ms | +2.450 ms |
| QuALITY · ordinary → verification | 118 / 2,086 | 16 | 3 | −16.42 ms | −0.929 ms |
| ContractNLI · verification → verification | 181 / 1,037 | 32 | 19 | +0.83 ms | +0.145 ms |
| QuALITY · verification → verification | 842 / 2,086 | 24 | 11 | +0.004 ms | +0.002 ms |

![Mean prefill savings per incoming request for the two types of worker change, with 95% document-bootstrap intervals.](figures/kv-heldout-donor-placement.png)

Moving to a worker where verification became possible happened at similar rates, 5.1% on ContractNLI and 5.7% on QuALITY. **What flipped was the cost of exercising that opportunity.** On QuALITY those 118 changes accounted for essentially the entire slowdown. All 118 preserved the same exact-prefix length. Of the 842 switches between two verification workers, 841 preserved it and one gave up prefix tokens. The latter was included with its actual population weight. [Cross-workload decomposition](../results/kv/quality_validation/cross-workload-mechanism.json) · [Timing panel](../results/kv/quality_validation/service-panel.json)

The sampled ordinary-to-verification switches suggest a mechanism. Median prompt length was 2,965 tokens on contracts and 6,982 on QuALITY. The same 2,048-token span covered 69% and 29% of those prompts, respectively. The verifier actually accepted more rows on QuALITY (median 1,705 versus 1,563), but those rows covered only 24% of the typical prompt versus 50% on contracts. The median suffix after the span grew from 894 to 4,840 tokens. These are medians calculated separately on each timing sample. The verifier constructs a causal mask across the remaining sequence and packs upper-layer work for the reusable rows. The measurements make span coverage and suffix cost plausible explanations. The two datasets also differ in content, and this experiment did not vary length independently. [Switch geometry](../results/kv/quality_validation/switch-geometry.json) · [Packed prefill implementation](../harness/kv_packed_prefill.py)

When both workers could verify on QuALITY, B selected a donor with more accepted rows in 10 of 24 measured switches. Seven of those ten ran faster, saving 1.14 ms on average. On the other 14 it selected fewer accepted rows, won four times, and cost 0.58 ms on average. Both H100s agreed on the row counts. These subgroup means describe the sample. The population-weighted contribution of all 842 switches was +0.002 ms per arrival, with a 95% article interval from −0.43 to +0.41 ms. Frequent opportunities to switch donors did little for this frozen policy on QuALITY. [Per-switch observations](../results/kv/quality_validation/cross-workload-mechanism.json)

## Accuracy, scope and uncertainty

All 2,086 validation questions from 115 articles fit the existing context limit. There were zero shared article IDs, normalized article texts or question IDs with the 2,523 discovery questions. Inputs were complete released prompts, in published order. The median prompt length across all arrivals was 6,758 tokens. We recorded a native Dynamo placement draw for each arrival and sealed the four decisions before any focal GPU timing. The sample contained 52 distinct questions from 40 articles. It included 12 agreements, 16 ordinary-to-verification switches and 24 switches between verification workers. Labels were joined locally after the H100 runs. We independently reconstructed every timed ID from the frozen sampling rule. [Dataset](https://aclanthology.org/2022.naacl-main.391/) · [Overlap audit](../results/kv/quality_validation/document-overlap.json) · [Sealed protocol](KV_QUALITY_VALIDATION_PROTOCOL.md)

Accuracy used the original four answer options and a fixed next-letter readout, excluded from timing. On the paired sample, three A+ predictions changed under B. Two moved to the correct option and one changed between wrong options. After weighting by the actual frequency of each stratum, the difference was **+2.11 percentage points**, with a 95% article interval of **−0.35 to +6.39 points**. The accuracy effect remains uncertain. Both cards agreed on all sampled predictions, and all 73 forced-fresh numerical checks passed. [Paired label analysis](../results/kv/quality_validation/validation-inference.json) · [Raw measurements](../results/kv/quality_validation/service-raw.json)

Each selected action had one warmup and two timed repetitions on each card. All arms saw identical worker snapshots, shared exact-prefix prefill and the same verifier. Estimates weight each sampling stratum by its frequency among all arrivals. The primary 95% request-sampling interval was 0.22 to 1.64 ms added. The separate article interval resampled complete articles 5,000 times with calibrated within-stratum residuals. Both intervals condition on the frozen placement draws. Service timing excludes queueing, dispatch, decoding, and feedback of today’s placement into tomorrow’s cache contents. The paper can report two held-out workloads with opposite placement effects. This comparison gives no evidence of an incremental history gain at this span.

## Reproduction and allocation

The pre-timing seal is commit `3871721`. From the repository root, these commands reproduce the inference and figure locally from the recorded H100 outputs and pinned local release.

```bash
export KV_CONTRACT_SPLIT=quality_validation PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_contract_audit
"$py" -m analysis.kv_contract_report
"$py" -m analysis.kv_contract_validation_report
"$py" -m analysis.kv_quality_mechanism
```

Slurm job `516318` completed in 236 allocated seconds on two H100 80 GB GPUs. That is **6.56 SU** at 50 SU per GPU-hour, within the 12 SU ceiling. The history phase consumed zero SU because the frozen rule requested zero historical measurements. The previous shared-pool estimate of 35.18 SU gives approximately **28.6 SU remaining**, subject to other account activity. [Slurm receipt](../results/kv/quality_validation/service-cost.json) · [Job inputs](../results/kv/quality_validation/service-inputs.sha256)
