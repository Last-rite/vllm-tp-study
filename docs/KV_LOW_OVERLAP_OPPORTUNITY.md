# Can low context overlap change where a request runs?

The router has two workers. For each 4,096-token request it can run a fresh prefill or verify a reusable tool span on a worker that has the donor. It chooses the worker and execution mode with the lowest predicted wait plus service time. Both versions may use the same metadata. The always-history version also uses the latest completed verifier result from that worker and donor. The gated version falls back to metadata when the context immediately preceding the tool has low four-token overlap with the previous request. I kept the previously fitted threshold of 0.23744 and the existing predictors. [Forecast and gate definition](KV_CONTEXT_TRUST.md) · [Frozen protocol](../results/kv/low_overlap_opportunity/protocol.md)

## Workload and controls

I selected 48 additional SWE software-agent trace segments, four per source shard, after excluding the 60 segments in the earlier source rosters. They contain 302,838 arrivals in total. Each replay used the same requests in the same order with eight interleaved trajectories. Scaling the gaps between arrivals produced offered loads of 35%, 70% and 90% for two reference workers, each serving a request in 140 ms. At every load I replayed both caches and queues from the beginning. A prior is available only when that verification has completed on the same worker and its donor generation is still resident. These are three views of the same traffic. The wait times come from replay. [Source roster](../results/kv/low_overlap_opportunity/sources.json) · [Replay implementation](../analysis/kv_low_overlap_screen.py)

The eligible request has no standard prefix hit, a reusable tool with at least 820 candidate rows, and a completed local prior. Its donor, prior and current request come from the same held-out repository. Across the three loads, 139 repositories met these criteria. The evaluation overlaps with zero gate-training repositories. I also excluded 8,106 previously catalogued prompt hashes. An independent check matched all 104 prior-only inputs sent to Nano5 to their token hashes, and checked the origin, previous request and current request ordinals on all 161 potentially decision-relevant donor appearances. [Split and chronology checks](../results/kv/low_overlap_opportunity/audit.json)

The first screen allows any feasible previous count, from zero accepted rows through the full candidate span. If the gate and always-history policies choose the same worker and mode throughout that interval, a GPU measurement cannot change their comparison on that arrival. The remaining 133 appearances across loads represented 75 distinct arrivals. Twenty were potential differences at all three loads. The Nano5 measurement recorded only the verifier result for each previous origin/request pair. Current-request timings, when necessary, come after the decisions are locked. [Sealed prior inputs](../results/kv/low_overlap_opportunity/prior-design.json)

## Results at the arrival's own replay wait

| Offered load | Eligible arrivals | Eligible repos | With a low-overlap donor | Could differ before the prior was measured | Different after measurement |
|---|---:|---:|---:|---:|---:|
| 35% | 2,494 | 137 | 1,021 | 58 | 0 |
| **70%** | **2,330** | **135** | **981** | **40** | **0** |
| 90% | 2,157 | 127 | 959 | 35 | 0 |

At the original 70% load, 1,905 eligible arrivals came from 113 repositories outside the previous evaluation roster. They supplied 831 low-overlap arrivals and 28 possible changes. Fresh prompts from 22 returning repositories supplied the other 425 eligible arrivals, 150 low-overlap cases and 12 possible changes. All 40 choices were resolved. The incremental completion saving attributable to the gate on this fixed path is exactly **0 ms**. History acquisition cost and the comparison with always running fresh on the rest of the traffic remain separate questions. [Results by load and repository cohort](../results/kv/low_overlap_opportunity/results.json)

## Why neither rule switched

For a request with one donor, hold its metadata and both queues fixed. Increase the previous accepted count one row at a time conceptually and find the first integer at which history would select a different action. The count search uses the frozen monotone forecast. Each threshold below is a percentage of the eligible candidate span. Medians are calculated separately across the requests in each row.

| Offered load | One-donor cases investigated | Median previously accepted | Median needed for a different choice | Median extra rows needed | Smallest extra count |
|---|---:|---:|---:|---:|---:|
| 35% | 49 | 14.4% | 90.6% | 994 | 425 |
| **70%** | **31** | **14.6%** | **88.2%** | **966** | **423** |
| 90% | 25 | 13.5% | 92.1% | 1,014 | 483 |

Even the closest single-donor case at the primary load was 423 accepted rows away from a switch. For all 133 measured appearances, including the two-donor cases, both models predicted that every available verified route would take at least as long as a fresh prefill on that same worker. Each rule therefore chose fresh on the shorter queue. With the donor state fixed, changing the wait difference alone cannot make either policy choose verification, even when the donor's worker is idle. The observed wait matters through how it shaped earlier admissions and completions. This any-gap result applies specifically to the measured candidates. [Exact integer boundaries](../results/kv/low_overlap_opportunity/decisions.json.gz) · [Queue-gap diagnostic](../results/kv/low_overlap_opportunity/gap-diagnostic.json)

## Physical check of what both policies predicted

Two policies can agree and both miss a faster execution route. I therefore selected one primary-load, single-donor request per new repository represented among the 40 possible switches. There were 24 eligible candidates in 14 such repositories. In each repository I deliberately selected the request where either model was most optimistic about verification. The sealed panel measures service on the same hardware and input under fresh execution and verified reuse. Eight comparisons per pair give the repeat range. The 14 repositories are the independent units. [Separate audit protocol](../results/kv/low_overlap_opportunity/fresh-audit-protocol.md) · [Sealed cases](../results/kv/low_overlap_opportunity/fresh-audit-design.json)

Fresh prefill was faster on **14/14 requests and all 112 paired repetitions**. Taking the median paired difference within each request, the fresh advantage ranged from **7.07 to 25.80 ms**, with a median of **15.39 ms** across the 14 repositories. Twelve of the selected donors were already on a shortest-queue worker. Adding the donor's extra wait for the other two preserved the sign on every request. The H100 recorded the same next token as dense fresh for all 14 verified routes and all 14 forced-fresh controls. The two verifier implementations disagreed on 193 of 18,822 candidate-row flags. The output control covers the first next token. [Per-repository timings, counts and controls](../results/kv/low_overlap_opportunity/fresh-audit-results.json) · [Raw eight-repeat timings](../results/kv/low_overlap_opportunity/low-overlap-fresh-audit-raw.json)

The physical comparison explains how a previous count can transfer poorly and still yield a sound routing choice. For example, in `emsig/emg3d` the prior accepted only 11 rows and the new request accepted 565. This was the closest measured race, and fresh still won by **7.07 ms**. Across all 14 requests the median previous count was 151.5 and the median current count was 396.5. The largest current count was 565. The pre-existing 4,096-token service fit puts break-even at about **820 accepted rows** for a worker with equal wait. Substituting the actual accepted count into the fit predicted the winning mode on all 14 cases, although its mean absolute service-margin error was 5.21 ms. The 820 count is an approximate receiver-specific service threshold. The 88.2% value above answers a different question about the *previous* count needed to change the router's forecast on particular cases. [Frozen service fit](../results/kv/joint_finish/millisecond-fit.json) · [Measured current counts](../results/kv/low_overlap_opportunity/fresh-audit-results.json)

## Research decision and cost

For this low-overlap workload, the gate has no incremental routing benefit on the measured reference paths, and its shared fresh choice was consistently faster in the hardware audit. An earlier benefit in predicting row counts can coexist with both findings. The audit favors verification within each of 14 sampled repositories and covers a specific input regime. It does not establish that fresh wins for every reusable request.

The next target is a workload where the available donors plausibly fall on *opposite sides* of service break-even. Use input-only indicators such as a long shared tool span and changed surrounding context, retain ordinary-prefix and fresh competitors, and select distinct donors visible to two workers. Use both naturally occurring arrivals with a full denominator and a separately labeled controlled panel if such arrivals are rare. Freeze the policy choices before timing each donor against fresh on the same request. The case for a live two-GPU test would be several independent families in which history changes the destination and improves measured completion over both metadata and fresh, after accounting for acquisition and queue feedback. This claim remains open.

Nano5 jobs 514913 and 514936 consumed **21 + 109 = 130 allocated single-H100 seconds**. The physical audit used eight interleaved repetitions of four receiver implementations per case. All three two-worker queue/load comparisons ran locally. An independent CPU rerun reproduced eight artifacts byte-for-byte, including the frame, decisions, results and prior input checksum. [Prior allocation](../results/kv/low_overlap_opportunity/low-overlap-opportunity-prior-accounting.json) · [Physical audit allocation](../results/kv/low_overlap_opportunity/low-overlap-fresh-audit-accounting.json) · [Engineering journal](KV_LOW_OVERLAP_OPPORTUNITY_JOURNAL.md)

The follow-up completed the two-donor natural placement census and physically timed both candidates on frozen natural and matched controlled requests. [Two-donor experiment](KV_TWO_DONOR_CROSSOVER.md)

## Reproduce the results

From the project checkout, the commands below use the saved measurements. The private input packets are needed to rebuild chronology and decision boundaries from source.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_low_overlap_report
"$py" -m analysis.kv_low_overlap_gaps
"$py" -m analysis.kv_low_overlap_fresh_audit report
"$py" -m unittest discover -s tests -q
```

With the original trace shards and project inputs available, the local reconstruction proceeds in this order.

```bash
"$py" -m analysis.kv_low_overlap_sources
"$py" -m analysis.kv_low_overlap_screen screen
"$py" -m analysis.kv_low_overlap_audit
"$py" -m analysis.kv_low_overlap_decisions lock
"$py" -m analysis.kv_low_overlap_fresh_audit prepare
```
