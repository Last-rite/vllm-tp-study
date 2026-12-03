# When a longer shared document gives verifier history room to help

**On 32 independent validation papers, the updated scheduler saved 11.94 ms per target over the original metadata rule. A stronger rule that compares visible context achieved the same saving on every target.** Long recurring documents made verified reuse profitable on the H100. Earlier verifier counts also improved prediction on a separate 96-paper sample. Their contribution to routing depended on whether the improved prediction changed a close decision.

We changed workloads after the SWE experiment found zero history-induced worker changes on 171 eligible arrivals out of 157,437. The new workload separates three questions. How often can a router use a completed observation? When does verified reuse actually beat fresh execution on an H100? When does the observation change a decision that a strong metadata router would otherwise get wrong?

## What went into the experiment

QASPER contains questions written by people about research papers. The published train and validation archive used here contains 3,598 questions on 1,169 papers. After dropping an empty or duplicate body and deduplicating tokenized questions within each paper, 3,594 questions remained. Of these, 2,200 questions on 716 papers had at least 4,096 body tokens. There were 287 questions on 98 papers with at least 8,192 tokens. The training papers served as development data in this study. The official validation papers supplied the independent policy test. The router uses neither the gold answers nor annotations. [Dataset and provenance](https://huggingface.co/datasets/allenai/qasper) · [QASPER paper](https://aclanthology.org/2021.naacl-main.365/) · [Source counts](../results/kv/shared_papers/census.json)

The workload has authentic questions and documents. Prompt templates, arrivals, queue waits and placements are experimental settings. We hold the total length at 4,096 or 8,192 tokens and use the same 3,840- or 7,936-token shared body across a paper's requests. The last 32 positions remain available as verifier anchors. The H100 service results below use 4,096-token prompts. They compare eight interleaved timings of each donor route and dense fresh execution on the same device. A positive saving means the named policy finishes sooner. The client tail and the time spent acquiring a prior require separate live measurements. [Frozen protocol](../results/kv/shared_papers/protocol.md) · [Original device harness](../harness/kv_anchor_service.py)

## How common is the opportunity?

The table shows ranges across three arrival schedules on exactly the same 1,629 development questions from 557 full-length papers. An eligible request has zero ordinary prefix blocks available on either worker and at least one resident donor with a completed prior verification. Two distinct donors are required for history to choose between two verified routes. A single donor can still make the choice between verification and fresh execution consequential.

| Concurrently interleaved papers | Eligible question-first requests | Papers represented | Requests with two distinct donors |
|---:|---:|---:|---:|
| 1 | 87–121 | 48–64 | 16–35 |
| 4 | 404–447 | 201–216 | 13–23 |
| 16 | 523–553 | 255–274 | 26–31 |
| 64 | 44–50 | 25–27 | 2–7 |

At 16-way interleaving, changing to document-first eliminated all unshadowed history opportunities. Ordinary prefix caching can reuse the document once it is resident. On the separate validation split, question-first at width 16 gave 238–242 eligible requests among 571 arrivals. There were only 4–17 distinct-dual-donor requests per schedule. These are events in a cache-aware reference replay with modeled arrivals and service. None of the schedules provide a measured production frequency. [All 96 replay cells](../results/kv/shared_papers/census.json)

**Recurrence has a nonlinear effect.** We replaced 0%, 25%, 50%, 75% or 100% of the follow-up traffic with equal-length cold controls while preserving arrival times, cache pressure per new item and total load. In order of increasing *retained* real follow-ups, the usable-history request counts were **0, 24–25, 116–122, 288–293 and 523–553**. The corresponding distinct-dual-donor counts were **0, 0, 0–5, 6–7 and 26–31**. A second request may create the first verifier observation. It takes a later arrival after completion to consume it. The cold controls model unique requests without substituting fabricated text for actual GPU inputs. [Repeat-dose experiment](../results/kv/shared_papers/workload-conditions.json)

**Cache capacity changes the apparent effect of input length.** On the same 82 long development papers, 233 questions and three 16-way schedules, the 4K prompts had 56–70 eligible arrivals with 32K tokens per cache per worker. Moving to 8K prompts with the same capacity lowered that to 14–23. Doubling the 8K cache capacity to 64K restored the exact counts on all three schedules. This isolates the capacity effect in this simulator. It holds the modeled service duration fixed. Longer real prefill times can also change completion visibility. [Matched length and capacity experiment](../results/kv/shared_papers/workload-conditions.json)

## What was learned on development papers?

On 24 training papers we deliberately placed a different donor on each worker and completed a prior verification on each before asking a fifth distinct question. Each paper appeared in one of three equally sized groups. In the note groups the origins had different contextual notes and both previous requests used note A. The focal question then retained note A or switched to B. This is a positive-control experiment where both workers really have a choice. It has a different denominator from the workload replay.

All 24 papers had at least one donor that agreed with fresh on the next token, had a positive median saving and beat fresh on at least six of eight repetitions. On 9 papers a quality-agreeing option beat the old metadata decision by more than 1 ms. Three of 48 donor routes changed the next token. All old fitted history and metadata choices coincided at equal waits. On these unusually long shared spans the imported calibration assigns both donors identical metadata gains, and both receive identical fitted-history gains. Directly carrying the last accepted count preserves differences the old conversion loses. [Sealed choices](../results/kv/shared_papers/development-decisions.json) · [Measured results](../results/kv/shared_papers/development-results.json)

| Eight development papers per group | Metadata over fresh | Fitted history over metadata | Direct carry over metadata |
|---|---:|---:|---:|
| Question first, no additional note | +62.67 ms | 0.00 ms | +0.61 ms |
| Note retained | +52.45 ms | 0.00 ms | +12.36 ms |
| Note switched | +51.59 ms | 0.00 ms | −12.48 ms |

These group means suggested pairing the two note conditions on the same unseen papers. They also motivated a stronger baseline. It can read the note on the current request and check which cached origin resembles it, using no verifier measurements. The original narrow history veto had no opportunity to fire in this deliberately profitable regime.

## Does a larger replay sample support a historical signal?

We sampled 96 separate development papers with a completed observation from a 16-way replay after excluding the entire seeded development cohort. Each paper contributed one eligible question, selected by hash. There were 92 single-donor and four distinct-dual-donor states, for 100 donor observations. We measured the completed priors and froze all decisions before collecting the focal results. Twelve of the papers had also been independently drawn for full H100 timings, regardless of whether the policies agreed. [Selection protocol](../results/kv/shared_papers/replay-sample-protocol.md) · [Sample and modeled waits](../results/kv/shared_papers/replay-sample.json)

| Forecast of accepted rows | Mean absolute error, equal paper weight |
|---|---:|
| Metadata fitted on the old domain | 1,645.98 rows |
| Fitted history from the old domain | 1,499.48 rows |
| Average count from other QASPER training papers | 149.49 rows |
| Metadata fitted on other QASPER training papers | 143.07 rows |
| Carry the donor's last accepted count | **97.57 rows** |

The in-domain metadata comparison used six folds split by whole paper, with fixed regularization and eight pre-dispatch geometry and text-similarity features. It is an exploratory analysis added after seeing the old model saturate. The mean paired reduction in error for carry versus in-domain metadata was **45.50 rows**. The descriptive 95% paper-bootstrap interval was **19.58–71.10 fewer rows**. Folds share training examples. The interval resamples paper-level errors with these fitted predictions fixed. [Cross-fitted development diagnostic](../results/kv/shared_papers/development-domain-check.json)

On the 96 original queue states, carry changed 15 decisions versus the old metadata fit and just **one** versus in-domain metadata. On the 12 physically timed questions, carry saved **2.24 ms per request** over old metadata (95% paper interval **0.00–6.10**) and **0.63 ms** over the in-domain metadata predictor (**0.00–1.89**). Two questions contributed the entire first gain. One changed donors at equal waits. The other accepted a 28.48 ms queue premium and still finished earlier. On the second comparison, only the donor change remained. One of 13 measured donor alternatives disagreed with dense fresh on the next token. [Timing sample](../results/kv/shared_papers/replay-results.json) · [In-domain comparison](../results/kv/shared_papers/development-domain-check.json)

We can locate where a better count forecast would change the choice. For a single donor, the worker's extra wait must fall between the two policies' predicted service savings. Across the 92 single-donor papers, that interval had a median width of only **2.69 ms**. None of their original simulated waits fell inside it. Across the 11 single-donor timed papers, the median measured break-even queue debt was **61.92 ms**, versus **48.41 ms** from the in-domain metadata counts and **47.39 ms** from carry when both use the old service conversion. A more accurate row forecast can still have little routing value if the service conversion is biased or the queues rarely approach the decision boundary. [Per-paper decision boundaries](../results/kv/shared_papers/development-domain-check.json)

The 96-paper error comparison uses the same H100 count-only verifier for its earlier and focal labels. Its counts can differ from the optimized receiver used for latency. In the 13 donor alternatives with both measurements, the receiver accepted a median of 40 additional rows (range −7 to +77). Against the receiver's own focal counts on those 12 papers, carry's error was **100.04 rows** and in-domain metadata's was **159.28 rows**. The timing comparisons always use the measured receiver. A production test should use the actual serving receiver for both historical telemetry and service calibration. [Receiver cross-check](../results/kv/shared_papers/development-domain-check.json)

## The independent confirmation

The frozen update changes how a router breaks a tie between two profitable donor routes. If the net metadata benefits tie and both previous contexts are similar to the arriving context under the old 4-gram Jaccard gate, choose the donor with the larger previous accepted-row count. Otherwise choose the donor whose originating context most closely matches the current one. The original narrow veto remains available when metadata recommends verification only marginally. The strong context-only comparator applies the same current-to-origin comparison whenever metadata ties. It has access to the same incoming prompt and cached-origin text. [Confirmation protocol](../results/kv/shared_papers/confirmation-protocol.md) · [Router implementation](../analysis/kv_shared_paper_confirm.py)

Of 42 eligible validation papers, 32 were chosen by hash. Each paper supplied five distinct original questions, two donor origins and two completed observations. The same fifth question was evaluated twice as a paired counterfactual from the same starting state. The history remained fixed, and only the note on the focal request was retained or switched. The origin-to-worker mapping and the original tie-break were counterbalanced. Choices for all 64 target renderings were frozen in Git before timing. Source quality is measured as next-token agreement with dense fresh. It does not establish full-answer correctness. [Cohort](../results/kv/shared_papers/confirmation-cases.json) · [Sealed decisions](../results/kv/shared_papers/confirmation-choices.json)

| Current note | Carry over original metadata | Selective history over original metadata | Selective history over context only | Selective history over fresh |
|---|---:|---:|---:|---:|
| Retained | +12.38 ms | +12.38 ms | 0.00 ms | +63.56 ms |
| Switched | −12.62 ms | +11.49 ms | 0.00 ms | +63.49 ms |
| Balanced pair | −0.12 ms | +11.94 ms | 0.00 ms | +63.53 ms |

The updated rule changed **32/64** decisions against the original metadata scheduler and **0/64** against the context-only scheduler at equal waits. Its mean improvement over original metadata was **+11.94 ms** per target (paired 95% paper interval **+11.20 to +12.69 ms**). Both updated rules disagreed with dense fresh on 1/64 next tokens. Original metadata disagreed on 1/64. With ±4 ms of queue imbalance the selective rule also matched context-only on every target. The primary comparison gives exactly zero incremental gain on these inputs because the two policies selected identical actions. No live two-GPU job followed. [Held-out results by paper and wait](../results/kv/shared_papers/confirmation-results.json)

In a hypothetical mixture of these two note conditions at equal wait, unconditional carry breaks even against original metadata at **50.5% retained notes** (paper-bootstrap interval **48.0–53.0%**, conditional on the same crossing direction). Above this point its measured mean becomes positive. Below it the stale prior dominates. This is a sensitivity analysis of the paired, deliberately seeded workload. Each paper contributes both conditions. A deployment trace would have to establish how often each occurs and how often ordinary prefix reuse or a busy worker already determines the decision. [Mixture calculation](../results/kv/shared_papers/mixture-sensitivity.json)

![How eligible opportunities change with recurring traffic and how held-out service savings change when the context switches](figures/kv-shared-papers.png)

The left panel's shaded range covers three arrival schedules. The right panel shows equal-wait service savings on 32 independent validation papers and intervals from resampling whole papers. The markers for context-only and selective history are offset horizontally for readability. Their measured savings coincide.

Across the study, **68 independent papers** supplied 100 focal target renderings for full service timing. There were **189 donor alternatives** and **1,512 paired timing repetitions**. Another 96-paper analysis used earlier and focal verifier counts as described above and includes its 12-paper timing subsample. Slurm recorded **1,131 allocated H100-seconds** in 12 single-device jobs. All raw packets, content hashes and job receipts passed the local provenance audit. [Audit](../results/kv/shared_papers/audit.json)

## Where the next study should spend effort

1. Freeze this version as the shared-paper benchmark. Keep the original scheduler, the context-only tie breaker and the verifier-history policy in the comparison. A result versus the original alone cannot distinguish two ways of recognizing the same best donor.
2. Switch to independently sourced multi-turn document or retrieval sessions. Screen for a long shared interior, comparable queue-adjusted donor costs, and donor histories that differ even after accounting for prompt text. One plausible setting is two requests with similar recent text but different earlier conversations. Give metadata access to both short-range and full-context similarities, position, length and queue state. Keep ordinary prefix hits and cold traffic in the denominator. Deliberately enriched trials can establish a mechanism. The full arrival stream establishes its frequency.
3. First calibrate physical service and the verifier telemetry on separate development documents from that domain. Then freeze decisions and price fresh and both routes on independent papers, including cases where policies agree. Record which requests under actual replay waits fall between predicted finish-time boundaries. If incremental savings over strong metadata and fresh survive paper-level uncertainty and multi-token quality checks, proceed to a live two-GPU trial with identical loads, worker swaps, end-to-end p95 and the cost of acquiring and reading history.

## Reproduction

Use the project checkout as the working directory. Keep the raw archive outside Git in `../kv-qasper-work/train-dev.tgz`. The published v0.3 train/dev archive is 10,835,856 bytes and has SHA-256 `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`. The upstream tokenizer, policy fits and experiment environment are the same ones used for the previous crossover. [Upstream archive checksums](https://huggingface.co/datasets/allenai/qasper/blob/main/dataset_infos.json)

The following local commands rebuild the structural counts and recompute the scores using the archived device measurements. Preparing the three private view stores also permits the independent input-packet audit.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_shared_papers prepare
"$py" -m analysis.kv_shared_papers census
"$py" -m analysis.kv_shared_paper_hardware lock
"$py" -m analysis.kv_shared_paper_hardware report
"$py" -m analysis.kv_shared_paper_sample prepare
"$py" -m analysis.kv_shared_paper_sample lock
"$py" -m analysis.kv_shared_paper_sample report
"$py" -m analysis.kv_shared_paper_conditions
"$py" -m analysis.kv_shared_paper_transfer
"$py" -m analysis.kv_shared_paper_confirm prepare
"$py" -m analysis.kv_shared_paper_confirm lock
"$py" -m analysis.kv_shared_paper_confirm report
"$py" -m analysis.kv_shared_paper_mixture
"$py" -m analysis.kv_shared_paper_audit
python -m analysis.kv_shared_paper_figure
"$py" -m unittest discover -s tests -q
```

The GPU pipeline staged the manifests, ran a prior-only job, froze the choices, and then submitted the focal timing packets sequentially to Nano5 dev with one H100 each. The `submit` and `collect` actions in each hardware module are for a separately authorized replication in a new staging directory. The `report` commands above use the saved receipts. [Journal](KV_SHARED_PAPERS_JOURNAL.md) · [Measurement seals and raw results](../results/kv/shared_papers)
