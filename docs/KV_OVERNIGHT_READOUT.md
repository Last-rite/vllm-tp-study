# When historical verifier measurements improve KV routing

**December 3 research readout.** The project compares two workers that cache the same passage under different preceding text. A dispatcher sees the incoming tokens, local cache records and measurements from earlier completed verifications. It chooses a worker before running the current request. The current verifier may accept cached rows or require the worker to recompute them. The comparison of interest gives the metadata scheduler the same knowledge of the prompt and cache geometry.

![Eligibility, predicted service time, measured row choices and generated answers](../figures/kv_overnight_routing.png)

Intervals in the two placement panels are paired 95% bootstrap intervals over held-out families. Each estimator in the SWE chart is compared with its matched metadata comparator. The long RAG chart shows the additional rows saved by margin plus MSE relative to the comparator on the horizontal axis. The quality chart uses all 32 donor options for sequence agreement and the 20 donor options with a dense-correct answer for exact-answer loss.

## Where is there a real choice?

* **Natural code-agent requests.** Across 1,262,631 arrivals in disjoint SWE trajectory segments, 2,946 changed requests had two distinct origins, two completed histories and a miss in both prefix-cache alternatives with round-robin assignment at 16K tokens per worker. With prefix/donor affinity there were 66. In a separate 455,621 arrivals, expanding exact history from one to four entries per generation recovered 27 additional arrivals under round robin; seven independent new repository/passage families qualified. [Two-panel evidence](../results/kv/overnight_residency/arrival-bounds.json) · [Older history](../results/kv/overnight_residency/memory.json)
* **Document retrieval.** The same type of opportunity occurred on 958 of 34,987 RAGPulse arrivals under round robin at 16K per worker, and 7,349 at 64K. Reusing a passage across different prompts creates a viable choice even if the entire request never repeats. This replay uses released component identities and lengths; the downstream model experiments use independently rendered public text. [Trace replay](../results/kv/overnight_residency/rag-residency.json) · [Prompt construction](../results/kv/overnight_residency/rag-transfer-protocol.md)

## Which signal helped?

| Workload and comparator | Result | Interpretation |
|---|---|---|
| 88 changed SWE tasks, latest failed fraction versus metadata | Individual-donor MAE improved from 38.83 to 28.41 rows. Estimated service cost rose 0.333 ms/request, with 17 losses and seven wins. | A shared error on both workers cancels when routing. The mean absolute error in the **difference between workers** rose from 23.34 to 39.45 rows. [Evidence](../results/kv/overnight_residency/device-results.json) |
| 32 new long document prompts, geometry-corrected failed fraction versus matched signed-gap metadata | Adding the summary cost 2.28 repair rows, 95% savings interval −5.06 to −0.19. | The previous prompt's attention changes when anchor position and competition change. Gross prompt length provided little help in choosing the worker. [Evidence](../results/kv/overnight_residency/transport-results.json) |
| 17 unused long document prompts, original per-row margin plus MSE versus two metadata controls | Saved 6.12 rows against row-level metadata (+0.71 to +12.88), and 7.24 versus signed-gap metadata (+0.88 to +14.53) at the long-context threshold. | This is the strongest independent row-level result. The same-size L1 arm made exactly the same choices. The intervals for the spatial-shuffle comparison include zero. [Evidence](../results/kv/overnight_residency/row-history-results.json) |
| 13 unused SWE repositories, reliability-weighted two-observation history versus matched latest-only | One beneficial switch. Estimated +0.065 ms/request, interval 0 to +0.195. | More historical observations existed on these selected requests, but the small sample and single switch leave the benefit unresolved. [Evidence](../results/kv/overnight_residency/volatility-results.json) |

**Why might a scalar summary fail?** On 16 long prompts, replacing historical attention with current attention in a diagnostic reduced error in the signed donor gap from 92.06 to 25.00 rows. Replacing only historical value drift reduced it to 65.50. In eight matched insertions, moving the same additional tokens before the anchors reduced mean passage attention from 0.111 to 0.034. Appending them after the anchors kept it at 0.111. The current attention is available only after dispatch. [Factor controls](../results/kv/overnight_residency/factor-results.json)

## What did the full model answer?

Dense Qwen3-8B answered 10 of 16 real SQuAD questions exactly in the long reconstructed contexts. At the stricter threshold the executor reproduced the entire dense sequence on 31/32 donor options, and lost one of 20 donor options on tasks dense had answered correctly. The older threshold reproduced 28/32 sequences and lost two of those 20. One task's answer depended on which donor was selected. Both all-fresh controls matched dense logits and tokens exactly. These QA prompts included the full appended question. The sample gives concrete failures to inspect and limited precision for a quality guarantee. [Full-model results](../results/kv/overnight_residency/quality-results.json)

## What happened on two real GPUs?

Across 17 original held-out long prompts, the frozen margin-plus-MSE router saved **0.461 ms of prefill per eligible request** against signed-gap metadata on two physical H100s, with a 95% article interval of +0.057 to +0.927 ms. Six of the ten changed routes won. Swapping the donor assignment on each physical card preserved the direction. Card-specific estimates were +0.464 and +0.459 ms. A preceding single-card measurement gave +0.449 ms. The alternative row-level metadata comparator yielded +0.106 ms on two cards, with an interval crossing zero. Historical margin alone made the same long-threshold decisions as margin plus MSE on all 81 retrospective leave-panel-out cases. Existing evidence supports a conditional comparison against one strong baseline; it leaves the incremental value of MSE and end-to-end queue latency open. [Two-card measurements](../results/kv/overnight_residency/physical-swap-result.json) · [Single-card control](../results/kv/overnight_residency/long-service-result.json) · [Signal comparison](../results/kv/overnight_residency/robustness-results.json)

## Did that advantage transfer?

On **96 new families** at a 64K cache budget, the same frozen model cost 0.60 repair rows/request relative to signed-gap metadata (95% savings interval −2.74 to +1.67). It saved 0.33 relative to row-level metadata (−1.46 to +2.39). The longer-prompt subgroup that looked positive in the earlier exploratory data also failed to repeat. Larger caches provided more occasions to choose between workers, without ensuring that historical measurements could choose the cheaper one. No new hardware-speed claim follows for this population. [Independent transfer](../results/kv/overnight_residency/capacity-transfer-results.json)

## How to audit the evidence

The chronological journal records eligibility rules and decisions before each target reveal. The CPU audit links each measured generation and task to its independently executed H100 result. The input protocols distinguish real arrival geometry, reconstructed text, actual H100 verifier outcomes, service-curve estimates, isolated physical service and client latency. [Engineering journal](KV_OVERNIGHT_JOURNAL.md) · [CPU measurement checkpoints](KV_OVERNIGHT_MEASUREMENTS.md) · [Cross-backend audit](KV_BACKEND_CHECKPOINTS.md)

## How large is the opportunity in milliseconds?

The 17-article experiment gives both a practical denominator and an upper bound. Signed-gap metadata took an average of **585.45 ms** of full prefill. An observer with perfect knowledge of both donor times could save **0.910 ms**. Historical routing captured **0.461 ms**, about half the room for better placement, or **0.079% of prefill**. Against row-level metadata the available room was 0.555 ms and the observed saving was 0.107 ms. Removing any one article leaves the signed-gap saving positive. The family bootstrap excluded zero, while a second test that flips signs on the ten switched articles gave a two-sided p-value of 0.076. A larger independent sample matters more here than further repetitions of the same cards and articles. [Headroom and sensitivity](../results/kv/overnight_residency/measured-headroom.json)

![Repair rows across two independent cohorts and full prefill time against two comparators](../figures/kv_overnight_transfer.png)

Each point compares the same frozen history policy against the metadata policy named below it. Positive values favor history. Whiskers are paired 95% bootstrap intervals over articles. Cache size and the eligible request population both changed between the 17- and 96-article cohorts. The two physical timing series reuse the same 17 articles.

Using history only when metadata was close reduced exposure on the larger cohort. The cutoff learned on 64 training families took 17 of 43 disagreements on the 96 unseen articles. It cost 0.10 rows per request (savings interval −1.47 to +1.32), compared with 0.60 rows for always using history. The same cutoff saved 6.59 rows on the smaller cohort. Separately, 64 bytes of historical margin quantiles reproduced 16/17 and 96/96 of the full-margin choices. This reduces dispatch storage and CPU work. The underlying decision still needs an independent performance win. [Frozen ambiguity gate](../results/kv/overnight_residency/conflict-gate.json) · [Compression](../results/kv/overnight_residency/compression-results.json)

## Reproducing the comparisons

From the root of this checkout, the following commands recompute results from the archived inputs. The first four work locally with the existing project environment. The fifth draws both figures.

```sh
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_physical_swap report
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_measured_headroom
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_capacity_transfer report
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_backend_concordance
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_overnight_figures
```

The job-local client generates arrivals on an open-loop schedule and measures time through receipt of the first token. Slurm accepted pilot **513894** before SSH required fresh authentication. Its raw trace and job outcome are pending locally. After an ordinary authenticated Nano5 login, `../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_actual_queue collect --part 0` retrieves the existing job. Once collection records a successful exit and produces `live-pilot-0-raw.json`, `../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_actual_queue report --part 0` checks all six blocks, two GPU identities and routing decisions, then reports three paired client p95 results. [Submitted-job receipt](../results/kv/overnight_residency/live-pilot-0-submission.json) · [Pilot protocol](../results/kv/overnight_residency/live-pilot-protocol.md)

## A stronger queue baseline changed the routing comparison

Counting outstanding jobs treats a 300 ms and an 800 ms prefill alike. It also ignores how long a running request has been on the worker. In a simulation driven by the actual two-card service table, each policy saw worker completions, current start times and incoming token lengths. Service estimates for each held-out group used other articles. The table gives mean simulated p95 at 70% offered load over 64 arrival seeds. The cache state was fixed and every request had both donors.

| How the dispatcher estimates the queue | Signed-gap metadata | Historical margin + MSE |
|---|---:|---:|
| Count outstanding jobs | 1,990.1 ms | 1,980.2 ms |
| Account for elapsed time using a constant predicted duration | 1,948.5 ms | 1,948.0 ms |
| Account for elapsed time and each queued prompt’s token length | **1,918.8 ms** | **1,920.5 ms** |

With the donor rule held fixed, elapsed time and token length saved 71.37 ms versus counting (95% arrival-seed interval +60.19 to +82.63). With that stronger queue held fixed, history cost 1.73 ms (−3.06 to −0.58 in savings). Queue predictions tied on 17.6% of arrivals, down from 46.7%. A future live trial needs this comparison to distinguish the benefit attributable to the verifier from what ordinary service estimates already achieve. [All loads, both article folds and row-metadata controls](../results/kv/overnight_residency/remaining-queue-results.json)

Local verification matched 17 completed Slurm job receipts to their files, including the two physical GPU timing records, and regenerated the anonymized answer records from the private copies. These jobs account for 1,012 allocated GPU-seconds in this research window. The live job is additional and requested at most 720 GPU-seconds. The [receipt ledger](../results/kv/overnight_residency/verified-job-ledger.json) records both totals separately.

## Why history can predict repair yet add little to routing

On the 17- and 96-article cohorts, a donor row that had failed verification previously was **42.1 and 41.6 percentage points** more likely to fail now than one that had passed. For routing, compare A and B on the *same* row. When their histories disagreed, the previously worse donor was only **2.3 and 2.8 percentage points** more likely to fail now than its peer. In the larger study 8,719 of 9,572 previous disagreements became ties. A difficulty pattern shared by the two workers can predict the amount of work accurately and still tell the dispatcher little about its choice. The row-model gain against signed-gap metadata fell by 7.84 rows/request across cohorts (independent-article interval −15.45 to −1.23). The changed useful signal, available headroom and cache provenance must be considered together. [Transition tables and policy regret](../results/kv/overnight_residency/relative-history-results.json)

Training a new router specifically on this distinction also fell short. It estimated the probability that the workers would disagree on each row, then which worker would fail under disagreement. Compared with the same two-stage model using metadata alone, historical information saved 0.65 rows on 17 articles and 0.20 rows on 96; both intervals include zero. The model used the original 64 training articles, and the evaluation data had already motivated its design. It missed the prespecified rule for another GPU test. [Model inputs and outcomes](../results/kv/overnight_residency/paired-row-results.json)

The project’s matched-quality criterion is a one-sided lower confidence bound above −1.0 F1 point relative to dense. On the 16 full-model articles, the stricter threshold's equal-donor estimate was −1.04 points, with a lower bound of **−3.13 points**. Only one article had donor-dependent F1. Choosing the better donor in hindsight on every article reproduced dense F1 on this sample. Evaluating a deployed router requires running its actual choices on the wrapped QA prompts and their matching donor histories. [Original quality gate applied to the measured answers](../results/kv/overnight_residency/qaf1-gate-result.json)

The workers were almost never comparing measurements taken on a common historical prompt. Only 4/958 eligible round-robin arrivals at 16K and 4/7,349 at 64K had identical previous verifier prompts on both workers. Affinity produced zero at either capacity. Across both measured H100 cohorts, 0/113 articles shared the same historical prefix through the passage between workers. This identifies a concrete source of ambiguity in direct donor comparisons. The present data cannot estimate what running a deliberately duplicated calibration request would save. [Natural common-history counts](../results/kv/overnight_residency/comparable-histories-results.json)

An explicit common calibration has a short opportunity to pay for itself. At 16K, a pair of distinct cache generations survived for a mean of 1.67 later eligible arrivals after its first opportunity (median one). At 64K the mean was 5.46 (median two), and only 10/1,137 pairs had at least 64 later uses. If a calibration costs C milliseconds and saves g milliseconds per later route, it needs at least C/g later uses to break even. The trace gives the reuse counts. A deployed system would still need to measure C and g. [Generation-lifetime distribution](../results/kv/overnight_residency/calibration-horizon-results.json)

Allowing a predicted time saving to override small, nonzero queue differences changed only 0.106% of arrivals on the history policy's path. Its simulated p95 changed by 0.05 ms compared with consulting history only on ties. An unavailable diagnostic that knew the exact completion times of outstanding jobs improved p95 by 6.06 ms. With that knowledge, adding true current donor times saved a further 0.57 ms (interval −0.12 to +1.32). The extra room for better donor selection was small at this particular load, even under favorable information. [Cost-aware policies and oracle comparisons](../results/kv/overnight_residency/queue-oracle-results.json)

Keeping the last 16 distinct observations on each resident generation recovered only one additional exact common calibration at 16K (4→5), and two at 64K (4→6) under round robin. Affinity stayed at zero. No exact case met the length and unused-family requirements for a new physical comparison. On this stream, longer history retention cannot create measurements of calibration prompts that the other worker never executed. [Bounded-history replay](../results/kv/overnight_residency/paired-history-memory-results.json)

Using history for the *duration of already assigned jobs* also gave little additional return on the measured workload. A quadratic prompt-length model reduced service forecast MAE from 55.10 to 32.71 ms. With the incoming donor rule held constant, historical repair counts gave 32.87 ms MAE, matched row metadata 32.66 ms, and actual repair counts 31.89 ms. At 70% load the historical queue forecast improved simulated p95 by just 0.05 ms over matched metadata (−0.68 to +0.84). [Queued-job forecast comparison](../results/kv/overnight_residency/queued-repair-results.json)

On the physical 17-article cohort, knowing the current repair counts exactly would capture 95% of the 0.910 ms placement opportunity. The worker with fewer repairs was faster on both GPUs in 13 of 15 unequal-count cases. Two repeatable reversals cost 0.195 and 0.543 ms. This supports using repair rows as a useful training target on these inputs, with physical timing as the final outcome. [Row oracle on both H100s](../results/kv/overnight_residency/physical-row-oracle-results.json)

![Effects of completion lag and arrival timing on opportunities for donor selection](../figures/kv_overnight_arrivals.png)

The left panel uses all 34,987 trace arrivals. The right panel uses identical sequences of eligible measured articles and varies only the arrival clock.

**Traffic timing changes how often the policy participates.** We replayed the same service costs and article order at the same mean rate using 30 non-overlapping blocks of public RAGPulse timestamps. Equal spacing and exponential spacing let the remaining-work queue consult donor history on roughly 18% of arrivals. Public timing cut that to 5.3%. History saved 0.35 ms of simulated p95 with equal spacing and 4.84 ms under public timing; the latter interval ran from −8.23 to +19.73 ms and its sign changed across chronological halves. These trials preserve the public timing pattern while assigning previously measured article costs to it. [Arrival timing controls](../results/kv/overnight_residency/arrival-pattern-results.json)

**History can arrive too late even when the passage is cached.** Allowing eight intervening requests before publishing each completed verifier result reduced small-cache round-robin opportunities from 958 to 602. Also delaying cache admission reduced the count to 432. With a 64K cache the same changes produced 7,349, 6,956 and 6,542. Cache churn also changes which requests qualify. These are controlled delays measured in arrivals. [Full trace and generation-aware checks](../results/kv/overnight_residency/feedback-lag-results.json)

**Routing can change a measured answer.** We fitted each metadata comparator on 48 articles excluding all 16 QA articles and scored the actual wrapped prompts. At the stricter threshold signed metadata chose a donor reproducing the entire dense answer sequence on 16/16 questions, with mean F1 0.740 and 10 exact answers. Row-level metadata reproduced 15/16, with mean F1 0.719 and nine exact answers. Zero F1 losses on 16 articles still gives a one-sided 95% upper loss-frequency bound of 17.1%. The historical policy's possible and identified results are reported separately. [Routed metadata answers](../results/kv/overnight_residency/wrapped-quality-policy-results.json) · [Historical policy audit](../results/kv/overnight_residency/identified-quality/report.json)
