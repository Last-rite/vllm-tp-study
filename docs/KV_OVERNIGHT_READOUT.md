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
