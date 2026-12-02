# Overnight KV routing research · December 3

Research interval: 03:00–08:00 Taipei. The cache measurements run on the local CPU. The Nano5 connection is available for eligible experiments, subject to the cluster's authentication and scheduling. No GPU allocation is held on standby.

## 03:02 · An exact verification is often already a prefix hit

In the independent 768-trajectory sample, all 93 exact historical observations with two distinct candidate origins also had a near-full ordinary prefix hit. No request met the primary residual-opportunity rule. This limits the exact-history claim to a narrow cache state. The complementary conditional predictor improved absolute errors yet lost 0.286 ms per single-match request on archived H100 measurements. The ongoing study uses *changed* arrivals and requires the historical feedback to have been produced on the chosen worker. [Methods and complete results](KV_CACHE_RESIDENCY.md)

## 03:13 · What RAGPulse actually repeats

Among 1,845 passage-bearing requests with an earlier identical ordered passage list, 1,004 also matched the history and web-search ID lists, and 605 additionally matched user-input IDs. **Zero** matched both the complete ordered passage list and the complete system-prompt ID list. Preserving all components before the question and merely changing the question therefore describes zero recorded arrivals under this exact-ID definition. Individual ID lists can themselves share a prefix. The authors release remapped content IDs and lengths, which limits conclusions about overlap within a changed ID or its effect on actual model values. [Subset counts](../results/kv/overnight_residency/rag-control.json) · [Pinned RAGPulse data description](https://github.com/flashserve/RAGPulse/blob/7da286becf0f049b2bcb1e5a11d9ba8eb638eff4/README.md)

## 03:13 · The 1,024-token window changes which requests appear to repeat

Using ordinary exact prefix caching on the same 18,296 arrivals at 16,384 tokens per worker, the sliding last 1,024 tokens yielded 3,377 near-full hits. Keeping the cumulative rendered conversation yielded **zero** near-full hits. New observations extended the history, while the sliding representation can erase earlier differences. Cumulative prompts still reused **23.59%** of all input tokens, versus **19.66%** for sliding prompts. They averaged 8,657 remaining tokens per arrival, compared with 821 for sliding prompts. The larger cumulative workload and its uncalibrated GPU cost prevent translating these percentages into a latency comparison. Of 18,296 cumulative prompts, 5,188 exceeded a single worker's modeled cache capacity. Both renderings use the same normalized role tags, constructed interleaving and completion assumptions. [Results and length sensitivity](../results/kv/overnight_residency/cumulative-control.json)

Further checkpoints appear in [live measurements](KV_OVERNIGHT_MEASUREMENTS.md). Cohorts, routing choices and counted observations are saved as they complete.
