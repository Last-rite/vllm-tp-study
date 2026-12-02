# December 3 research extension through 11:00 Taipei

## 07:39 · Retrieve the actual live result and reopen the multi-passage test

Nano5 job 513894 completed all six blocks, 384 dispatches on two different H100s in 216 allocated seconds. Under an outstanding-job-count scheduler, the full row-history tie-breaker increased client p95 by **57.54, 107.69 and 39.97 ms** on the three paired arrival schedules. Mean service favored it by 0.29, 0.43 and 0.18 ms. The end-to-end effect averaged **68.40 ms slower**. Queue state and which requests reach the tail matter more than these small service differences. This fails the prespecified continuation rule for repeating this count-based experiment. [Live results and per-seed accounting](../results/kv/overnight_residency/live-pilot-0-summary.json)

The first new allocation, job 514071, collects only genuine prior measurements for the 24 two-passage compositions. Its outputs will be sealed into decisions before collecting any current verifier scores. The follow-up will measure actual answer quality on the paired questions and, conditional on policy headroom, packed full-model service. Keep fabricated stand-in histories for local timing separate from all hardware measurements. Record actual GPU allocation elapsed time over this extension. [Compositional benchmark and staged QA controls](KV_MULTI_PASSAGE_HANDOFF.md)
