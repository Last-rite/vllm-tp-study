## Reply to Reviewer DrPw

**Moderate load.** Joint lowered median ContractNLI TTFT at both loads, but p95 rose. Each row is one paired seed, 300 requests per policy, in milliseconds (Local → Joint).

| Offered load | Median TTFT | p95 TTFT | Mean TTFT |
|---|---:|---:|---:|
| 50% | 97.8 → 89.0 | 269.6 → 308.0 | 114.4 → 122.2 |
| 75% | 114.8 → 109.0 | 375.6 → 410.1 | 152.8 → 149.9 |

At 50%, extra queue wait (+11.9 ms) outweighed the service saving (4.2 ms). At 90%, median and p95 improved in eight of eight seeds, p99 in four.

**Nebula.** We replayed upstream `pic_transfer_locality` on 41,148 OpenHands turns. On 164 identical snapshots with a sole remote donor, Nebula followed the donor every time. Joint stayed on 23, preserving a median of 3,360 exact-prefix tokens. Nebula planned zero inter-replica donor transfers on this single-segment trace. With identical routing on misses, overall prefix hit rates were 83.836% (Joint) and 83.811% (Nebula). Shared-model TTFT remains open and requires qualifying our verifier on a Nebula-supported checkpoint such as Mistral.

**Calibration and other agents.** Yes, the fit overpredicted verification savings on ContractNLI. A second four-seed run reproduced the gap (34.0 ms predicted, 14.0 ms observed). On τ-bench Retail, we timed all 85 donor arrivals in a 1,598-request count-balanced replay with 512-token spans. Guard vetoed 12 moves, saving 0.604 ms per request over following the sole donor while costing 0.153 ms more than Local. At 2,048 tokens, independent SWE-agent retries yielded only three donor arrivals in 18,888 turns, too few to validate Guard at that length.

## Reply to Reviewer eGaQ

**W1/Q1 — Retiming.** We retimed the same 53 requests, actions and weights on the baseline panel’s stack. Two ordinary-prefill controls then agreed across panels within 0.4%. Original companion runs recorded PyTorch 2.13 and Transformers 5.19. The retime used PyTorch 2.8 and Transformers 4.57 on a different GPU pair, so we cannot isolate one cause. Joint’s estimated saving over Local rose from 0.244 to **0.308 ms per admitted turn**. On 23 protected stays, savings rose from 116.2 to **161.5 ms versus moving to the sole donor**. Joint and Local agreed on those stays.

**W3 — Transfer.** Copying the donor preserves the native prefix. Our packed-transfer estimate was 0.7 ms over NVLink for 1,000 tokens. On 16 protected stays the whole donor was beyond the native prefix. Assuming 95 ms saved on each gives 16 × 95 / 41,148 = **0.037 ms per turn before transfer costs**. The full copy-and-verify action remains unmeasured.

**W7 — Donors.** We use the first 2,048 tokens of the newest tool response when it contains at least 32 more tokens. Verification uses the rendered prompt’s final 32 tokens as anchors. A completed same-issue span qualifies when its tokens match, its preceding context differs, and it lies beyond the worker’s usable prefix. Prefix blocks and donor spans have separate LRU caches.

**W6/Q6 — Evictions and donors.** Evictions were frequent at 32K. Enlarging both caches barely changed subsequent exact-prefix hits (84.470% → 84.485%) and preserved the same 147 moves. Prefix loss below is what following the remote donor would forgo.

| Tokens per cache per replica | Completions evicting prefix blocks | Turns with any / remote donor | Prefix loss, median / p90 / max (tokens) |
|---|---:|---:|---:|
| 32,768 | 10,235 | 310 / 196 | 128 / 2,288 / 7,616 |
| 192,000 | 0 | 309 / 195 | 128 / 2,387 / 7,616 |

**W4/Q4 — Load.** At 16 requests/s, the apparent ContractNLI effect varied with run order and warm-up. At 21.6 requests/s, we warmed both GPUs, counterbalanced policy order across eight paired seeds and disabled exact-prefix reuse for every policy. Mean service fell from 83.7 to 79.8 ms and queue wait from 218.3 to 162.9 ms, accounting for most of the **19.5% lower mean TTFT**. A separate quality check found label accuracy fell from 44.9% to 40.8% with verification.

OpenHands TTFT under load remains unmeasured. With only 147 moves in 41,148 turns, we expect a smaller direct mean effect. Holding measured service times fixed, 22 of 24 timed sole-donor moves would still help with 50 ms of extra donor wait, versus 10 with 100 ms. Workload-wide tail latency depends on how those moves change queues.
