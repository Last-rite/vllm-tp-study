# Joining the two stories: TP=2 vs two copies when agent sessions use KV reuse (CPU simulation, 12/03)

Code: `analysis/kv_serving_sim.py` (simulator) and `analysis/kv_serving_sim_plot.py` (tables, figure) →
`results/analysis/kv_serving_sim/{runs.csv,summary.json,meta.json}`, `figures/kv_serving_sim.pdf`. 400 runs,
about 2 minutes on 18 CPU processes.

## Question

The TP study says TP=2 beats two copies at 8B and ties near 1.7B. P1 adds prefix caching. The KV-reuse work says
reuse pays for long spans, and the truncation replay says agent sessions with a context limit produce exactly
those spans. Put together: **when two H100s serve agent sessions, does KV reuse change which deployment wins,
and how much do routing and cache size matter?**

## Model

**Workload**
- SWE-agent sessions: 1,500 trajectories, 39,725 steps.
- Each prompt is rewritten by an 8K sliding window. Old-output elision (`elide_5`) is also run and gives the same picture.
- Sessions arrive as a Poisson process.
- Between steps the agent runs its tool for an exponential think time, mean 2 s. Output length is the logged reply (median 77 tokens).

**Engine** (per server, iteration-level continuous batching with chunked prefill, 8,192-token budget, ≤256 sequences)
- iteration time = T0 + max(prefill/decode compute, weight + KV reads) + all-reduces.
- All coefficients come from our H100 measurements:
  - decode refit: T0 0.87 ms, 2.78 TB/s, 11.9 µs per all-reduce;
  - prefill fit on 256–16K-token runs: 8B is 22.6 µs/token on TP=1 vs 14.1 on TP=2, plus an attention term.

**KV cache** (measured vLLM capacities)
- Per 8B copy: 393K tokens. TP=2: 908K tokens. The 1.7B and 4B capacities are measured too.
- Finished steps stay cached (LRU) until running requests need the memory.

**Reuse cost**
- Reused rows run the 5 gate layers, plus 15% recompute in the upper layers.
- Plus K re-rotation (memory traffic) and 1 ms fixed per request.
- This assumes reuse is integrated into a batched engine, which does not exist yet.

**Routing for the copies**
- sticky (session affinity);
- random;
- sticky-unless-the-other-copy-is-less-loaded, using the metadata (19.8-row) or history (5.6-row) forecast error.

## Results (Qwen3-8B, 8K window)

| 0.5 sessions/s | Median TTFT | Mean step latency | Prompt tokens from cache |
|---|---:|---:|---:|
| TP=2, prefix cache (vLLM today) | 88 ms | 1.43 s | 62% |
| **TP=2 + KV reuse** | **25 ms** | **0.80 s** | 94% |
| 2 copies sticky, prefix cache | 125 ms | 1.82 s | 62% |
| 2 copies sticky + KV reuse | 37 ms | 1.13 s | 94% |
| 2 copies random + KV reuse | 48 ms | 1.27 s | 87% |

At 1.0 session/s:
- TP=2 with prefix caching alone is overloaded: 13.8 s per step, and only 37% of prompt tokens come from cache.
- TP=2 with reuse is still at 1.65 s per step, with 94% from cache.

**Sustained load**: highest session rate with mean step latency ≤ 2 s.

| Model | TP=2 prefix | TP=2 + reuse | Copies sticky, prefix | Copies sticky + reuse | Copies random + reuse | Copies load-aware + reuse (meta / hist) |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 0.60 | **1.03 (+72%)** | 0.54 | 0.84 | 0.59 | 0.79 / 0.79 |
| 4B | 0.83 | **1.29 (+56%)** | 0.86 | 1.14 | 0.89 | 1.09 / 1.08 |
| 1.7B | 1.70 | **2.16 (+27%)** | 1.74 | **2.16** | 1.73 | 2.07 / 2.07 |

With old-output elision instead of a window, the 8B numbers are 0.60 → 1.02 for TP=2 and 0.54 → 0.83 for copies.

## Findings

1. **KV reuse raises sustainable load more than any deployment or routing choice.**
   - +72% at 8B and +56% at 4B for TP=2.
   - The reason is a feedback loop. Without reuse, each step recomputes about a third of its prompt. That load causes queueing, running requests fill the KV memory, cached sessions get evicted, and even more must be recomputed: the cache share falls from 62% to 37% at 1 session/s.
   - Reuse breaks the loop: the cache share stays at 94% up to 1 session/s.
2. **Reuse does not flip the TP-vs-copies verdict; it widens TP=2's lead at 8B and 4B.**
   - TP=2's single pooled cache (2.3× a copy's) keeps every session's KV regardless of routing.
   - Copies need affinity and have smaller caches. With reuse, the cache matters more, so the bigger cache gains more.
   - The crossover stays near 1.7B, where TP=2 and sticky copies tie (2.16 vs 2.16), consistent with the TP study (0.95–1.02) and P1.
   - Past saturation, at every size, copies drain the backlog slightly faster (for example 25 vs 29 s per step at 4B, 2 sessions/s). Two independent GPUs have about 1.25× TP=2's total prefill throughput (22.6 µs/token each vs 14.1 for TP=2). This matches P1's 1.7B win under heavy load, but it applies only to overloaded operation.
3. **For copies, session affinity is the routing decision that matters.**
   - Random routing loses 30% of sustainable load at 8B (0.59 vs 0.84).
   - Load-aware switching does slightly worse than plain affinity (0.79), because moving a session discards its cache.
   - A more accurate row forecast (history vs metadata) changes nothing (0.79 vs 0.79; 1.08 vs 1.09 at 4B). So history's better absolute forecasts do not translate into a load-balancing gain here either. This agrees with every routing study so far.
4. **Sensitivity** (8B, mean step latency):

   | Setting | 0.5 sessions/s | 1.0 session/s |
   |---|---|---|
   | Pessimistic reuse cost (30% recompute, 5 ms fixed), TP=2: reuse vs prefix | 0.91 vs 1.43 s | 3.2 vs 13.8 s |
   | Optimistic (5%, 0.5 ms), TP=2 + reuse | 0.76 s | 1.39 s |
   | Think time 8 s instead of 2 s (everything saturates earlier), TP=2: reuse vs prefix | 0.76 vs 1.21 s | – |

   - The pessimistic setting still roughly doubles the sustainable load at 1 session/s.
   - Longer think times mean more concurrent sessions, so caches come under pressure sooner; the ordering of systems is unchanged.

## Measured check: reuse on TP=2 (step N49, job 515429, 12/03)

The simulation assumed reused work gets the same TP=2 speedup as ordinary prefill. To test that,
`harness/kv_tp2.py` splits Last-rite's sparse executor over the two GPUs:
- attention heads and MLP split across GPUs, two NCCL all-reduces per layer;
- donor KV sliced by KV head;
- the gate's score summed with one all-reduce, so both GPUs keep identical rows;
- the per-row sync bug removed.

It then times the same code on one GPU. The run used the same 24 episodes as N46, with one warm-up and 3 timed calls each; analysis is in `analysis/kv_tp2_analysis.py` → `results/analysis/kv_tp2/`, figure `figures/kv_tp2.pdf`.

| Passage L | Dense TP=1 | Dense TP=2 | Gate TP=1 | Gate TP=2 | Saved TP=1 | Saved TP=2 | TP=2 speedup, dense / gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 28.5 ms | 25.4 | 21.8 | 28.0 | +24% | **−10%** | 1.12× / 0.78× |
| 1024 | 44.1 | 34.3 | 23.8 | 28.6 | +46% | +17% | 1.29× / 0.83× |
| 2048 | 83.8 | 58.8 | 29.0 | 31.2 | +66% | +46% | 1.43× / 0.93× |
| 4096 | 185.0 | 119.8 | 42.9 | 37.9 | +77% | +68% | 1.54× / 1.13× |

**Correctness**
- Both GPUs chose identical rows in every call.
- TP=1 vs TP=2 logits differ by 0.39 (median), max 0.81, on logits of ~22. That is BF16 summation order; the top token agrees in 97% of checks.
- On CPU in FP32 the difference was 3e-5, and the TP=1 path reproduces Last-rite's `Reference.sparse` exactly.
- First-token agreement with HF dense is the same on both TP sizes (gate 79% / 79%). This prompt set has no answer cue, as in N46.

**Findings**
1. **Without the sync bug, the gate in the timed path costs only 0.3–0.8 ms over reuse with the mask given.**
   - On TP=1 reuse saves 24% / 46% / 66% / 77% at 512 to 4,096 tokens. N46 had measured −2% to +53% with the bug.
   - This confirms the fix projected in `KV_ANALYSIS_2026-12-03.md` §3.1.
2. **At batch 1, reuse gets almost no TP speedup.**
   - The upper blocks then process only ~140 active rows, so they are bound by kernel launches and communication latency, not compute.
   - On TP=2 they take ~22 ms against ~16 ms on TP=1. That is about 6 ms over 62 all-reduces, roughly 100 µs per eager NCCL all-reduce (vLLM's in-graph custom all-reduce takes 11.9 µs).
   - So TP=2 still saves 17–68% from 1K tokens, but less than TP=1, and it is slower than dense at 512.
3. **What this means for the simulation.** Its assumption is right for prefill-sized work: dense TP=2 speedup grows to 1.54× here, close to vLLM's 1.6×. It is wrong for a single request's handful of reused rows in an eager HF executor.
   - In a batched engine, many requests' active rows share each iteration and the all-reduce is a graph kernel, so the truth lies between these two cases.
   - Pessimistic rerun: reused-row work on TP=2 is charged at the TP=1 rate, i.e. no TP gain. Sustained rates (sessions/s at mean step latency 2 s, 8K window):

     | Model | TP=2 prefix | TP=2 + reuse, no TP gain | TP=2 + reuse (default) | Copies sticky + reuse |
     |---|---:|---:|---:|---:|
     | 8B | 0.60 | 0.91 | 1.03 | 0.84 |
     | 4B | 0.83 | 1.26 | 1.29 | 1.14 |
     | 1.7B | 1.70 | 2.12 | 2.16 | 2.16 |

     The ordering holds: TP=2 + reuse still beats copies + reuse at 8B and 4B, and reuse still adds 52% to TP=2 at 8B.
   - These runs are in `runs.csv` with `sens = {"tp2_reuse_no_gain": true}`.

## What this lets the paper say

One consistent story across all parts:
- TP=2 wins at 8B because decode is memory-bound and TP halves the weight reads (TP study).
- Its pooled cache also beats two split caches (P1).
- For agent sessions with a context limit, non-prefix KV reuse is the largest single gain: up to 72% more sessions at the same latency (truncation replay + this simulation).
- Reuse amplifies, rather than overturns, TP=2's advantage.
- Copies only catch up near 1.7B, and then only with session affinity. Smarter routing beyond affinity, including history-based forecasting, adds nothing.

## Caveats

- **Simulation, not a measurement.** Coefficients come from our runs, and the engine is modeled at iteration level without preemption, prefix-block sharing between sessions (except the system prompt), or scheduler details.
- **Reuse is modeled as part of a batched engine.** Our measured executor is batch-1 HF. The cost assumptions are an engineering target, bracketed by the sensitivity runs. N49 measured TP=2 reuse at batch 1, and the pessimistic no-TP-gain rerun brackets it.
- **Quality is not modeled.** The recompute fraction stands in for it. Agent-step quality is the GPU test proposed to Ian (`docs/KV_TRUNCATION_REPLAY.md`).
- **Workload assumptions.** Think-time distribution and Llama-generated trajectories. Sustained-rate values depend on the 2 s target, but the ordering holds at 4 s.
