# Where non-prefix KV reuse arises naturally: context limits in long sessions (CPU replay, 12/03)

Code: `analysis/kv_truncation_replay.py` → `results/analysis/kv_truncation/{summary.csv,summary.json,gpu_candidates.csv}`,
figure `figures/kv_truncation.pdf`. CPU only. Runtime about 1 minute.

## Question

Exact prefix caching (vLLM) reuses KV only up to the first token that differs from a cached prompt. Long chats
and agent sessions must fit a context limit, so applications rewrite the history: they drop old turns, elide old tool
outputs, or replace them with a summary. After such a rewrite the rest of the history is unchanged text, but it
follows different preceding text, so the prefix cache misses it. Only position-independent reuse (CacheBlend-style
reuse with selective recompute, our method) can serve it. How many tokens is that on real sessions?

## Setup

- **Sessions**
  - 1,500 SWE-agent trajectories (nebius/swe-agent-trajectories shard 0, seeded sample; Llama-3.1 agents; ≈40K generation steps).
  - All 59,857 WildChat conversations in shard 0 (real users; ≈172K assistant turns).
- **One request per generation step.** The prompt is the session's earlier messages, rewritten by a context policy:
  - `window_W`: sliding window. SWE keeps the system prompt and issue pinned. Each step keeps as many of the newest messages as fit in W tokens.
  - `compact_W`: when over W, drop the oldest messages until under W/2 and insert a new 500-token summary after the pinned head. This is cache-friendly by design: the prompt changes only at compaction events.
  - `elide_5`: tool outputs older than the newest 5 become a short fixed placeholder (the "last N observations" history processor SWE-agent provides). No window.
  - `full`: no limit (reference).
- **Cache.** Every earlier step's sequence (prompt plus generated reply) in the same session is cached.
  - **Prefix** = longest common message prefix with a cached sequence, floored to 16-token blocks.
  - **Non-prefix** = later messages whose exact text is in the cache.
  - **New** = the rest.
- **Tokens.** Qwen3 tokenizer plus 5 template tokens per message. Message granularity.

## Results (share of all prompt tokens)

| Sessions | Policy | Prefix cache | **Only non-prefix reuse** | New | Steps with ≥512 non-prefix tokens | Non-prefix share of what prefix caching still computes |
|---|---|---:|---:|---:|---:|---:|
| SWE-agent | full (no limit) | 95.9% | 0.9% | 3.2% | 8.4% | 23% |
| SWE-agent | window 8K | 68.1% | **25.8%** | 6.1% | 32% | **81%** |
| SWE-agent | window 16K | 71.5% | **24.6%** | 3.9% | 21% | **86%** |
| SWE-agent | window 32K | 95.2% | 1.5% | 3.2% | 8.5% | 33% |
| SWE-agent | compact 16K | 92.7% | 2.6% | 4.7% | 10% | 36% |
| SWE-agent | compact 32K | 95.7% | 1.0% | 3.2% | 8.4% | 24% |
| SWE-agent | elide 5 | 67.5% | **26.8%** | 5.7% | **71%** | **83%** |
| WildChat | full | 86.2% | 0.1% | 13.7% | 0.0% | 0.6% |
| WildChat | window 4K | 81.1% | 4.6% | 14.3% | 1.2% | 24% |
| WildChat | window 8K | 86.1% | 0.3% | 13.7% | 0.1% | 1.8% |

The last column is an upper bound on how much of the remaining prefill work reuse could skip, before the gate recomputes any rows.

## Findings

1. **Agents with a sliding window or observation elision.** About a quarter of all prompt tokens (25–27%) are cached KV that the prefix cache cannot use.
   - That is 81–86% of the prefill tokens prefix caching still has to compute.
   - In 21–71% of steps the reusable span is ≥512 tokens: the regime where N46/N48 measured 43–77% time savings with unchanged answers on SQuAD.
   - Spans are long. On rewritten steps the median non-prefix span is 3.8K tokens (8K window), 12.6K (16K window) and 2.0K (elision).
2. **Cache-friendly compaction mostly avoids the problem** (2.6% at 16K), because the prompt changes only once per compaction.
   - Compaction has a cost: it calls the model for a summary and loses detail.
   - So reuse is what lets a system keep a sliding window or elision without losing caching.
3. **Even without any limit, agents repeat themselves.**
   - 8.4% of SWE-agent steps contain ≥512 tokens of a tool output identical to an earlier one: the agent reran the same command.
   - That is 23% of the tokens prefix caching computes.
4. **Human chat rarely hits a limit.**
   - Only 2.0% of WildChat conversations exceed 4K tokens (0.1% exceed 8K).
   - When one does, 67–78% of the affected prompt becomes reusable only by non-prefix reuse, but over all traffic it is 0.3–4.6%.
   - This confirms the 12/01 recurrence study: human chat is prefix-shaped. Non-prefix reuse matters for machine-built context (agents, RAG), not ordinary chat.

## Caveats

- These are token counts, not time, and an upper bound: the layer-5 gate recomputes rows that drift. Our time measurements stop at ~4.2K-token prompts and SQuAD passages.
- The policies are standard designs, but which one a given deployment uses varies. The agent trajectories are Llama-3.1 SWE-agent runs, replayed as if served by one model.
- One shard of each dataset. Message granularity (no partial-message matches). Cache capacity is assumed large enough for one session.

## Proposed GPU follow-up (for Ian)

`gpu_candidates.csv` lists up to 400 steps per (dataset, policy) with a ≥512-token reusable run and a prompt ≤16K
tokens (session key = parquet row and instance id, or WildChat conversation hash; step = message index).

Suggested experiment: rebuild prompts for ~32 SWE-agent steps under `elide_5` and `window_8192` (prompts ≈7–8K), plus a few WildChat `window_4096` steps.
- **Donor KV:** the cached previous-step sequence.
- **Reused rows:** the pinned head plus exact prefix, and the non-prefix messages re-rotated to their new positions. New rows are fresh.
- **Measure:** dense vs reuse at the length-normalized gate (and reuse-all), with paired timing.
- **Quality:** the generated next action (first 32–64 tokens, greedy) vs dense.

Prerequisites:
- Fix the per-row sync in `Reference.sparse` (in-path gate), or run with the mask given. Its cost grows with length (45 ms at 4K).
- Check that 8K prompts fit the HF executor's memory.

Hypothesis to test: quality should hold better than multi-passage RAG (2Wiki), because only far-back context changes and the recent turns around each reused row are identical.
