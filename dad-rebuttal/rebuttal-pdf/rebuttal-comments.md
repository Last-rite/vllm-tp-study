# Comments to post with the rebuttal (overflow from the one-page PDF)

Paste each block as a separate OpenReview comment under the matching reviewer. IDs (G1–G4, W, Q) match the PDF.

---

## To Reviewer eGaQ — W7, Q7: donor mechanism (full specification)

- **Span.** A donor candidate is the first 2,048 tokens of the newest tool result in a prompt. The tool result must leave at least 32 further tokens, which serve as the verifier's anchors.
- **Matching.** Spans are matched by content hash; identical text under an identical preceding context is one donor. A donor becomes visible when the turn that produced it completes. On a replica, a donor is eligible only if its whole span lies after that replica's usable exact prefix.
- **Eviction.** The exact-prefix cache is LRU over 16-token blocks (32,768 tokens per replica; among blocks accessed together, deeper blocks are evicted first, so a child never outlives its parent). The interior directory is a separate LRU of 16 donor slots (32,768 / 2,048). A hit or a completed verification refreshes a donor; evicting it also clears its verification history. Both caches reset at the start of each four-issue replay group.
- **Why 32K + 32K.** The cap gives a replay of our size the cache pressure that many concurrent sessions create, and matches the 32.8K cap of the paper's Table 1. G3 shows the result does not depend on it: at 192,000 + 192,000 tokens (93 donor slots), 0 of 41,148 actions change, and the token-weighted hit rate moves from 84.470% to 84.485%. The 3 disagreements whose geometry changes still save 103–122 ms when retimed on GPU.

## To Reviewer eGaQ — W3, Q3: KV transfer as a fifth action

- **Cost.** Packing the reusable rows of a 1,000-token passage and copying them takes about 0.7 ms over NVLink and 2.6 ms through host memory, against about 23 ms to recompute them. Copying rows one at a time is about 500× slower (45 ms vs. 80 µs for 64 tiles), so the action needs packed transfers.
- **Score.** The dispatcher prices it like the other actions: d_native + t_xfer − g_native.
- **Bound on our panel.** On 16 of the 23 stays, the whole donor span lay after the native prefix, so transfer could add reuse without giving up that prefix. If each such stay gained the same-replica saving we measured on agent turns (about 95 ms), transfer adds at most about 0.04 ms per admitted turn over Joint. On the 24 sampled moves, transfer would gain little over moving, because a move gave up a median of only 112 tokens (none on 6 of 24). Transfer therefore complements placement rather than replacing it.

## To Reviewer eGaQ — W2, Q2: TP=2 with verified reuse (full table)

Single-request prefill on the same two H100s (24 SQuAD episodes; ms). The TP=2 executor uses one extra all-reduce per verification, issued eagerly (outside CUDA graphs).

| Reusable passage | 1 GPU, fresh | 1 GPU, verified | TP=2, fresh | TP=2, verified |
|---|---|---|---|---|
| 512 | 28.5 | 21.8 | 25.4 | 28.0 |
| 1,024 | 44.1 | 23.8 | 34.3 | 28.6 |
| 2,048 | 83.8 | 29.0 | 58.8 | 31.2 |
| 4,096 | 185.0 | 42.9 | 119.8 | 37.9 |

Once reuse removes most upper-layer work, the extra collective outweighs the remaining compute; TP=2 with reuse is faster than one GPU with reuse only at 4,096 tokens. Verified reuse preserved the first token equally often under TP=1 and TP=2 (19 of 24 episodes). These are single-request latencies; our CPU serving simulation (paper §5) still gives TP=2 the higher throughput at 8B (1.03 vs. 0.84 sessions/s). The paper's Table 1 shows settings where replicas are preferred: at 1.7B, once documents overflowed the caches, affinity-routed replicas cut median TTFT by up to 1.46×, and over a network interconnect replicas were 1.3–2.2× faster.

## To Reviewer eGaQ — W5, Q5: 1.7B

We used 8B because the executor, the verifier threshold τ and the timing receivers are calibrated for it. The guard compares exact-prefix tokens forfeited with donor rows gained; both scale with the model's per-token cost, and G3 shows the crossover tracks donor length at every span (512–4,096). Its tightness also depends on acceptance and on the share of upper layers, which must be measured; we will recalibrate τ for 1.7B and repeat the Fig. 1 timing.

## To Reviewers eGaQ (W4, Q4), DrPw (Q1), Uuus (Q1), ZSxK (Q1): load pilot details

- Setup: one job with 2 H100s; open-loop Poisson client; Dynamo 1.6.0 SelectionService as native router; FIFO workers measured to the first token; all 1,037 question-first ContractNLI validation requests (61 contracts). Local capacity was calibrated on disjoint contracts (23.95 rps), so 90% load is 21.6 rps. 8 seeds in two complete 4×4 Latin squares; every request completed; release lateness p99 ≤ 1.8 ms.
- Scope. Question-first ContractNLI prompts share at most one 16-token block, so the exact prefix is 0 on both workers in every arm. The pilot therefore tests donor visibility under load, not the forfeited-prefix trade-off, which G3 and Fig. 1 cover. With no cached prefix, ordinary prefill also takes the mask-free attention path, so the receiver timing effect isolated by the paper's same-replica control cannot bias this comparison.
- Seed-paired Joint − Local at 90% (mean, t interval, seeds where Joint was lower): p50 −44 ms (−58, −29) 8/8; p95 −147 ms (−269, −24) 8/8; mean −59 ms (−95, −23) 8/8; p99 −30 ms (−175, 115) 4/8.
- A queue-aware variant (with the W_w term) reached p50/p95/p99/mean of 221/679/822/279 ms. It lowered p99 against Joint in the first square (4/4) but not in the second (2/4), and it verifies less, which costs median latency (+29 ms). We therefore claim no p99 improvement for either rule.
- Overload with every donor on one GPU (ZSxK Q1). To stress this case, we also ran a CPU discrete-event simulation driven by the measured H100 prefill times, with every donor on one GPU. Following donors blindly put 61% of the work on that GPU and its queue grew without bound; with the wait term W_w the dispatcher kept a 50/50 split with a bounded tail.
- At 50% and 75% load (one seed each), queues are short and Joint's p95/p99 were 35–56 ms worse than Local's; this single-seed difference is not established.
- Limits: the cost model fitted on agent traces over-predicted the saving on this workload (34.0 vs. 14.1 ms; r = −0.73). Verified reuse lowered ContractNLI label accuracy from 44.9% to 40.8% (McNemar exact p = 0.015; labels agree on 81.3%), because the donor's document KV was computed after a different hypothesis. This marks the method's boundary: reuse suits spans whose preceding context matches, as in agent tool outputs. Dense accuracy is itself weak on this readout (44.9% against a 56% majority class; §4.7 of the paper already reports contract accuracy below three-way guessing). On OpenHands, verified prefill gave the same first token as ordinary prefill on 40 of 41 timed moves and the same tool action on 35 (§4.7).

## To Reviewer DrPw — W2: Nebula

At the pinned upstream commit, Nebula's distributed path supports none of the dense models our executor runs: it targets MoE and linear-attention models (Qwen3.5 MoE, Ring Linear, KimiLinear), not dense Qwen3-8B. Its distributed topology needs three GPUs (two prefill workers and one decode worker) and a CUDA 13 runtime, beyond our two-GPU allocation. We therefore report a missing comparison, not a measured loss. The two systems answer different questions: Nebula moves and assembles position-independent segments across nodes; we keep data in place and decide which replica and which prefill mode serve a request when its prefix and its donor sit on different replicas. Our pricing of the forfeited prefix also governs a system that can move KV, and transfer enters our dispatcher as a fifth action (eGaQ W3). A fair test needs a model both systems support, three GPUs with the same decode path on our side, and the CUDA 13 runtime.

## To Reviewer DrPw — W1 and W3: more detail

- **Same-stack retime (G1).** The submitted 0.244 ms timed its numerator on an older software stack; retimed on the stack used for the baseline panel, the saving is 0.308 ms per admitted turn (95% CI 0.268–0.348), 0.45% of the 68.24 ms mean Local prefill (approx. 0.36–0.56%).
- **More attempts and donors.** In our OpenHands replay, placement changed on 0, 2.98 and 7.47 of every 1,000 turns in issues with 1, 2 and 8–10 attempts. In a held-out sample of independent SWE-agent retries (Nebius release; 600 issue pairs, 18,888 admitted turns) only 3 turns held a 2,048-token donor and 1 disagreed with Local, below our sealed GPU threshold, because its tool outputs rarely reach 2,048 tokens. The benefit is specific to workloads with long tool outputs shared by sibling attempts.
- **Shorter spans.** At 512-token spans the same replay has 542 donor rows (310 at 2,048) and 205 Joint–Local disagreements (147 at 2,048), and no decision changes direction. With nothing forfeited, verification then saves about 27 ms per request (114 ms at 2,048).
- **Where donors arise.** Interior reuse is common once agents fit a context limit. In a CPU replay of 1,500 SWE-agent trajectories, an 8K or 16K sliding window left 25–26% of prompt tokens reusable only by non-prefix reuse, and SWE-agent's own elision of old observations left 27% (71% of steps had at least 512 such tokens); without a limit it was 0.9%, consistent with the census above. These donors come from the session itself, so whenever load balancing places a session's next turn on another replica, they become exactly the remote donors our dispatcher prices.
- **QuALITY.** The 0.93 ms loss came from donors covering only 29% of the prompt (69% on contracts). Coverage is visible before dispatch; a coverage check derived retrospectively on QuALITY turned its estimate positive (+0.051 ms), and we will validate it on held-out data.
- **Fits and the guard.** The 16 development examples only fit the cost model; every reported number is measured on held-out issues, contracts or articles, and the veto margin is the development leave-one-out error. The guard's threshold is not fitted: it follows from the pricing argument (§3.3) and is confirmed at four spans (G3). Over all 41,148 turns the guard and the learned policy differ on 9 decisions, while both differ from Local on 147. On ContractNLI the fitted model over-predicted the saving (34 vs. 14 ms), so we credit donor visibility and the guard rather than the learned ranking, and we will validate on an independent trace with enough donors.

## To Reviewer ZSxK — W1: scalability

The decision does not depend on there being two GPUs. With R replicas the dispatcher scores at most 2R actions, so its CPU cost stays near the 15 µs median we measured. Our course allocation caps jobs at two GPUs, so we replayed the same 41,148 OpenHands turns on CPU with 2, 4 and 8 replicas, keeping the workload generator, per-stream dependencies and per-replica cache fixed:

| Replicas | Cache per replica (prefix + interior) | Turns with an eligible donor | Donor on another replica | Guard moves (% of turns) | Exact-prefix hit |
|---|---|---|---|---|---|
| 2 | 32,768 + 32,768 | 310 | 62% | 0.34% | 84.47% |
| 4 | 32,768 + 32,768 | 314 | 84% | 0.50% | 84.50% |
| 8 | 32,768 + 32,768 | 332 | 90% | 0.57% | 84.48% |

More replicas make an existing donor more likely to sit on another replica, so the decision our dispatcher makes becomes more frequent (guard moves +66% from 2 to 8 replicas). Holding total cache fixed instead (16,384 and 8,192 tokens per replica at 4 and 8) gives the same move rates, while the exact-prefix hit at 8 replicas falls to 76.86%. These counts come from the CPU replay; each changed placement is the same kind of decision we timed on two H100s (G1).
