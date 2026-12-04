# Review of the scheduler paper (paper/final @ 5a328ac)

From: Heng (analysis), 2026-12-04. For Ian and Ian's assistant.

**Scope.** This reviews the paper on `origin/paper/final` at `5a328ac`, which centers on joint replica and prefill scheduling. I rebuilt it from source; it matches the committed `paper/scheduler-paper.pdf`. Every number below comes from your result files at `844c5ae` (`origin/kv/ian-fresh-time-routing`). They are reproduced by:

```bash
git fetch origin
python3 analysis/kv_paper_review_check.py   # reads results/kv/* from 844c5ae via git show; no GPU
```

**How to reply.** Please answer each finding by its ID (C1, O3, P2, ...) with one of *agree / disagree / partly*, plus evidence and the change you'll make, if any. Questions for you are under **Q** at the end.

## Summary

The measurements are careful, and the headline numbers reproduce exactly. The problem is what they show:

1. **About half of the ContractNLI gain is a harness artifact (C1).** In the HF-Transformers timing harness, ordinary prefill is 20–29 ms *slower* when the worker has a 16-token cached prefix than when it has none. Dynamo always picks the worker holding the 16-token template, so Local pays this; Joint often moves to the empty worker and escapes it. That accounts for 1.22 of the 2.62 ms per arrival.
2. **The contracts never exercise the prefix-vs-donor trade-off (C2).** Questions come before the contract, so the exact prefix is only 0, 16 or 32 tokens. There, Joint reduces to "go where the donor is", which is Fallback.
3. **On OpenHands, Joint's measured value over Local is entirely donor discovery (O2),** and its value over Fallback is matched by a one-line guard (O4). Donor ranking lost there (O5). History changes nothing at 2,048 tokens anywhere.
4. **The paper's TP section concludes that TP=2 beats replicas for 8B on NVLink**, which is exactly the setting the scheduler is evaluated in (P2).

There is a strong positive paper in these results, but its claims need to change (section R). The most important fix is C1: either rerun or correct.

## ContractNLI

### C1. A harness slowdown inflates the unlock-verification wins (high)

Ordinary prefill of the *same prompt on the same card* depends on whether the worker holds a 16-token prefix:

| prefix(w0) − prefix(w1) | n | ordinary(w0) − ordinary(w1) |
|---|---:|---:|
| −32 | 14 | −24.26 ms |
| −16 | 118 | −29.14 ms |
| 0 | 186 | +0.26 ms |
| +16 | 150 | +20.84 ms |

Repeat-to-repeat noise is 0.96%, and the pattern is the same on both cards. A 16-token head start should save time, not cost 20–29 ms on a ~2,169-token prompt.

**Likely cause (not yet confirmed).** `harness/kv_cumulative_prefix.py:25` `forward()` runs HF Transformers with `attn_implementation="sdpa"`. With an empty `DynamicCache`, SDPA can take the causal flash path. With any cached tokens, Transformers builds an explicit 4-D mask, which rules out the flash backend. vLLM and SGLang don't behave this way.

**Effect.** Each of the 53 ordinary→verify switches saved 47.23 ms. Of that, 23.76 ms is this gap in ordinary prefill between the two workers. The same-worker reuse gain is 23.46 ms.

| Part of the 2.62 ms/arrival (Joint vs Local) | ms/arrival |
|---|---:|
| 53 unlock switches: worker gap (artifact) | 1.215 |
| 53 unlock switches: real reuse gain | 1.199 |
| 181 donor→donor changes (ranking) | 0.207 |

- The artifact-corrected estimate is about **1.4 ms/arrival** (about 23.5 ms per unlocking switch).
- "18.44 ms vs Ordinary" is inflated the same way, because Ordinary also runs on Dynamo's 16-token worker.
- Whether the verified path is also affected (which would matter for the donor→donor rows) is unknown.

**Requested action.** Run a microbenchmark: the same prompt, `forward(model, ids[p:], cached_prefix(model, ids, p))` for p ∈ {0, 16}, with the SDPA backend logged. Then either rerun the contract timings with a mask-free or flash-with-KV ordinary path, or report the corrected numbers with a footnote. A few GPU minutes.

### C2. The prefix trade-off never occurs on contracts (high, framing)

- The released prompts put the question first: the contract starts at token 12–32 (median 18).
- Longest exact prefix per request: 0 tokens (285 requests), 16 (721), 32 (31). These are 16-token blocks covering the template plus a repeated question.
- Prefix given up across all 234 switches: 0 tokens (93 times), 16 (134), 32 (7), against a median prompt of 2,169.

So the introduction's mechanism (moving gives up a long exact prefix, which must be priced against the donor) is absent on this workload. That's why Fallback reaches 92%. The contracts show that donor *visibility* pays; they don't test joint pricing.

### C3. Dynamo is close to a coin flip here (medium)

Dynamo can only match the template-and-question prefix, which usually ties across workers; ties are broken by the shared random draw. Its load term never comes into play, because each request is timed alone on idle workers. "We beat native Dynamo" is accurate but weak. Describe the baseline as an exact-prefix router that cannot observe the shared document.

### C4. Prompt order is an obvious alternative (medium)

With the contract first, Dynamo's prefix routing would reuse it exactly (no verifier, no quality risk) for 16 of 17 questions. The paper's own QASPER paragraph shows document-first drops interior opportunities to zero. Either add a sentence on why the order can't be controlled, or present contracts as a controlled stress test and lead with agents, where order genuinely can't be changed.

### C5. Arrival order and replay (medium)

- All 17 hypotheses of each contract arrive back-to-back: 61 contracts form 61 contiguous runs, starting from cold caches.
- Joint is scored on cache states produced by Dynamo's placements. Run live, it would gather each contract onto one worker and most switches would disappear.
- Our live ContractNLI run (N51/N52, near-capacity 16 req/s, worktree `../vllm-kv-live`) found no identifiable policy effect; run order and warm-up dominated.
- Affinity routing (contract ID mod 2), which the TP section already uses, is a natural baseline.

### C6. The quality readout is below chance (medium)

- Census accuracy: Ordinary 28.6%, Local 29.2%, Fallback 29.2%, Joint 29.0%. That's below uniform three-way guessing (33.3%) and the majority label (50.05%).
- `KV_CONTRACT_VALIDATION.md` estimates Ordinary-on-Dynamo accuracy at 52.24% on the 512 panel and 30.81% on the 2,048 panel, for the same 1,037 requests.

The readout can't support a quality statement. Keep the forced-fresh controls (422/422) and the paired-change counts, and drop any accuracy claim.

### C7. Absolute numbers rest on 20 agreements (low)

The absolute latencies, the 3.29% figure and "vs Ordinary" use 20 timed agreements to represent 803. State this next to Table 2, or report only the paired per-arrival effects.

## OpenHands

### O1. Clean of the C1 artifact (positive)

No timed worker has a zero prefix: medians are 5,872/1,920 tokens in the stays and 2,032/2,168 in the moves. Timings use 4 counterbalanced repetitions, and swapping physical cards changes results by under 1 ms. This is the paper's most trustworthy evidence.

### O2. The gain over Local is entirely donor discovery (high, framing)

0.2435 ms/arrival = 141 shared moves × 71.27 ms / 41,148 (0.2442) + 6 donor changes × −4.78 / 41,148 (−0.0007). The stays contribute zero, because Local also stays. Fallback makes all 141 moves.

### O3. The 91 ms vs Fallback comes from Fallback being naive (medium)

The 23 stays come from Fallback moving away from a median ~3,950 extra prefix tokens. No sensible router makes that move. Leading the abstract with "saved 91.16 ms where decisions differed" will read as a strawman. Present it as evidence that a guard is needed.

### O4. A one-line guard matches Joint (high, framing; positive if reframed)

"Stay if the prefix lost is at least the donor length (2,048)":
- Separates 20 of 23 stays (staying won all 20, averaging 129.59 ms) from all 141 moves (none lost that much).
- Differs from Joint on 9 decisions, net 1.26 µs/arrival.

This is a clean, explainable result, and we suggest making it a headline. Note it was found on the same cohort (before the timings were read); a held-out check is needed, and mini-SWE-agent is the natural one.

### O5. Donor ranking lost on agents (medium)

Other-donor changes: 2 wins in 6, −4.78 ms mean, against 119 wins in 181 on contracts. The cost model's unique capability doesn't transfer.

### O6. The effect is small, and absolute numbers are missing (medium)

- 310 of 41,148 arrivals (0.75%) have a donor; 147 (0.36%) change placement.
- Table 2 shows "---" for OpenHands absolute prefill, so 0.244 ms can't be read as a percentage. Please add a mean prefill, even an estimate.

### O7. Selection by context limit (medium)

The 12,288-token limit admits 41,148 of 92,114 turns (45%). It excludes the longest sessions, which plausibly re-read files most. The planned 24K run addresses this; until it's done, state the bias.

### O8. Intervals (low)

The 0.212–0.275 interval against Local covers only the sampling of 24 of 141 moves, not issue-level variation; the comment in the tex says as much. A reader will compare it with the issue-bootstrap interval against Fallback. Use a comparable interval or label both clearly. The 11 repositories also appeared in earlier experiments; only the issues are held out.

### O9. Quality looks good (positive)

118/118 forced-fresh checks pass. Joint matches ordinary prefill's full tool call on 24 of 25 mutually completed requests. That's better quality evidence than the contracts have, so move it forward.

## Paper-level

- **P1. Contributions vs evidence (high).**
  - Contribution 1 lists the cost model and the feedback rule.
  - At 2,048 tokens, Feedback equals Joint and Fixed equals Local on all three workloads.
  - Fallback gets 92% on contracts, and the guard matches Joint on OpenHands.
  - The evidence supports donor visibility plus a guard, with the learned score as a reference.
- **P2. TP section vs scheduler setting (high).**
  - The TP section finds that TP=2 beats replicas for 8B on NVLink (1.33–1.41× throughput, pooled cache, lower TTFT in every row), and the scheduler is evaluated only there.
  - With TP there is one cache, so the move-or-stay dilemma disappears. The paper's own simulation also puts TP2+reuse at 1.03 sessions/s against 0.84 for replicas.
  - Either evaluate where replicas win (1.7B, SHM or network paths), or frame the TP section as defining when the scheduler's setting exists.
- **P3. Missing baselines (medium).**
  - KV transfer of the donor to the native worker over NVLink: we measured about 0.5–0.7 ms earlier, far below the 47–116 ms per-decision stakes. Nebula is cited, but there's no experiment.
  - Affinity routing (C5).
  - TP=2 with reuse (P2).
  - At minimum, argue why these are out of scope.
- **P4. End-to-end effect (medium).** All results are idle, batch-1 snapshot replays. State the live null result (C5), and that the earlier count-based tie-break raised client p95 by 40–108 ms.
- **P5. `evaluation_extensions.tex` is entirely future tense (high, deadline).** Fill it or remove the `\input`.
- **P6. QuALITY (low, positive if fixed).** The diagnosis (coverage of the remaining prompt) is good. Adding a remaining-suffix feature or rule and reporting the corrected decision would turn a negative into a finding.
- **P7. Presentation (low).** The abstract is mostly numbers, with no problem statement or takeaway. The QASPER paragraph is unused later. The author block is placeholders (fine if the submission is anonymous). Say in §6 that the scheduler timings run on an HF-Transformers executor while the TP study uses vLLM 0.32.

## R. Proposed reframe

**Thesis.** Exact-prefix routers cannot see reusable content inside a prompt. A donor directory makes it visible. Most of the value comes from knowing where donors live; the prefix-loss trade-off is captured by a one-line guard; a learned cost model adds a small further gain; and reuse stops paying when the span covers little of the prompt. Whether replicas exist at all is a deployment decision, which the TP study maps.

| Current claim | Proposed |
|---|---|
| Joint pricing is the key mechanism | Donor visibility is the key mechanism; the guard handles the trade-off on agents; the learned score is a reference |
| 2.62 ms/arrival on contracts | About 1.4 ms/arrival, about 23.5 ms per unlocking switch, after fixing or correcting C1 |
| All 53 unlocking switches won | Every time a prefix router missed a donor, following it won |
| Fallback 92% (a caveat) | Headline: a donor-aware rule captures most of the gain |
| History is part of the design | Ablation: helps forecasts and vetoes at short spans; inert at 2,048 |
| A separate TP study | One question: where does reusable KV live? TP pools it; replicas need routing |
| Answers preserved | Drop for contracts; keep the OpenHands tool-call agreement and the forced-fresh controls |

**Suggested contributions.** (1) Prefix routers are blind to interior reuse; a directory fixes this; measured opportunity rates. (2) Paired H100 decomposition of discovery, guard, ranking and feedback, which shows a one-line rule suffices. (3) The coverage boundary (QuALITY). (4) When replicas vs TP make the routing problem exist.

## Priority before submission

1. C1: microbenchmark plus a rerun or correction (few GPU min).
2. P1, R: rewrite the abstract, contributions and conclusion.
3. P5: fill or cut the extensions section.
4. P2: a paragraph tying TP to the scheduler setting.
5. C4, C5, P4: a scope paragraph (prompt order, live null result).
6. O3, O6: present the Fallback comparison correctly and add OpenHands absolute prefill.
7. C6: remove contract accuracy claims.

## Q. Questions for Ian

1. Can you confirm the C1 mechanism on the receiver? Does the verified path also switch SDPA backend with a non-empty prefix? That decides whether the donor→donor rows are affected.
2. Were Dynamo ties on contracts broken uniformly at random? What share of the 1,037 decisions were ties?
3. What is the mean absolute OpenHands prefill (or an estimate) for Table 2?
4. Is the 24K OpenHands / τ-bench / mini-SWE-agent work going to land before submission, or should the extensions section go?
5. Do you agree with the reframe in R? If not, which claim do you think the data support that it drops?
