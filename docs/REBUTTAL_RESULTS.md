# Rebuttal experiments: results so far (2026-12-09)

Plan: [REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md). Execution plan and rules:
[REBUTTAL_EXECUTION_PLAN.md](REBUTTAL_EXECUTION_PLAN.md). Every panel was sealed in Git before its
timing.

| Exp | Status | SU |
|---|---|---:|
| E1 | Done: 3 baseline jobs plus 1 same-stack numerator retime | 17.055 |
| E2 | CPU census done. Below the sealed GPU threshold, so the negative census is the result | 0 |
| E3 | Labeled pilot done: calibration + M1–M5 on 2 H100s ([protocol](REBUTTAL_E3_PROTOCOL.md)); 1 failed job (OOM) | 30.805 |
| E4 | CPU sweep done; GPU job 523432 (250 s) done | 6.944 |
| E5 | Feasibility finding: no common model, 3-GPU topology ([details](REBUTTAL_E5_FEASIBILITY.md)) | 0 |

## E1: what fraction of baseline service is the saving?

Inputs: the frozen handoff in `dad-rebuttal/` (from `kv/ian-fresh-time-routing` @ 3096ef5). The
rebuilt packet matches SHA-256 `c16d90d2…`. Code: [split/merge](../analysis/rebuttal_e1.py),
[numerator](../analysis/rebuttal_e1_numerator.py). Data: `results/rebuttal/e1/`.

- **Baseline (Local).** All 192 frozen requests ran in jobs 523444, 523448 and 523454 (8.833 SU).
  Each action was timed on both cards with 4 repetitions per card.
  - Every `summarize_e1.py` check passed: forced-fresh controls, accepted rows identical across
    cards, and two distinct H100s.
  - Deviation: the 6-minute course rule forced three allocations instead of one. Each allocation
    has its own pair of distinct H100s.
- **Stack drift found and fixed.** The two bridge requests were 15% and 43% slower than in the
  original allocation.
  - One of them ran on the same physical GPU as before. The receiver and packet hashes were
    identical, so the cause is the software environment.
  - The 53-request numerator panel was therefore retimed on this stack (job 523463, 8.222 SU,
    118 forced-fresh controls passed).
  - After the retime, the bridge requests agree within 0.4% (423.5 vs 422.9 ms; 157.3 vs 157.9 ms).

| Over 41,148 admitted requests | Same stack (primary) | Mixed stacks (archived numerator) |
|---|---:|---:|
| Mean Local prefill per request, stratum-weighted | **68.24 ms** (97.5%: 63.5–73.0) | 68.24 ms |
| Joint saving vs Local per request | **0.308 ms** (sampling 95%: 0.268–0.348) | 0.2435 ms |
| Saving as % of Local prefill | **0.45%** (approx. joint 95%: 0.36–0.56%) | 0.36% (0.28–0.44%) |

- The retimed panel reproduces the original pattern: stays save 161.5 ms (originally 116.2),
  shared moves save 90.2 ms (originally 71.3), and other-donor switches lose 5.6 ms (originally
  −4.8).
- Absolute times on this stack are about 1.35× the archived ones, but the ratio is stable.
- The conditional gains are large. Averaged over every admitted turn, the saving is about half
  a percent of baseline prefill, next to the reproduced 84.47% token-weighted prefix hit rate.

## E2: independent sibling attempts (Nebius SWE-agent)

[Protocol](REBUTTAL_E2_PROTOCOL.md) · `results/rebuttal/e2/`

- Census: 80,036 trajectories and 3,591 issues. 382 issues were excluded (truncation study 282,
  OpenHands 107). That leaves 641 development issues and 2,568 held-out issues; 3,004 held-out
  issue × configuration pairs have 2 or more attempts.
- Screened sample: 600 pairs (584 issues, 1,197 trajectories). Of 34,925 arrivals, 18,888 are
  admitted at 12,288. Only **59** turns hold a 2,048-token observation window. The 512-token
  discovery count is 4,838.

| Scenario | Admitted | Donor-eligible (issues) | Joint ≠ Local | Joint ≠ Guard | Guard ≠ Local | Remote-only donors |
|---|---:|---:|---:|---:|---:|---:|
| First attempt | 9,544 | 0 (0) | 0 | 0 | 0 | 0 |
| Two attempts | 18,888 | 3 (3) | 1 (0.05 per 1,000) | 1 | 2 | 2 |

The sealed rule needed at least 30 Joint ≠ Local disagreements across at least 15 issues, so no
GPU panel was drawn. The SWE-agent observations in this release rarely reach 2,048 tokens. The
result is a negative census, and per the plan no enriched replay is presented as this workload.
This supports the workload-specific reading in the plan's first decision row.

## E3: client latency under load (two-H100 pilot)

**What ran.** Code: [runner](../harness/rebuttal_e3_live.py), [report](../analysis/rebuttal_e3_report.py),
[report.json](../results/rebuttal/e3/report.json).
- **System.** One Slurm job with 2 H100s, an open-loop Poisson client, and Dynamo 1.6.0
  SelectionService in process. Each worker runs FIFO with a batch size of 1, measured to the first
  token.
- **Traffic.** All 1,037 question-first ContractNLI validation requests (61 contracts). Calibration
  used disjoint contracts: Local capacity 23.95 rps (job 523506).
- **Jobs.**
  - 90% load: 4 seeds × 4 arms in a Latin square (jobs 523513, 523523, 523530, 523534).
  - 50% and 75%: one seed, 300 requests (job 523538).
- **Integrity.** Every block completed every request, and no block was skipped.
  - Release lateness p99 was at most 1.8 ms, and router plus decision p99 was at most 1.0 ms.
  - About 11 observations per 90% block lie above the block's p99, so p99 is a pilot-level
    statistic.

**Client TTFT at 90% load (ms; mean over 4 seeds of each block's percentile).**

| Arm | p50 | p95 | p99 | Mean | Verified share |
|---|---:|---:|---:|---:|---:|
| Local (Dynamo) | 206 | 642 | 782 | 256 | 0.23 |
| Joint (submitted) | 175 | 526 | 788 | 218 | 0.49 |
| Queue-aware Joint | 195 | 573 | 693 | 237 | 0.31 |
| Queue-aware ordinary | 203 | 619 | 743 | 246 | 0.24 |

**Seed-paired differences at 90% (ms; t interval over 4 seeds).**

| Contrast | p50 | p95 | p99 | p99 per seed |
|---|---:|---:|---:|---|
| Joint − Local | **−31** (−51, −12) | −117 (−315, 81) | +6 (−206, 217) | −160, −38, +144, +76 |
| Queue Joint − Joint | +20 (−9, 49) | +48 (−21, 116) | **−95** (−158, −31) | −36, −104, −115, −123 |
| Queue Joint − queue ordinary | −8 (−20, 5) | −46 (−160, 67) | −49 (−171, 72) | −85, −71, +63, −105 |

**What this answers.**
- **The submitted Joint rule lowers the median, not the tail.** At 90% load it lowers median TTFT
  by 31 ms and mean TTFT by 38 ms, consistently across all 4 seeds. Its p99 is not distinguishable
  from Local: 2 seeds are better and 2 worse. At 50% and 75% (one seed), Joint's p95 and p99 are
  35–56 ms worse than Local's.
- **The rule needs a queue term at high load.** Adding the queue term trades median for tail. It
  lowers p99 relative to Joint in all 4 seeds (−95 ms) and raises p50 by about 20 ms (interval
  includes 0). Against ordinary placement with the same queue estimates, queue-aware Joint is lower
  in 3 of 4 seeds at p95 and p99, but the interval includes 0.
- **Verified service is much smaller than predicted on this workload.** Paired by request against
  ordinary runs of the same request in the same job (3,545 verified runs):
  - the actual saving is 14.1 ms on average (median 19.7; 10th/90th percentile −2.5 / 27.1);
  - the frozen scorer's predicted saving is 34.0 ms;
  - prediction and outcome correlate at −0.73;
  - 12.6% of verified runs were slower than ordinary.

  The scorer was fitted on agent traces with prefix context. It is miscalibrated for question-first
  documents with no prefix, which helps explain why verifying about half of the requests (Joint)
  did not cut the tail.
- **First token.** The first token of a verified run matched the ordinary first token of the same
  request in 80–85% of cases per block. This is a sanity count, not a task-quality metric.
- **Eviction.** Local and queue-aware ordinary had 7–16 verify decisions per block whose donor was
  evicted before the request ran. Joint had none.

**Limits.**
- Two GPUs with a batch size of 1 and a single output token.
- The workload is not the paper's OpenHands traces; it was chosen because it has dense in-request
  donors.
- 4 seeds at 90% and 1 seed at the lower loads.
- No four- or eight-GPU tails.

## E4: span length and cache capacity

Code: [sweep](../analysis/rebuttal_e4_sweep.py), [report](../analysis/rebuttal_e4_report.py),
[panel](../analysis/rebuttal_e4_panel.py) and [GPU report](../analysis/rebuttal_e4_gpu.py). Data:
`results/rebuttal/e4/`.

**CPU over all 41,148 admitted turns.** The setting of 2,048 tokens with 32,768 + 32,768 reproduces
the archived 310 donor rows and decisions exactly. A tool-response start is now kept whenever
span + 32 tokens fit; the original renderer kept one only when 2,080 fit.

| Setting | Span candidates | Donor rows | Joint ≠ Local (issues) | Joint ≠ Guard | Joint ≠ F | Change vs submitted |
|---|---:|---:|---:|---:|---:|---|
| 512, 64 slots | 5,807 | 542 | 205 (184) | 31 | 73 | +232 donor rows, +58 disagreements, none lost or flipped |
| 1,024, 32 slots | 3,661 | 394 | 164 (151) | 8 | 43 | +84 donor rows, +17 disagreements |
| **2,048, 16 slots (submitted)** | 2,854 | 310 | 147 (137) | 9 | 29 | — |
| 4,096, 8 slots | 1,741 | 190 | 91 (85) | 9 | 14 | −120 donor rows, −56 disagreements |
| 2,048 at 192,000 + 192,000 (93 slots) | 2,854 | 309 | 147 (137) | 9 | 28 | 0 actions changed; 8 geometry changes, 1 donor lost |
| 2,048 at 192,000 prefix + 32,768 interior | 2,854 | 309 | 147 (137) | 9 | 28 | same as the row above |
| 2,048 at 32,768 prefix + 192,000 interior | 2,854 | 310 | 147 (137) | 9 | 29 | identical to submitted |

- The fixed 16-slot supplement differs by at most 2 disagreements at any span.
- No 2,048 disagreement changes direction at any setting.
- Of the 53 timed OpenHands-final snapshots, 49 keep their geometry and actions under the large
  cache.

**GPU, job 523432.** This is service attribution with mean CUDA-event ms over 6 rounds (both cards).
Move − stay is verified prefill on the donor worker minus ordinary prefill on the native worker. A
positive value means moving is slower.

| Span | Local donor (no loss) | Forfeit / span ≤ 0.5 | Larger forfeit | Largest forfeit |
|---|---|---|---|---|
| 512 | −29, −26 | −28 (0.00), −24 (0.19) | +87 (2.72), +94 (3.41) | +287 (7.38), +140 (4.44) |
| 1,024 | −64, −55 | −60 (0.00), −52 (0.09) | +53 (1.36), +64 (1.70) | +255 (3.69), +110 (2.22) |
| 2,048 | −119, −111 | −119 (0.00), −107 (0.05) | −8 (0.68), +3 (0.85) | +195 (1.84), +46 (1.11) |
| 4,096 | −249, −213 | −230 (0.00), −217 (0.02) | −134 (0.34), −111 (0.43) | +99 (0.92), −76 (0.56) |

The same 8 requests appear at every span. The forfeited prefix divided by span is in parentheses.

- The verified saving scales with span: about 27, 58, 114 and 230 ms when nothing is forfeited.
- Across all four spans, moving switches from a gain to a loss when the forfeited prefix is close
  to one span length (0.7–0.9 × span at 2,048 and 4,096). That is the Guard's rule.
- There are 2 requests per cell, so this is a descriptive curve, not a fitted threshold. The region
  just above 1 × span is covered only at 2,048 (1.11).

**Large-cache rows.** The 8 donor rows whose geometry changes under 192,000 + 192,000 were retimed
with the new geometry. The 3 that are Joint ≠ Local disagreements still save 122, 112 and 103 ms
against Local. The other 5 are agreements, with 0 difference. Their absolute times come from the
breakdown receiver, not the archived timing protocol. The per-admitted-turn mean at 192,000 needs
the original estimator's weights (`replay_evidence.py`, not available), so it is not recomputed
here. The action table is unchanged, so only these 3 rows' timings move.
