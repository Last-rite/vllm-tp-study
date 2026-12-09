# Rebuttal experiments: results so far (2026-12-09)

Plan: [REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md). Execution plan and rules:
[REBUTTAL_EXECUTION_PLAN.md](REBUTTAL_EXECUTION_PLAN.md). Every panel was sealed in Git before its
timing.

| Exp | Status | SU |
|---|---|---:|
| E1 | Done: 3 baseline jobs plus 1 same-stack numerator retime | 17.055 |
| E2 | CPU census done. Below the sealed GPU threshold, so the negative census is the result | 0 |
| E3 | Labeled pilot done: calibration + M1–M9 on 2 H100s, plus quality check ([protocol](REBUTTAL_E3_PROTOCOL.md)); 1 failed job (OOM) | 56.472 |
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

![Client TTFT p50 and p99 by arm against offered load](figures/e3-ttft-load.svg)

**What ran.** Code: [runner](../harness/rebuttal_e3_live.py), [report](../analysis/rebuttal_e3_report.py),
[report.json](../results/rebuttal/e3/report.json).
- **System.** One Slurm job with 2 H100s, an open-loop Poisson client, and Dynamo 1.6.0
  SelectionService in process. Each worker runs FIFO with a batch size of 1, measured to the first
  token.
- **Traffic.** All 1,037 question-first ContractNLI validation requests (61 contracts). Calibration
  used disjoint contracts: Local capacity 23.95 rps (job 523506).
- **Jobs.**
  - 90% load: **8 seeds** in two complete 4 × 4 Latin squares. Square 1 is M1–M4 (jobs
    523513–523534) on one GPU pair. Square 2 is M6–M9 (jobs 523575–523697) on three other GPU pairs.
    Square 2 was added after square 1 was seen ([protocol deviation 3](REBUTTAL_E3_PROTOCOL.md)).
  - 50% and 75%: one seed with 300 requests (job 523538).
- **Integrity.** Every block completed every request, and no block was skipped.
  - Release lateness p99 was at most 1.8 ms, and router plus decision p99 was at most 1.0 ms.
  - About 11 observations per 90% block lie above the block's p99.

**Client TTFT at 90% load (ms; mean over 8 seeds of each block's statistic).**

| Arm | p50 | p95 | p99 | Mean | Mean queue wait | Mean service | Verified share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local (Dynamo) | 236 | 752 | 891 | 304 | 218 | 83.7 | 0.23 |
| Joint (submitted) | **192** | **606** | 861 | **244** | **163** | **79.8** | 0.49 |
| Queue-aware Joint | 221 | 679 | 822 | 279 | 194 | 82.7 | 0.30 |
| Queue-aware ordinary | 228 | 730 | 864 | 291 | 206 | 83.5 | 0.23 |

**Seed-paired differences at 90% (ms).** Each cell gives the mean over 8 seeds, then the t interval
in parentheses, then the number of seeds in which the first arm was lower.

| Contrast | p50 | p95 | p99 | Mean |
|---|---|---|---|---|
| Joint − Local | **−44** (−58, −29) 8/8 | **−147** (−269, −24) 8/8 | −30 (−175, 115) 4/8 | **−59** (−95, −23) 8/8 |
| Queue Joint − Joint | +29 (5, 54) 0/8 | +73 (−7, 154) 1/8 | −39 (−151, 73) 6/8 | +34 (10, 58) 0/8 |
| Queue Joint − queue ordinary | −7 (−21, 8) 6/8 | −51 (−121, 19) 6/8 | −42 (−101, 17) 6/8 | −13 (−36, 10) 6/8 |
| Queue Joint − Local | −14 (−34, 6) 6/8 | −73 (−146, −1) 6/8 | −69 (−141, 3) 6/8 | −25 (−55, 5) 7/8 |

An 8/8 sign count has an exact two-sided p of 0.008. A 6/8 count has 0.29.

**What this answers.**
- **A busy donor does not attract excess work.** Joint sent 49–51% of requests to each worker.
  Mean per-GPU occupancy was 0.85 against Local's 0.89, and the two GPUs differed by 0.02 on
  average.
- **Joint improves the body of the distribution under load, robustly.** At 90% load the submitted
  Joint lowers p50 by 44 ms, p95 by 147 ms and mean TTFT by 59 ms, in all 8 seeds.
  - The mechanism is queueing amplification. Mean service fell only 3.9 ms (4.7%), but at 89%
    occupancy mean queue wait fell 55 ms (218 → 163).
  - So a small per-request saving (E1: 0.45% of Local prefill on the OpenHands workload) becomes a
    visible latency gain near saturation on a donor-dense workload.
- **p99 is not resolved at this pilot size, and the square-1 queue result did not replicate.**
  - Joint vs Local at p99 splits 4/8.
  - In square 1, queue-aware Joint lowered p99 against Joint in 4 of 4 seeds (−95 ms). In square 2
    it did so in 2 of 4. Pooled, the difference is −39 ms (−151, 73).
  - The queue term costs median latency (+29 ms, 0/8 lower), because it verifies less.
  - Against Local, queue-aware Joint is lower at p95 and p99 in 6 of 8 seeds, with intervals
    reaching 0.
  - We therefore do **not** claim a p99 gain for either rule. Seed 73107's arrival schedule alone
    gives every arm a p99 of 1.1–1.4 s, which shows how much a single schedule moves the tail.
- **The scorer is miscalibrated here** (square 1, 3,545 verified runs paired with ordinary runs of
  the same request).
  - The actual saving is 14.1 ms on average (median 19.7), against a predicted 34.0 ms.
  - Prediction and outcome correlate at −0.73, and 12.6% of verified runs were slower.
  - The cost model fitted on agent traces does not transfer to prefix-free question-first documents.
    The decision rule still helps the median because most verified runs do save time.
- **Eviction.** Local, queue-aware Joint and queue-aware ordinary each had 93–101 verify decisions
  (over 8 blocks) whose donor was evicted before the request ran, so those requests ran ordinary.
  Joint had none.

**Quality check: verified reuse costs task accuracy here** (job 523703, 2.528 SU;
[quality.json](../results/rebuttal/e3/quality.json)).
- **Population.** 512 targets in the 32 span-bearing contracts. Each target's donor is a sibling
  request of the same contract. The executor, tau and span are those of the live runs. The A/B/C
  label is read out with the frozen cue and scored against the SCROLLS gold label.

| | Dense | Verified |
|---|---:|---:|
| Label accuracy (512 targets) | 44.9% | 40.8% |
| Paired: dense right, verified wrong / reverse | 45 | 24 |

- **Accuracy and agreement.**
  - Verified reuse lowers accuracy by 4.1 points (McNemar exact p = 0.015).
  - Labels agree in 81.3% of targets (95% CI 77.6–84.5%), and first tokens in 85.7% (82.4–88.7%).
  - Accepted rows have a median of 1,540 of 2,048.
- **The flips are symmetric.** The predicted label distribution is unchanged (277/76/159 dense vs
  274/78/160 verified), and agreement does not depend on the accepted-row count. Agreement per
  contract ranges from 0.44 to 1.0 (median 0.84).
- **Caveat on the baseline.** Dense accuracy is itself low: the majority class is 56%, so the
  zero-shot readout is weak.
- **Likely cause.** In question-first prompts, the donor's document KV was computed after a
  *different* hypothesis. The verifier accepts most rows even though they carry the wrong question
  context. This is the known failure mode of position-independent reuse when the preceding text
  differs.
- **Consequence for the rebuttal.** The E3 latency gains on this workload come with a measurable
  quality cost. A deployment would need a stricter tau or a hypothesis-aware check, which would
  shrink the verified share and the latency gain. The paper's OpenHands setting reuses tool outputs
  whose preceding context matches more closely. Its quality there was established separately; it
  is not tested by this workload.

**Limits.**
- Two GPUs with a batch size of 1 and a single output token.
- The workload is ContractNLI rather than the paper's OpenHands traces.
- 8 seeds at 90% and 1 seed at the lower loads.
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
