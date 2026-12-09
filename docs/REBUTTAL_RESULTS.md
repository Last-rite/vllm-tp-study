# Rebuttal experiments: results (2026-12-09)

Plan: [REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md). Execution plan and rules:
[REBUTTAL_EXECUTION_PLAN.md](REBUTTAL_EXECUTION_PLAN.md). Every panel was sealed in Git before its
timing; deviations are listed in [section 9](#9-deviations-from-the-plan).

Contents:
1. [Summary for the team (中文)](#1-給組員的摘要)
2. [Reviewer questions and answers](#2-reviewer-questions-and-answers)
3. [Status and compute](#3-status-and-compute)
4. E1 to E5: [E1](#e1-what-fraction-of-baseline-service-is-the-saving), [E2](#e2-independent-sibling-attempts-nebius-swe-agent),
   [E3](#e3-client-latency-under-load-two-h100-pilot), [E4](#e4-span-length-and-cache-capacity),
   [E5](#e5-comparison-with-upstream-nebula-feasibility-only)
5. [The plan's decision table, applied](#5-the-plans-decision-table-applied)
6. [What we can and cannot claim](#6-what-we-can-and-cannot-claim)
7. [Draft rebuttal text](#7-draft-rebuttal-text)
8. [Open items](#8-open-items)
9. [Deviations from the plan](#9-deviations-from-the-plan)

## 1. 給組員的摘要

- **E1 效益量級（eGaQ、DrPw）：已回答。**
  - 在全部 41,148 個 admitted request 上，Local 的平均 prefill 是 68.24 ms。
  - Joint 每個 request 平均省 0.308 ms，**只占 0.45%**。
  - 條件效益很大（stay 省 161 ms，shared move 省 90 ms），但出現頻率很低。
  - Rebuttal 應改成 workload-specific 的論述。
- **E2 真實 sibling attempts（DrPw、ZSxk）：負面 census。**
  - 在 Nebius SWE-agent 的 600 個 held-out pairs（18,888 個 admitted turn）中，2,048-token 的
    donor 只有 3 個，Joint≠Local 只有 1 個。
  - 沒有達到事先封存的 GPU 門檻，所以沒有跑 GPU。
  - 結論：真實的 agent 重試幾乎沒有長 tool output 可重用，這支持 workload-specific 的說法。
- **E3 負載下的延遲（Uuus、ZSxk、eGaQ、DrPw）：兩張 H100 的 pilot。**
  - Donor 不會吸走過多工作：兩張卡的忙碌率只差 0.02。
  - 90% 負載下，Joint 在 8/8 個 seed 都降低了 p50（−44 ms）、p95（−147 ms）和平均值（−59 ms），
    機制是排隊放大效應。
  - **p99 無法判定**：第一組 Latin square 中 queue 項改善 p99 的結果，在第二組沒有重現。
  - **兩個負面發現：**
    - cost model 高估了節省（預測 34 ms，實際 14 ms）；
    - verified 重用讓 ContractNLI 正確率從 44.9% 降到 40.8%（p = 0.015）。
- **E4 span 與 cache（DrPw、eGaQ）：已回答，結果穩健。**
  - 2,048 的設定能完全重現投稿結果。
  - 換成其他 span 或加大 cache，沒有任何 disagreement 翻轉方向。
  - 在每種 span 下，move 與 stay 的轉折點都在「放棄的 prefix ≈ 1 個 span」，正是 Guard 的規則。
- **E5 Nebula（DrPw）：只完成可行性評估。** 兩邊沒有共同支援的模型、需要 3 張 GPU、還要
  CUDA 13，所以是「缺少的比較」，不是輸。
- **總體建議：**
  - 把主張收斂到「前文相符的 agent tool-output 重用，在 donor 密集、接近滿載時改善中位延遲」；
  - 主動揭露效益量級小、p99 無法判定，以及在前文不同時的品質代價；
  - 學習模型在 Guard 之上的額外價值很小：在 41,148 個 turn 中，Joint 與 Guard 的選擇只有 9 個不同，
    而 Joint 與 Local 有 147 個不同。
- **花費：** rebuttal 共用 80.471 SU。Ledger 累計 143.5 SU；30 SU reserve 之上剩 15.0 SU。

## 2. Reviewer questions and answers

| Reviewer question (plan) | Asked by | Answer from the data | Strength |
|---|---|---|---|
| E1: Is 0.244 ms appreciable relative to a typical request's work? | eGaQ, DrPw | No, not on average. The same-stack saving is 0.308 ms per admitted request out of 68.24 ms of Local prefill, i.e. **0.45%** (0.36–0.56%). It is concentrated in rare turns: stays save 161.5 ms and shared moves 90.2 ms. | Direct, conclusive |
| E2: Do the 16-example models and the guard transfer? Does a donor-rich *real* workload benefit? | DrPw, ZSxk | Not testable on independent sibling attempts: real SWE-agent retries have almost no ≥ 2,048-token donors (3 donor turns, 1 disagreement in 18,888). On ContractNLI (E3) the frozen cost model over-predicts the saving 2.4× (34 vs 14 ms) and anti-correlates with it (r = −0.73). | Negative census; transfer failure shown |
| E3: Can a busy donor attract too much work? | Uuus, ZSxk, eGaQ, DrPw | No. Joint split requests 49/51, and per-GPU occupancy differed by 0.02 on average (0.85 vs Local 0.89). | Direct, 8 seeds |
| E3: What happens to TTFT and p99 as load rises? | Uuus, ZSxk, eGaQ, DrPw | At 90% load Joint lowers p50 by 44 ms, p95 by 147 ms and mean TTFT by 59 ms (8/8 seeds). p99 is unresolved (4/8). At 50% and 75% (one seed), Joint's p95 and p99 are 35–56 ms worse than Local's. Verified reuse costs 4.1 points of ContractNLI accuracy. | Pilot. The body result is firm; tail and quality are caveats |
| E4: Does Figure 1 depend on 2,048 tokens? Does the gain survive a realistic cache? | DrPw, eGaQ | Shorter spans add donors and disagreements, longer spans remove them, and none flips direction. The move/stay crossover sits at forfeited prefix ≈ 1 span for every span. A 192,000 + 192,000 cache changes 0 actions. | Direct, conclusive |
| E5: When does resident verified reuse beat or lose to Nebula? | DrPw | Not testable fairly on our allocation: no common model, the upstream topology needs 3 GPUs, and it needs CUDA 13. | Missing comparison, not a loss |

## 3. Status and compute

| Exp | Status | SU |
|---|---|---:|
| E1 | Done: 3 baseline jobs plus 1 same-stack numerator retime | 17.055 |
| E2 | CPU census done. Below the sealed GPU threshold, so the negative census is the result | 0 |
| E3 | Labeled pilot done: calibration, M1–M9 and the quality check on 2 H100s ([protocol](REBUTTAL_E3_PROTOCOL.md)); 1 failed job (OOM) | 56.472 |
| E4 | CPU sweep done; GPU job 523432 (250 s) done | 6.944 |
| E5 | Feasibility finding only | 0 |
| **Total** | | **80.471** |

All jobs ran on nano5 with 2 H100s (job numbers are Slurm IDs):

| Job | Name | SU | State |
|---|---|---:|---|
| 523432 | E4 GPU panel | 6.944 | COMPLETED |
| 523444, 523448, 523454 | E1 baseline, parts 0–2 | 3.111, 2.972, 2.750 | COMPLETED |
| 523463 | E1 numerator retime | 8.222 | COMPLETED |
| 523498 | E3 calibration (first attempt) | 0.500 | FAILED: CUDA OOM, no timing |
| 523506 | E3 calibration | 1.694 | COMPLETED |
| 523513, 523523, 523530, 523534 | E3 M1–M4, 90% load, Latin square 1 | 5.972, 6.028, 5.806, 5.833 | COMPLETED |
| 523538 | E3 M5, 50% and 75% load | 4.972 | COMPLETED |
| 523575, 523608, 523662, 523697 | E3 M6–M9, 90% load, Latin square 2 | 5.806, 5.722, 5.667, 5.944 | COMPLETED |
| 523703 | E3 quality check | 2.528 | COMPLETED |

The ledger total (including the earlier cross-domain work) is 143.5 SU. 15.0 SU remains spendable
above the 30 SU reserve.

## 4. Results by experiment

### E1: what fraction of baseline service is the saving?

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

### E2: independent sibling attempts (Nebius SWE-agent)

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

### E3: client latency under load (two-H100 pilot)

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

**Each Latin square separately (90% load; mean, t interval, number of seeds where the first arm
was lower).** Square 1 is reported as first observed.

| Contrast | Square 1 p50 | Square 1 p99 | Square 2 p50 | Square 2 p99 |
|---|---|---|---|---|
| Joint − Local | −31 (−51, −12) 4/4 | +6 (−206, 217) 2/4 | −56 (−74, −39) 4/4 | −65 (−419, 289) 2/4 |
| Queue Joint − Joint | +20 (−9, 49) 0/4 | **−95 (−158, −31) 4/4** | +38 (−21, 98) 0/4 | +16 (−270, 302) 2/4 |
| Queue Joint − queue ordinary | −8 (−20, 5) 3/4 | −49 (−171, 72) 3/4 | −6 (−46, 35) 3/4 | −34 (−153, 85) 3/4 |

**p99 per seed at 90% load (ms).**

| Seed | Local | Joint | Queue Joint | Queue ordinary |
|---|---:|---:|---:|---:|
| 73101 | 914 | 754 | 718 | 803 |
| 73102 | 814 | 776 | 672 | 743 |
| 73103 | 700 | 844 | 729 | 666 |
| 73104 | 701 | 777 | 654 | 758 |
| 73106 | 828 | 689 | 732 | 750 |
| 73107 | 1,438 | 1,095 | 1,327 | 1,398 |
| 73108 | 743 | 811 | 807 | 745 |
| 73109 | 992 | 1,145 | 940 | 1,050 |

**Lower loads (one seed, 300 requests per block; ms).**

| Load | Arm | p50 | p95 | p99 | Mean | Mean queue wait | Mean service | Verified share | Occupancy (GPU 0 / GPU 1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 50% | Local | 98 | 270 | 317 | 114 | 26 | 86.9 | 0.22 | 0.54 / 0.55 |
| 50% | Joint | 89 | 308 | 361 | 122 | 38 | 82.8 | 0.42 | 0.50 / 0.53 |
| 50% | Queue Joint | 89 | 269 | 326 | 111 | 25 | 84.7 | 0.28 | 0.50 / 0.56 |
| 50% | Queue ordinary | 90 | 260 | 309 | 111 | 25 | 84.7 | 0.23 | 0.50 / 0.56 |
| 75% | Local | 115 | 376 | 534 | 153 | 66 | 85.6 | 0.21 | 0.73 / 0.73 |
| 75% | Joint | 109 | 410 | 590 | 150 | 67 | 81.8 | 0.40 | 0.74 / 0.66 |
| 75% | Queue Joint | 106 | 390 | 571 | 149 | 63 | 84.3 | 0.28 | 0.73 / 0.71 |
| 75% | Queue ordinary | 113 | 389 | 563 | 150 | 62 | 85.7 | 0.19 | 0.74 / 0.72 |

At these loads queues are short, so Joint's lower service barely shortens the wait. Its p95 and p99
are 35–56 ms worse than Local's (single seed, so not established).

**Calibration and setup checks.**
- Calibration (job 523506, disjoint training contracts):
  - serial ordinary service medians were 72.4 and 75.3 ms;
  - the service model is O(n) = 13.2 + 0.0287·n + 1.25×10⁻⁶·n² ms (NNLS, n = 178, RMSE 4.4 ms);
  - Local capacity was 24.0 and 23.9 rps, mean 23.95; 90% load is therefore 21.6 rps.
- Untimed warm-up before every measured job: 6 steps per GPU through the measured code path. The
  first ordinary request takes about 250–330 ms and the first verified about 150–170 ms; at steady
  state these are about 75–80 ms.
- Order drift: the mean 90% p50 by block position (1st to 4th) is 234, 220, 214 and 209 ms. The
  Latin squares place each arm in each position equally often, so the paired contrasts are balanced
  against this drift.
- Physical GPUs: square 1 ran on one GPU pair, swapped between M1 and M2–M4. Square 2 ran on three
  other pairs. No result depends on one card.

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

### E4: span length and cache capacity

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
breakdown receiver, not the archived timing protocol. The per-admitted-turn saving at 192,000 is not recomputed.
`dad-rebuttal/replay_evidence.py` rebuilds the cache counts and the E1 panel but not the
gain estimator. The action table is unchanged, so only these 3 of 147 disagreements change timing,
and each still saves 103–122 ms. The token-weighted prefix hit rate moves from 84.470% to 84.485%
([cache_sensitivity.json](../dad-rebuttal/cache_sensitivity.json)).

### E5: comparison with upstream Nebula (feasibility only)

[Details](REBUTTAL_E5_FEASIBILITY.md). Sources are pinned upstream files at
`redai-studio/Nebula@0628e3f`. No SU was spent.

| Parity requirement | Upstream | Our setup on nano5 | Status |
|---|---|---|---|
| Common model, supported end to end | HYPIC (used by the distributed examples): Qwen3.5 MoE, Ring Linear, KimiLinear. CacheBlend, A³, EPIC: DeepSeek-V2, Mistral, Qwen3 MoE | Dense Qwen3-8B | **No common model** |
| Distributed topology | 2 TP1 prefill workers + 1 TP1 decode worker (3 GPUs) | At most 2 GPUs per job | **Not allowed**. A TP=2 single instance or an extra decode GPU on one side would invalidate the comparison |
| Runtime | CUDA 13.0.3, forked SGLang and Dynamo, etcd, NATS | torch 2.8 + cu128, no etcd or NATS | Not checked; it needs a native build and site permission |
| Distributed accuracy | Upstream does not establish distributed accuracy or speedup for every algorithm | — | Would need its own quality qualification |

In the plan's decision table this is a **missing comparison**, not an inconclusive comparison or a
measured loss. A fair test needs a model both systems support (e.g. an upstream-listed Mistral,
after qualifying our verifier on it), 3 GPUs with the same decode path on our side, and the CUDA 13
runtime.

## 5. The plan's decision table, applied

| Plan row ("what the data show") | Observed? | What we say |
|---|---|---|
| E1 yields a small percent, and E2 shows large savings only on repeated attempts | **Yes**, more strongly than anticipated. E1 is 0.45%. E2 found that real independent attempts barely produce donors at all. | Give the all-turn percentage first, then the target workload's prevalence and conditional effect. The deployment argument is workload-specific. |
| E2 confirms Joint vs Local, but Guard tracks Joint | E2 could not run on GPU. On the OpenHands cohort, Joint differs from Guard in only 9 of 41,148 turns, against 147 Joint ≠ Local (E4, 2,048). | Credit donor visibility and prefix protection (the Guard). Learned ranking adds measurable value only rarely. |
| Only queue-aware Joint improves p99 | **Not observed.** It held in square 1 (4/4) but did not replicate in square 2 (2/4). Instead, the submitted Joint improves p50, p95 and the mean (8/8). | Report the body-of-distribution gain. Make no p99 claim for either rule. Publish both curves and the matched queue-aware control. |
| E4 changes the crossover or reverses the aggregate | **No.** Nothing flipped; the crossover is ≈ 1 span at every span; the large cache changes 0 actions. | Keep the threshold and capacity claims, stated per span with observed ranges and denominators. |
| E5 lacks parity | **Yes.** | Report the feasibility finding as a missing comparison. |

## 6. What we can and cannot claim

**Supported by the data:**
- The joint replica/mode rule reproduces exactly and is robust to span length and cache capacity
  (E4).
- The move-versus-stay crossover at a forfeited prefix of about one span holds at 512, 1,024, 2,048
  and 4,096 (E4 GPU). This is the Guard's rule.
- Donor-aware dispatch does not overload the donor's worker under load (E3).
- On a donor-dense workload near saturation, the rule lowers median, p95 and mean client TTFT. A
  4.7% service reduction becomes a 25% shorter mean queue wait (E3, 8/8 seeds).

**Not supported, to be stated as limits:**
- An appreciable average saving on the paper's OpenHands workload: it is 0.45% of baseline prefill
  (E1).
- Benefit on independent real agent attempts: no donors (E2).
- A p99 improvement from either the submitted or the queue-aware rule (E3).
- Transfer of the fitted cost model to other workloads: it over-predicts 2.4× with r = −0.73 (E3).
- Quality-neutral reuse when the preceding context differs: −4.1 accuracy points on question-first
  ContractNLI (E3 quality).
- A comparison with Nebula: missing (E5).
- Tails on four or eight GPUs.

## 7. Draft rebuttal text

**Magnitude (eGaQ, DrPw).** We timed Local prefill on a frozen, stratified 192-turn panel covering
all 41,148 admitted turns. The weighted mean is 68.24 ms (97.5% CI 63.5–73.0). Re-timed on the same
software stack, the joint policy saves 0.308 ms per admitted turn (95% CI 0.268–0.348), or 0.45% of
baseline prefill (about 0.36–0.56%). The saving is concentrated in rare turns (stays save 161.5 ms,
shared moves 90.2 ms), next to an 84.5% token-weighted exact-prefix hit rate. We will state the
all-turn percentage first and present the conditional effect as workload-specific.

**Generalization (DrPw, ZSxk).** We screened a held-out sample of independent sibling attempts in
the Nebius SWE-agent release: 600 issue × configuration pairs, 18,888 admitted turns, with the
OpenHands and truncation-study issues excluded. Only 3 turns hold a 2,048-token donor, and only 1
disagrees with Local. That is below our sealed GPU threshold, so the negative census is the result.
On question-first ContractNLI, the frozen cost model over-predicts the verified saving (34 vs 14 ms
measured, paired per request; r = −0.73). We report both as limits on transfer. Within the
OpenHands cohort, the simple guard makes the same choice as the joint policy on all but 9 of 41,148
turns (147 turns differ from Local), so we credit donor visibility and prefix protection rather than
learned ranking.

**Load (Uuus, ZSxk, eGaQ, DrPw).** We ran a live two-H100 pilot. The setup was an open-loop Poisson
client, Dynamo 1.6 as the native router and all 1,037 question-first ContractNLI requests. Loads
were 50%, 75% and 90% of Local's calibrated capacity, with 8 seeds in two complete Latin squares at
the pre-declared 90% point. Every request completed, and release lateness p99 was at most 1.8 ms.
- *A busy donor does not attract excess work:* per-GPU occupancy differed by 0.02 on average.
- *At 90% load* the joint policy lowers p50 TTFT by 44 ms, p95 by 147 ms and mean TTFT by 59 ms, in
  8 of 8 seeds. This is queueing amplification: a 4.7% service reduction cut mean queue wait from
  218 to 163 ms.
- *p99 is unresolved at pilot scale* (4 of 8 seeds). A queue-aware variant lowered p99 in our first
  square (4/4) but not in the second (2/4), so we claim no p99 improvement.
- *Quality cost:* on this workload, verified reuse lowered ContractNLI label accuracy from 44.9% to
  40.8% (McNemar p = 0.015). The donor's document KV was computed after a different hypothesis.
  This marks the boundary of the method: reuse is appropriate when the preceding context matches,
  as for agent tool outputs.

**Span and cache (DrPw, eGaQ).** Re-extracting true tool-response boundaries at 512, 1,024, 2,048
and 4,096 tokens reproduces the submitted 2,048 result exactly (310 donor turns, 147
disagreements). Shorter spans add donors (542 at 512) and longer ones remove them (190 at 4,096).
No submitted disagreement changes direction at any setting. On GPU, moving turns from a gain into a
loss when the forfeited prefix reaches about one span, at every span. With no forfeit, verification
saves about 27, 58, 114 and 230 ms. A 192,000 + 192,000 cache changes 0 of 41,148 actions; the 3
disagreements whose geometry changes still save 103–122 ms.

**Nebula (DrPw).** At the pinned upstream commit, Nebula's distributed path does not support our
dense Qwen3-8B. It also requires three GPUs (two prefill plus one decode) and a CUDA 13 runtime. A
fair head-to-head was therefore not possible within our allocation. We report this as a missing
comparison and will describe the conditions under which remote transfer or parallel prefill would
compete.

## 8. Open items

- **E3**
  - A coding-agent confirmation, with Poisson session starts and chronological turns, was not run.
  - p99 precision would need about 10,000 requests per arm and load; we ran 8,296 at 90% across
    8 seeds, but each block's p99 rests on about 11 observations.
  - 50% and 75% have one seed each.
  - There are no four- or eight-GPU tails.
- **E2**
  - No GPU panel was drawn (below the sealed threshold).
  - Predicted versus measured g_w and d_w on independent attempts remain untested.
  - No enriched replay was presented as this workload.
- **E4.** The per-admitted-turn saving under the 192,000 cache is not re-weighted; only 3
  disagreement timings move.
- **E5.** No head-to-head; this needs a common model, 3 GPUs and CUDA 13.
- **Quality on the paper's workload.** The E3 quality cost is measured on question-first documents
  only. The OpenHands tool-output setting was qualified in the paper's own runs, not retested here.

## 9. Deviations from the plan

| Exp | Deviation | Effect |
|---|---|---|
| E1 | The 6-minute course rule forced 3 allocations instead of 1, each with its own pair of distinct H100s | Each allocation's controls passed separately |
| E1 | The bridge showed +15% and +43% stack drift, so the 53-turn numerator was retimed on the same stack (job 523463) | The primary estimate is same-stack. The bridge then agrees within 0.4%; the archived mixed-stack value is also reported |
| E2 | The census was capped at 600 held-out pairs, decided before rendering (inclusion probability 600/3,011) | Weighted to the held-out population |
| E2 | No GPU panel, per the sealed rule (≥ 30 disagreements across ≥ 15 issues) | The negative census is the result |
| E3 | The first calibration job ran out of memory (missing `inference_mode`) | 0.5 SU, no timing |
| E3 | The service fit drops the first request per worker (CUDA warm-up); capacity keeps it | The fit's RMSE fell from 24 to 4.4 ms. Capacity is about 2% conservative |
| E3 | Untimed warm-up was added to the measured jobs (the protocol promised it; the first runner lacked it) | Removes a first-block penalty |
| E3 | M5 was cut to 300 requests per block to fit the job budget | Lower loads have fewer tail observations |
| E3 | A second Latin square (M6–M9) was added after square 1 was seen | Pooled 8 seeds are reported; square 1 is also shown as first observed |
| E3 | The quality check was added after M1–M5 | Changes no timing result |
| E4 | The GPU panel uses the breakdown receiver, not the archived timing protocol | It attributes service; it does not re-estimate the per-turn mean |
| E5 | No runs | Feasibility only |

