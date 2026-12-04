# Cross-domain verified KV reuse: executor owner's results (2026-12-04)

Plan: [KV_CROSS_DOMAIN_BENCHMARK.md](KV_CROSS_DOMAIN_BENCHMARK.md). Handoff and rules:
[KV_EXECUTOR_CROSS_DOMAIN_HANDOFF.md](KV_EXECUTOR_CROSS_DOMAIN_HANDOFF.md). Protocols, each sealed before
its timings: [OpenHands long](KV_OPENHANDS_LONG_PROTOCOL.md), [Retail](KV_RETAIL_PROTOCOL.md),
[mini-SWE-agent](KV_MINI_SWE_PROTOCOL.md).

All GPU rows: Qwen3-8B BF16 (b968826), 2 x H100 on nano5, matched service (prefill on identical cache
states, CUDA events, both cards, reversed action order). These are not live TTFT measurements. Saved
time is positive. Intervals are 95% cluster bootstrap over issues (OpenHands) or tasks (Retail), with
sampling weights. Losses and rows without enough coverage are kept in the tables.

## Spend

| Work | Jobs (Slurm) | SU |
|---|---|---:|
| 1 Calibration, 24,576 tokens | 516876 | 2.694 |
| 2 Long OpenHands, service + quality | 516967, 516968, 516970, 516976, 516980, 516984, 516989, 516992 | 30.944 |
| 3 Retail, service + answer mode | 516946, 516953, 516954, 516959, 516961, 516962, 516965, 516966 | 26.554 |
| 4 mini-SWE-agent | none: CPU screen found zero donors | 0 |
| 5 Ordinary vs verified breakdown (fallback) | 516997 | 2.833 |
| 6 Nsight trace | dropped | 0 |
| **Total** | 18 jobs, all COMPLETED, every job at most 6 minutes | **63.025** |

Receipts are in each `results/kv/<work>/raw` directory, and every submit and collect is in
`results/logs/remote_ledger.jsonl`. The wallet started at 188.5 SU, so about 125.5 SU should remain.
The wallet command fails over the BatchMode ssh, so this balance has not been read back.

## 1. Calibration (24,576 tokens)

There are 7 cases from 583 donor-eligible prompts at 24,576 (development issues: 487). The longest
case has 24,110 tokens and peaks at 30.1 GiB on one H100. Ordinary and forced-fresh logits pass in
both card orientations. The measured wall seconds per request sized the panels in items 2 and 3.

## 2. Long OpenHands loops

Panel: 104 rows, 103 timed plus controls. There were 127 issues excluded and 487 development issues,
53 cases timed earlier were reused, and the predeclared shrink factor was 0.513 (card budget 1,320 s,
predicted 1,262 s). The ordinary-vs-forced-fresh controls passed 103 of 103. Accepted donor rows per
verified case: median 1,743 of 2,048 (min 114, max 2,033).

**Service: prefill saved per admitted request (ms)**

| Limit / rows | Admitted | Pair | Differing arrivals | Timed (issues) | Saved per admitted [95% CI] | Mean per timed case |
|---|---:|---|---:|---:|---|---:|
| 12,288 common | 33,046 | A+ → B | 87 | 41 (41) | **+0.237** [0.213, 0.260] | 90.0 |
| 12,288 common | 33,046 | F → B | 0 | 0 | 0 | — |
| 12,288 common | 33,046 | G → B | 0 | 0 | 0 | — |
| 24,576 common | 33,046 | A+ → B | 96 | 34 (33) | **+0.229** [0.191, 0.262] | 79.0 |
| 24,576 common | 33,046 | F → B | 7 | 1 (1) | −0.002 (one issue) | −8.6 |
| 24,576 common | 33,046 | G → B | 3 | 1 (1) | −0.001 (one issue) | −8.6 |
| 24,576 new | 22,331 | A+ → B | 19 | 6 (6) | **+0.060** [0.019, 0.103] | 70.7 |
| 24,576 new | 22,331 | F → B | 58 | 9 (9) | **+1.592** [0.782, 2.854] | 612.9 |
| 24,576 new | 22,331 | G → B | 3 | 1 (1) | +0.011 (one issue) | 85.0 |

Coverage is too small for a conditional effect in the F → B and G → B rows below 15 issues, and in
24,576-new A+ → B (6 issues). C equals B on every admitted arrival in all scenarios, so C → B is a
zero action difference.

**Quality: B vs D0 (native ordinary prefill), greedy**

| Limit / rows | Cases | First token same | Tool action same |
|---|---:|---:|---:|
| 12,288 common | 41 | 40 | 35 |
| 24,576 common | 34 | 33 | 27 |
| 24,576 new | 6 | 5 | 5 |

**Deployment scenarios (CPU, all issues)**

| Scenario / limit | Arrivals | Admitted | Donor-eligible (issues) | A+≠B per 1,000 | B≠F | B≠G | C≠B |
|---|---:|---:|---:|---:|---:|---:|---:|
| First attempt / 12,288 | 42,658 | 18,901 | 0 (0) | 0 | 0 | 0 | 0 |
| First attempt / 24,576 | 42,658 | 32,070 | 19 (15) | 0.094 | 0.094 | 0 | 0 |
| Two attempts / 12,288 | 82,813 | 36,308 | 156 (149) | 2.424 | 0.275 | 0.055 | 0 |
| Two attempts / 24,576 | 82,813 | 62,045 | 283 (245) | 1.628 | 0.790 | 0 | 0 |

Almost all OpenHands opportunity comes from a second attempt at the same issue. With one attempt per
issue, donors appear only at 24,576.

## 3. tau-bench Retail cross-task catalog reuse

Population: all 1,598 first-trial assistant requests of 115 tasks; 187 span-512 candidates. Every
donor arrival was timed (inclusion probability 1). The sticky frame collapsed onto one worker, so B
never differs from A+ there. The count-balanced frame was adopted after that collapse and is
labeled as such; both frames are reported.

**Service: prefill saved per request (ms), balanced frame**

| Subset | Donor arrivals (tasks) | A+ → B [95% CI] | D0 → B | G → B | F → B |
|---|---:|---|---|---|---|
| All | 85 (57) | **−0.457** [−0.696, −0.246] | −0.493 [−0.728, −0.276] | −0.304 [−0.547, −0.109] | +0.300 [−0.015, 0.743] |
| Without the static product list | 67 (49) | −0.451 [−0.689, −0.243] | −0.456 | −0.299 | +0.305 |
| Product details only | 48 (38) | −0.283 [−0.479, −0.110] | −0.275 | −0.217 | +0.305 |
| Static product list only | 18 (18) | −0.007 [−0.013, −0.001] | −0.037 | −0.005 | −0.005 |
| Task-scoped data | 19 (19) | −0.168 [−0.318, −0.057] | −0.181 | −0.083 | 0 |

Sticky frame: A+ = B = F = G on all 84 donor arrivals; D0 → B −0.065 [−0.098, −0.031].

The verifier accepts a median of 2 of 512 rows (max 249). Forced-fresh controls passed 89/89 (balanced)
and 84/84 (sticky). Verified vs native ordinary, 64 greedy tokens: first token the same 88/89 and
82/84, all 64 tokens the same 77/89 and 72/84. **On Retail, B loses time against A+.** Cross-task
catalog spans are almost never accepted, and moving pays rerotation and lost exact prefix.

## 4. mini-SWE-agent independent population

| Limit | Population | Arrivals | Admitted (fraction) | Turns with a 2,080 window | Donors (2,048) | 512 discovery |
|---|---|---:|---:|---:|---:|---:|
| 12,288 | mini-SWE-agent | 9,772 | 6,899 (0.706) | 90 | **0** | 1,309 |
| 12,288 | OpenHands, first attempt | 42,658 | 18,901 (0.443) | — | 0 | — |
| 24,576 | mini-SWE-agent | 9,772 | 8,647 (0.885) | 106 | **0** | 1,446 |
| 24,576 | OpenHands, first attempt | 42,658 | 32,070 (0.752) | — | 19 | — |

mini-SWE-agent has 500 issues with one attempt each and no 2,048-token span that repeats within a
trajectory, so no panel could be drawn and its 14 minutes were not spent. The 512-span count is a
labeled discovery statistic, not an opportunity at the primary span. Source:
`results/kv/mini_swe/coverage.json`.

## 5. Ordinary vs verified work breakdown (fallback; the live Retail runner was not available)

This is service attribution, not an estimate of policy effect. Eighteen sealed cases were each paired
on the same worker and cached prefix, with 6 rounds per path. Mean ms:

| Source (cases) | Span | Accepted rows (median) | Ordinary total | Verified total | Upper layers saved | Rerotate | Verify + select | Net saved (range) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| OpenHands 12,288 common (4) | 2,048 | 1,803 | 367.7 | 272.4 | 98.4 | 2.9 | 0.37 | **95.3** (64.5 to 112.9) |
| OpenHands 24,576 common (4) | 2,048 | 1,837 | 568.9 | 455.2 | 116.9 | 2.9 | 0.46 | **113.7** (76.9 to 150.8) |
| OpenHands 24,576 new (4) | 2,048 | 1,671 | 759.2 | 629.2 | 134.0 | 2.9 | 0.55 | **130.1** (36.5 to 175.7) |
| Retail balanced (6 cases, 7 pairs) | 512 | 15 | 124.5 | 123.8 | 4.4 | 2.9 | 0.25 | **0.7** (−3.5 to 11.4) |

The lower-layer probe (layers 0–4) costs the same as ordinary to within 0.5 ms. When the verifier
accepts most of a 2,048 span, the saving is in the upper layers. On Retail it accepts a few rows of
512, and the fixed 2.9 ms rerotation uses up most of the saving. The OpenHands per-case savings agree
with item 2's mean per timed case (70–90 ms).

## Exclusions and deviations

- OpenHands: 487 development issues were excluded from timing, 127 issues excluded by the protocol,
  and the panel was shrunk uniformly to 0.513 in hash order before outcomes. The 53 cases timed
  earlier were reused as sealed.
- Retail: the balanced frame was adopted after the sticky frame collapsed. The quality mapping and
  job split (one frame per job) are recorded in the commits.
- The work 1 rebuild check matches the published packet `1c45b576…`. Floats agree to within 1e-12
  relative, and actions match exactly.
- Work 6 (Nsight) was dropped to keep the reserve. Work 5 used the fallback because no live runner
  was delivered.
- No task-success claim is made: agreement is only tool-action format and greedy tokens.
