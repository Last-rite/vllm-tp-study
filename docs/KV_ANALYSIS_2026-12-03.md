# KV routing: analysis of the 12/02–12/03 pushes (draft)

Analysis role, 3 December 2026. Inputs:
- Ian, `kv/ian-fresh-time-routing` at `10ab237`: 34 commits, 8 new studies, 9 H100 jobs.
- Last-rite, `kv/executor` at `b520286`: 5 commits, a faster executor, and two reruns of the E3 timing (jobs 513554 and 513672).

New code here: `analysis/kv_1203_crosscheck.py` → `results/analysis/kv_1203/` and `figures/kv_1203_shapes.pdf`. The script reads the teammates' files with `git show <commit>:<path>`, so it needs no checkout of their branches.

## 1. What is new

| Study (owner) | Question | Headline |
|---|---|---|
| Chronological pilot (Ian) | Does a second history observation help? 40 new SWE-agent tasks, rows only | Latest observation saves 41 rows of 4,742 vs metadata; one task gives 35 of them |
| Attention ablation (Ian) | Does attention weighting matter in the failed-fraction feature? | +0.15 rows/task [0, 0.45]; one placement |
| Question transfer (Ian) | Trust history more when the new question resembles the old one? | −0.07 rows/request [−0.31, +0.15]; no |
| Paired H100 executor (Ian, own executor) | History vs metadata in measured time, 24 SQuAD test articles | +0.059 ms/request [0, 0.17]; 2 changed placements, one is 85% of the total |
| Causal tool timing (Ian) | Same, 24 held-out SWE tasks | −0.017 ms [−0.51, +0.38]; found that 831→832 active rows costs +4.5 ms |
| Service calibration (Ian) | Predict time from active rows | A measured lookup curve beats a straight line (0.048 vs 0.555 ms error); history cuts per-donor row-count error from 19.8 to 5.6 rows |
| Fresh time routing (Ian, preregistered) | Carry-forward + time curve vs metadata + time curve, 32 new SWE tasks | **−0.007 ms [−0.102, +0.095]**; 5 wins, 5 losses; promotion gate failed |
| Two-GPU research plan (Ian) | Next steps | Keep metadata + time curve as the baseline; next is a CPU study of when history goes stale |
| Executor rework (Last-rite) | Hoist K/V assembly out of the upper blocks, warm each episode | Reuse is now **2.05 ms (7.5%) faster than dense** at ~640 tokens (job 513554) |
| Verifier in the timed path (Last-rite) | Same, but the layer-5 gate runs inside the clock | Reuse is **0.48 ms slower than dense** (job 513672); see 3.1 |

## 2. Verification

I ran Ian's own replay scripts on his committed evidence, using my CPU environment, plus my own recomputation.

| Check | Result |
|---|---|
| Fresh SWE cohort, 5 policy means and primary contrast | metadata 53.2887, carry 53.2958 ms, contrast −0.0071 ms: **identical** |
| Fresh SWE split-repeat oracle | 0.073 ms [0.005, 0.172]: identical |
| Chronological pilot totals | 4742 / 4701 / 4736 / 4736 / 4616 / 4911: identical |
| Attention transfer audit | 4,628 flags, 1,718 raw controls, error 0; totals 4742 / 4707 / 4701: identical |
| Causal tool timing; 832-row shape report | 24 tasks, six changes; eight condition medians +4.49 to +4.57 ms: identical |
| Service calibration; absolute-row study | lookup 0.048 vs line 0.555 ms; history error reduction 14.15 rows [8.43, 20.67]: identical |
| Paired SQuAD test (job 513062) | +0.0594 ms, 2 changed placements: identical |
| Last-rite 513554 summary | component medians, 2.05 ms saving, 95.6% of donor runs faster: identical |

I found no errors in the reported numbers. Decisions were committed before outcomes in every study I checked (the lock commits come before the timing commits).

## 3. New findings from the cross-checks

### 3.1 With the verifier inside the clock, reuse is slower, but almost all of the extra time is one fixable line

| Median per request (240 N42 test episodes, ~640 tokens) | Dense (all fresh) | Reuse, mask given (513554) | Reuse, verifier in the clock (513672) |
|---|---:|---:|---:|
| Total | 27.8 ms | 25.8 ms | 28.4 ms |
| Gate | – | – | 0.65 ms |
| Assembly | 0.10 ms | 0.29 ms | **2.00 ms** |
| Upper blocks | 23.2 ms | 20.9 ms | 21.1 ms |

The extra assembly time grows exactly with the number of matched rows: 11.3 µs per matched row, r = 0.999. That is the cost of one GPU→host synchronization per row. It comes from this line in `Reference.sparse` (`harness/kv_executor.py`, in-path branch):

```python
swap = [t for t in case["matched"] if not bool(keep[t])]   # bool(keep[t]) syncs once per matched row
```

The per-row pass/fail decision is already copied to the host one line earlier (`feedback`). Building `swap` from that host copy, or from a single `keep.cpu()`, should remove about 1.7 ms. That projects to **26.7 ms vs 27.8 ms dense: reuse about 1.1 ms (4%) faster with the verifier included**. This is a projection; it needs a K4 rerun to confirm.

N46 (section 5) confirms the cause: the extra assembly time grows with passage length, reaching 45 ms at a 4,096-token passage.

### 3.2 The two executors disagree on which donor is faster

Ian timed the history router on his own packed executor (`harness/kv_packed_prefill.py`: eager attention, K/V assembled per layer). Last-rite's executor uses SDPA with K/V assembled once. Both ran the same 24 N42 test requests:

| | Ian (job 513062) | Last-rite, mask given (513554) | Last-rite, verifier in clock (513672) |
|---|---:|---:|---:|
| Mean time per donor run | 35.7 ms | 25.7 ms | 28.3 ms |
| Mean A−B gap | 1.09 ms | 0.53 ms | – |
| History saving vs metadata | **+0.059 ms** | +0.005 ms | −0.031 ms |
| The two changed placements | +0.21, +1.22 ms | +0.03, +0.08 ms | −0.89, +0.15 ms |

- The A−B time gaps correlate at r = 0.62 between the executors, and the same donor is faster on only 18 of 24 requests.
- **Caveat:** the runs also differ in τ (Ian used 5.35e-4, Last-rite 1.09e-3), so active rows differ too. Some of the disagreement comes from τ, not the executor.
- Either way, history's only positive measured-time result (+0.059 ms) comes from one request on one implementation and does not carry over to the other.

### 3.3 Ian's timing cliffs are GPU kernel-shape effects; padding removes them for any router

Ian measured service time on his executor at every active-row count from 604 to 1,024 (job 513420, `figures/kv_1203_shapes.pdf` left):
- Time rises in steps of about 64 rows. Residuals from a straight line average +0.73 ms at multiples of 64 and +0.28 ms at other multiples of 32; elsewhere they are about 0.
- The large spikes are 832 (+4.1 ms), 896 (+1.3 ms) and 704 (+0.7 ms). This pattern points to GPU matrix-multiply kernel selection at those row counts (no kernel profile has been taken).
- **Computing a few extra rows fresh is always allowed and only improves quality.** Padding the active set up to the cheapest count within 8 rows removes the spikes: it saves 0.07 ms per count on average and up to 3.8 ms.
- Applied to the rows metadata routing actually chose on the fresh SWE cohort, the estimated saving is **0.22 ms per request (0.36 ms with up to 32 rows of padding)**. For comparison:
  - the whole routing opportunity over metadata is 0.073 ms (split-repeat oracle);
  - history's contribution is −0.007 ms.
- **Caveat:** the padding saving is estimated by looking up Ian's grid, which was measured on another 1,024-token prompt (Ian showed this grid transfers between prompts with 0.04 ms error). It has not been measured directly.
- **Checked in N46:** Last-rite's SDPA executor has the same cliffs. On a 1,145-token prompt, 832 active rows cost +3.9 ms and 896 cost +1.6 ms. So the cliffs come from the GPU's matrix-multiply kernels at those row counts, not from Ian's eager attention. Padding by up to 8 rows saves 0.11 ms on average there (0.09 ms on a 651-token prompt), and up to 3.8 ms.

Implication: a router that learns the time curve is mainly learning around GPU kernel artifacts. Padding the active set to a good shape fixes them for every router, at no quality cost.

### 3.4 The fresh SWE cohort reuses very little

On the 32 fresh tasks, the donor metadata selected reuses a median of **24.5 of 1,024 rows (2.4% of the prompt)**. Seven tasks reuse no rows at all, and only 7 have 256 or more eligible rows.
- So most routing decisions in that cohort choose between two almost fully recomputed prefills.
- On the 7 long-span tasks, Ian's own post-hoc check found that metadata already picked the faster donor all 7 times.
- This matches the break-even result below: time savings, and therefore routing value, need long reusable spans.

## 4. Where the history question stands

Every estimate of history over metadata since 12/01 is within noise of zero:

| Measure | Estimate (95% CI) |
|---|---|
| Rows: nine studies through 12/02 (see the 12/02 doc) | within ±1 row except +5.69, which did not replicate (+0.69) |
| Rows: chronological pilot; attention; question transfer | +1.03 [0, 2.93]; +0.15 [0, 0.45]; −0.07 [−0.31, +0.15] |
| Time: SWE causal (24 tasks) | −0.017 ms [−0.51, +0.38] |
| Time: SQuAD paired (24) | +0.059 ms [0, 0.17] on Ian's executor; +0.005 / −0.031 on Last-rite's |
| Time: fresh SWE, preregistered (32) | −0.007 ms [−0.10, +0.10] |

What history does improve is the forecast of each donor's absolute row count: error falls from 19.8 to 5.6 rows, CI [8.4, 20.7] rows of reduction. That is a real result. But choosing between donors depends on the sign of the A−B difference, and history does not predict that sign better (gap error 13.4 vs 10.3 rows). Ian's own plan suggests using the absolute forecast for queue-wait estimation instead, which fits this finding.

## 5. Effect on my N45 break-even result (12/02, section 7)

N45 used Last-rite's earlier executor (`f64d547`), with about 3.8 ms of fixed overhead. The reworked executor (`bfceb30` onward) has a fixed cost near 0.6 ms (0.29 ms of it assembly), and reuse already wins at ~640-token prompts in 96% of donor runs.
- The N45 conclusion "break-even near a 512-token passage" is therefore **superseded**.
- Two N45 findings still hold, because they do not depend on the overhead:
  - the time per skipped row grows with prompt length;
  - the gate's fixed τ passes almost every row on long passages.

**Rerun on the new executor (N46, job 514377, 12/03).** Same 40 episodes as N45, Last-rite's executor at `b520286` unchanged. One untimed warm-up and 3 timed repeats per setting. Analysis: `analysis/kv_breakeven_analysis.py` → `results/analysis/kv_breakeven2/`; figure `figures/kv_breakeven_compare.pdf` (`analysis/kv_breakeven_compare.py`).

Time saved vs dense (median of 8 episodes per length; mask given, i.e. verifier outside the clock):

| Passage (prompt) | Dense | Reuse 25% | 50% | 75% | 90% | 100% | 100%, old executor (N45) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 (≈390) | 21.4 ms | −3.6% | −3.2% | −2.9% | −2.9% | −2.9% | −18.7% |
| 512 (≈650) | 28.2 ms | +7.4% | +18.1% | +18.3% | +19.0% | +19.6% | +8.0% |
| 1024 (≈1,160) | 43.6 ms | +15.5% | +27.9% | +41.3% | +43.3% | +43.1% | +34.8% |
| 2048 (≈2,190) | 82.5 ms | +18.9% | +36.8% | +53.2% | +61.8% | +63.8% | +58.5% |
| 4096 (≈4,230) | 181.5 ms | +17.4% | +38.5% | +59.5% | +69.9% | +76.8% | +73.0% |

With the verifier inside the clock (τ 5.35e-4, Last-rite's code as is):

| Passage | Dense | Measured | Gate | Assembly (vs mask given) | Projected without the per-row sync |
|---|---:|---:|---:|---:|---:|
| 256 | 21.4 ms | −19.1% | 0.67 ms | 2.9 (0.35) ms | −7.0% |
| 512 | 28.2 ms | −2.3% | 0.71 ms | 5.8 (0.54) ms | +16.5% |
| 1024 | 43.6 ms | +17.3% | 0.78 ms | 11.4 (0.89) ms | +41.5% |
| 2048 | 82.5 ms | +36.9% | 0.93 ms | 22.7 (1.60) ms | +62.6% |
| 4096 | 181.5 ms | +53.3% | 1.19 ms | 45.1 (3.01) ms | +76.5% |

Findings:
1. **The new executor moves break-even below 512 tokens.** Reusing any fraction of a 512-token passage now saves time (+7% to +20%). At 256 tokens reuse is still about 3% slower whatever is reused, because skipping rows saves almost nothing there (0 µs/row). Above that, savings are 4–11 points better than with the old executor.
2. **The gate itself is cheap:** 0.7–1.2 ms, growing slowly with length.
3. **The per-row sync bug grows with passage length:** about 11 µs per matched row, 45 ms at 4,096 tokens. It costs a third of the possible saving at long passages. Removing it would put the verifier-in-clock path within about 3 points of the mask-given path at every length (projection, not yet measured).
4. Two N45 findings still hold:
   - **the gate's fixed τ passes 87–100% of passage rows from 512 tokens up**, so the time saving at the real threshold equals full reuse;
   - first-token agreement with dense with full reuse is 75–88% (8 episodes per cell), so a length-normalized threshold and a quality check are still needed.
5. **The row-count sweep reproduces Ian's cliffs on this executor** (3.3).

## 6. Answer quality on long passages, and padding on real prompts (N47 + N48, 12/03)

**Setup.**
- Episodes: 64 new long-passage SQuAD episodes (16 each at L = 512, 1024, 2048 and 4096). They use the N42 chat format: instruction header, a 128-token passage from another article, the reusable passage, the question, and the assistant tail with an empty think block.
- Donor A holds the same passage after a different 128-token prefix.
- Quality: Last-rite's full-shape reference (`Reference.run`, same reuse math as the packed path) plus a greedy answer of up to 16 tokens.
- Time: the packed executor at `b520286`, mask given, one warm-up and 3 timed repeats.
- Code: `harness/kv_quality_len.py`; analysis `analysis/kv_quality_len_analysis.py` → `results/analysis/kv_quality_len/`; figure `figures/kv_quality_len.pdf`.
- Jobs:
  - N47 (514461) decoded answers for 55 of 64 episodes. Its timing output was then lost to a CSV-writer bug in my harness (fixed).
  - N48 (514472) re-ran the timing and padding part on all 64 episodes without decoding.

Reuse rules compared (header, prefix, question and tail rows are always fresh, about 180 rows):

| Rule | Passage rows reused |
|---|---|
| gate | layer-5 score s ≤ τ (5.35e-4, Ian's N42 threshold) |
| gate_norm | s × N / 640 ≤ τ (length-normalized) |
| top15 | all but the 15% highest-score rows (CacheBlend-style budget) |
| rand15 | all but a random 15% (control) |
| reuse_all | whole passage |

| Passage | Dense F1 | Time saved: gate / gate_norm / top15 / reuse_all | Answers identical to dense (gate, norm, top15, rand15, all) |
|---|---:|---|---|
| 512 (14 ep.) | 94.8 | 25.9 / 25.3 / 25.4 / 25.4% | 14, 14, 14, 14, 14 of 14 |
| 1024 (14) | 83.6 | 48.0 / 46.5 / 44.3 / 48.1% | 14, 14, 14, 13, 14 |
| 2048 (14) | 97.4 | 65.3 / 64.0 / 59.4 / 65.4% | 14, 14, 14, 14, 14 |
| 4096 (13) | 89.8 | 76.9 / 76.0 / 67.8 / 77.1% | 12, 13, 13, 13, 13 |

Findings:
1. **At matched quality, reuse saves 26% (512 tokens) to 77% (4,096 tokens) of prefill time.**
   - Reusing the whole passage gave exactly the dense answer in 55 of 55 episodes; F1 change 0.0 points, 95% CI [0, 0].
   - With 0 of 55 changed, the 95% upper bound on the rate of changed answers is about 5% (rule of three).
   - The two answers that changed (gate at 4K, rand15 at 1K) both gained F1.
2. **On this workload no recomputation rule is needed.** The gate, its length-normalized version and CacheBlend's 15% budget cannot be told apart from full reuse on quality. They only cost time: top15 gives up 9 points of saving at 4K.
   - Single-passage extractive QA with an unrelated prefix is insensitive to the donor's context.
   - Our 12/01 multi-passage results (N43, 2WikiMultihopQA: reused F1 at 0.75–0.86 of dense) show where recomputation matters: when the answer depends on attention across passages.
   - So the claim is scoped to "one reusable passage per request". Multi-passage reuse still needs selective recomputation.
3. **The 62–88% first-token agreement in N45/N46 was a prompt-format artifact.** Those episodes had no instruction or answer cue, so the first token was an unconstrained continuation. With the N42 chat format the answer is stable.
4. **Length normalization of τ did not matter here.** gate_norm still reuses 87–98% of rows, because the drift itself is small. It is the safer default and costs ≤ 1.5 points of saving.
5. **Padding did not help in this regime.** The table (one upper block's matrix multiplies, every row count 256–4,352) did flag the 832-row spike: 106 µs × 31 blocks ≈ 3.3 ms, matching the measured 3.9–4.4 ms. But on the real prompts:
   - The gate's active count is only 136–302 rows (mostly the ~180 always-fresh rows), and no large cliff lies there.
   - Padding the predicted-worst count saved +0.026 ms [−0.001, +0.054]; padding the gate's own count saved +0.002 ms [−0.018, +0.020]. Repeat noise is 0.05 ms.
   - Predicted and measured gains are unrelated (r = 0.13), so a single-block table is not a usable cost model.
   - Padding pays only when the active count lands on a real cliff (832, 896), which happens when little is reused at about 1K-token prompts (Ian's SWE cohorts). Then it needs a full-executor table like Ian's.
   - Treat it as a footnote, not a contribution.

## 7. Issues to send

1. **Last-rite:** replace the per-row `bool(keep[t])` sync (3.1), then rerun K4 with the verifier in the clock. This is the number the paper should quote.
2. **Ian:** the 832/896/704 cliffs are row-count kernel effects, and N46 shows they occur in Last-rite's SDPA executor too. Padding the active set is simpler than learning a per-shape curve, and it helps every policy.
3. **Both:** use one executor and one τ for every timed claim. Ian's executor times about 10 ms slower per request than Last-rite's on the same requests (part of that may be the different clocks: host wall time vs CUDA events), and it has no dense baseline. Last-rite's executor has one.
4. **Workloads:** time savings need long reusable spans. The SWE cohorts reuse about 2% of the prompt, and N42 passages are about 170 tokens.

## 8. Draft conclusions for the paper

- **Selective reuse pays at ~640-token prompts on the reworked executor:** 2.05 ms faster than dense with the mask given. With the verifier in the clock, a projected 1.1 ms faster once the sync bug is fixed (not yet measured).
- **Savings grow with the reusable passage** (N46): about 19% at 512 tokens, 43% at 1K, 64% at 2K and 77% at 4K, reusing the whole passage. Below about 300 tokens reuse does not pay.
- **At matched answer quality** (N47/N48, chat-format SQuAD, one reusable passage): 26–77% faster, and answers identical to dense in 55/55 episodes even with no recomputation. Multi-passage reuse (2Wiki, N43) is where recomputation is needed.
- **Routing between two cached copies is worth at most about 0.05–0.07 ms per request over metadata** on every timed cohort (SQuAD 24, SWE 24, SWE 32). That is about 0.2% of service time. History adds nothing measurable to it.
- **Implementation effects are larger than routing effects:**
  - per-row synchronization: 1.7 ms;
  - kernel-shape cliffs: up to 4.5 ms, about 0.2 ms per request on average;
  - executor choice: about 10 ms per request.
  These belong in the paper as the main systems lesson. Shape padding helps only where the active count hits a cliff; it gave nothing at the 136–302 active rows of high-reuse prompts (N48).
