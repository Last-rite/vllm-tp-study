# KV routing: analysis of the 12/02 results (CPU studies and GPU executor)

Analysis role, 2 December 2026. Inputs: Ian's branches up to `kv/ian-verifier-margin` (`e595b71`, contains
`kv/ian-input-settings` and `kv/ian-overlap-replication`) and Last-rite's `kv/executor` (`f64d547`).
New code here: `analysis/kv_e3_timing.py` → `results/analysis/kv_e3_timing/`.

## 1. Verification

| Check | Result |
|---|---|
| Ian's N42 gate study recomputed from his `N42-results.json` | metadata excess 0.604 rows, selective − metadata −0.096, worker gap 25.13: **identical** to `docs/KV_NANO5_HISTORY_GATE.md` |
| Ian's replication headline from `overlap_replication/report.json` | +0.688 rows over metadata, −0.734 over random: **identical** to `docs/KV_OVERLAP_REPLICATION.md` |
| E3 timing episodes vs Ian's N42 test split | all 240 requests match (24 articles) |
| Earlier E1 numbers (12/01 audit) | reproduced exactly |

## 2. Ian's CPU studies in one table

Rows saved per request by adding verifier history to the metadata router (positive = history helps).

| Study | Setting | History gain over metadata (95% CI) |
|---|---|---|
| Exact runs | 16 new articles, exact context-run features | −0.64 [−1.84, +0.44] |
| Training size | 8 / 16 / 32 training articles | +0.53 / +0.99 / +0.58 (all CIs include 0); 32−8 change +0.05 [−1.38, +1.34] |
| Input settings | repeated questions | 0 placements changed by L1 at 16 and 32 articles |
| Question owner | mixed vs new-only training on repeats | +0.13 [−0.89, +1.23] |
| Frozen overlap | 16 articles, fresh context | **+5.69 [+0.38, +12.38]** (2 articles = 70 of 91 rows) |
| Overlap replication | 32 new articles, fresh context | **+0.69 [−0.44, +1.91]**; vs random −0.73 |
| Nano5 history gate | our H100 N42 / N44 | −0.10 [−0.38, +0.17] / −1.02 [−3.46, +0.38] |
| Position history | N44 / N42 | −0.47 [−3.49, +2.24] / +0.09 [−0.22, +0.44] |
| Verifier margin | N44 / N42 | −0.04 [−0.23, +0.15] / −0.05 [−0.17, +0.02] |

**Pattern.** Every estimate is within about ±1 row of zero except one, and that one (+5.69) did not
replicate on 32 new articles (+0.69). Ian's own conclusions in each doc say the same. Across nine studies
with preregistered, sealed decisions there is no repeatable gain from history over metadata.

## 3. GPU executor timing (E3/K4, job 513187): what the data say

240 N42 test episodes, packed sparse executor (HF transformers, Qwen3-8B BF16, one H100), 4 repeats with
alternating A/B order, a dense (all-fresh, packed) baseline and same-donor reruns.

**Warm-up artifact (must be fixed in the executor's own summary).** Repeat 0 of every episode is a
first-call warm-up: it is more than 1.5× the warm median for 64% (dense), 99% (A) and 84% (B) of episodes
(median ≈70 ms vs ≈29–30 ms). The JSON summary medians include it (A 30.64, B 30.39, dense 29.42 ms), and
any split by `group` (= repeats {0,2} vs {1,3}) is contaminated: with it, "choose on one group, evaluate on
the other" comes out *worse than random* (−0.58 ms). After dropping repeat 0: within-episode SD ≈0.05 ms,
same-donor reruns differ by 0.07 ms, and run order changes times by ≤0.02 ms. All numbers below use repeats 1–3.

| Quantity | Value |
|---|---|
| Dense (packed all-fresh) median | 28.82 ms (prompt ≈643 tokens) |
| Sparse path cost model, fitted on A and B vs dense | **3.83 ms fixed overhead + 21.5 µs per active row** |
| Median rows skipped by reuse | 121 of 643 |
| Median extra time of the sparse path vs dense | **+1.19 ms (slower)** |
| Episodes where the better donor beats dense | 27.5% |
| Break-even rows skipped (3.83 ms / 21.5 µs) | ≈178 rows (≈28% of the prompt) |
| Mean A–B gap | 17.7 rows, 0.49 ms (7× the 0.07 ms rerun noise); time vs rows correlation 0.61, 17.8 µs/row |
| Split-repeat oracle (choose on one warm repeat, evaluate on the others) | **0.23 ms** saved vs random [0.20, 0.27] |
| Choose the donor with fewer active rows | 0.15 ms [0.10, 0.20] |
| Ian's frozen metadata router | **0.147 ms** [0.097, 0.201] (63% of the oracle) |
| History routers (L1 always / selective / margin / failed fraction) | 0.135–0.144 ms; vs metadata −0.013 to −0.003 ms |
| First token equal to the reference dense run | dense packed 97.5%, donor A 94.6%, donor B 95.0% |

Reading:
1. **The measured cost per row (21.5 µs) matches the analytical model's 19.7 µs** (H100 prefill fit × 31/36),
   so the row-based conclusions of all CPU studies translate to time as assumed.
2. **The sparse executor is slower than dense at these prompt lengths**: its fixed overhead (gather/scatter
   and packing in HF, ≈3.8 ms) exceeds what 121 skipped rows save (≈2.6 ms). Selective reuse only pays when
   more than ≈178 rows are skipped, which this gate reaches in about a quarter of the episodes.
3. **Routing is measurable but tiny**: the best possible choice between the two copies saves 0.23 ms per
   request (≈0.8% of 29 ms); metadata already gets 0.15 ms; history adds nothing in measured time either.
4. Half of the first-token disagreement is numerical: the packed all-fresh path already differs from the
   reference dense run on 2.5% of episodes in BF16.

## 4. Issues to fix or state

1. **E3 summary includes the warm-up repeat** (`report.median_ms_*` in `e3-test-o0_*.json`). Report warm medians
   and do the repeat split on warm repeats only; or add an explicit untimed warm-up call per episode and shape.
2. **Threshold mismatch**: E3 executed masks at τ = 1.09e-3 (Ian's E1 freeze), while Ian's N42 routers were fitted
   and decided at τ = 5.35e-4. The routers' choices were joined to E3 times anyway; at E3's τ they still save
   8.3 rows vs random. A matched-τ rerun would make the router-time join exact.
3. **Stock LMCache is incompatible** with vLLM 0.32's KV layout (K0); the HF packed executor is a correctness and
   timing reference, not an optimized implementation. A fused selective-attention path could shrink the 3.8 ms
   overhead; that is engineering, not something these results can claim.
4. K0/K1 cost was logged at the 6-minute cap per job (36 GPU-min worst case); actual jobs ended within about a minute.

## 5. Conclusions for the paper

- History-based routing between cached copies: **consistently no repeatable gain** over metadata, in rows
  (nine preregistered CPU studies, two H100 workloads, one 32-article replication) and now in **measured
  time** (−0.003 to −0.013 ms vs metadata on 240 H100 episodes).
- The whole routing opportunity is about 0.2 ms per request on these prompts, and the HF selective-prefill
  executor is ≈1.2 ms slower than dense, so a two-replica system would currently lose time by reusing at all.
- The method contributions stand: exact, cheap evaluation of the gate for all copy pairs (one shared 5-layer
  pass), sealed-decision evaluation, and a measured rows→time conversion (21.5 µs/row) that validates the model.

## 6. Recommended next step (one GPU job, optional)

The only open GPU question with a possible positive answer is **where selective reuse starts to beat dense**.
The fixed overhead (≈3.8 ms here) must be paid back at ≈21.5 µs per skipped row, so the reusable passage itself
must be long: more than ≈178 skipped rows. SQuAD passages (≈170 rows, of which ≈120 pass) and SWE-agent tool
outputs (≈165 rows) are too short to ever cross it, whatever the router does. A useful single job would run E3
(warm-up excluded, Ian's τ) on episodes with long reusable passages (for example 4–8 SQuAD paragraphs or a
QuALITY story chunk of 500–2,000 tokens) and report the measured break-even passage length, and whether the
3.8 ms overhead grows with prompt length. About 3–5 GPU-minutes. Further history-routing studies are not
recommended.

## 7. Follow-up run: where selective reuse beats dense (step N45, job on 12/02 22:13)

> **Update 12/03.** N45 used the executor at `f64d547` (≈3.8 ms fixed overhead). The rerun N46 on the reworked
> executor (`b520286`) saves time from 512 tokens (+7% to +20%), so the break-even below is superseded; the length trends
> and the τ finding still hold. See `docs/KV_ANALYSIS_2026-12-03.md` §5.

`harness/kv_breakeven.py` (episodes: one SQuAD dev article each, reusable passage = consecutive paragraphs cut to
L tokens, different 128-token prefixes per copy; timing: Last-rite's packed executor unchanged, one untimed
warm-up then 3 timed repeats per setting; reuse the lowest-gate-score fraction f of the passage).
40 episodes (8 per length) in 144 s on one H100. Analysis: `analysis/kv_breakeven_analysis.py`,
`results/analysis/kv_breakeven/`, figure `figures/kv_breakeven.pdf`.

Time saved versus dense (same packed implementation, all rows fresh), median over 8 episodes:

| Passage L (prompt) | Dense | f = 0.25 | 0.5 | 0.75 | 0.9 | 1.0 (whole passage) | Gate pass rate, τ 1.09e-3 / 5.35e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 (≈390) | 22.6 ms | −18.5% | −17.9% | −17.7% | −17.8% | −18.7% | 78% / 59% |
| 512 (≈650) | 29.6 ms | −3.4% | +5.6% | +8.0% | +7.7% | +8.0% | 94% / 87% |
| 1024 (≈1,160) | 45.7 ms | +8.3% | +20.6% | +33.5% | +35.1% | +34.8% | 98% / 95% |
| 2048 (≈2,190) | 86.3 ms | +16.0% | +33.7% | +49.6% | +58.1% | +58.5% | 99% / 98% |
| 4096 (≈4,230) | 194.5 ms | +16.3% | +36.8% | +57.0% | +66.8% | +73.0% | 100% / 100% |

Findings:
1. **Break-even is a passage of about 512 tokens.** Below it the GPU is under-used: skipping rows saves almost
   nothing (≈0 µs per row at 256), so the reuse path's ≈4 ms overhead makes it ≈18% slower whatever is reused.
   At 512 tokens reuse pays from about 35% of the passage; from 1,024 tokens even 25% reuse saves time, and
   reusing the whole passage saves 35% (1K), 59% (2K) and 73% (4K). The time per active row grows with prompt
   length (8 → 36 µs/row from 512 to 4K) because each active row attends over all N keys.
2. This explains E3: N42 passages are ≈170 tokens inside ≈640-token prompts, below break-even, hence +1.2 ms.
3. **The gate's threshold is not length-invariant.** The score is attention-weighted, and attention per row shrinks
   as the prompt grows, so at a fixed τ almost every row passes for long passages (≈100% at 2–4K). The time
   savings at the real thresholds therefore equal full reuse, but so does the quality risk: the first token
   matched the dense run in 62–88% of long-passage episodes with full reuse (8 episodes per cell, so only a
   rough signal). A length-normalized threshold (for example score × N, or a per-request quantile) and a
   quality check are needed before claiming these savings.
4. For routing, long passages are where the time is, but there the gate passes nearly all rows on both copies, so
   the choice between copies matters even less.
