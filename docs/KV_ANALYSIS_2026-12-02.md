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
