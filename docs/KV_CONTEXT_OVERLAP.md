# How much of the context before a reused passage has to recur?

## Experiment

Start from eight SQuAD articles in the earlier follow-up. Each article has a target, a passage P, two cached copies of P, and a completed verifier request per copy. The two caches can have different values for the same token because their earlier context differs. Both replicas have exactly the same number of cached passage tokens and their queues have equal cost. A target always contains the whole of P, including in the zero-overlap condition.

For each prior request in turn, call its 40 context tokens U and the target's novel 40 context tokens Z. At 10 near, form Z[0:30] followed by U[30:40]. At 10 far, form U[0:10] followed by Z[10:40]. Apply the same construction at 0, 20, 30 and 40. A fixed newline, P, the question header and the new question follow each 40-token context. Each article has 15 distinct target prompts since both placements agree at full overlap and every zero-overlap prompt is identical. There are 96 new interior prompts and 24 previously measured endpoints.

The input change affects the true difference between each donor's cached values and the new request's values. Run a fresh causal forward through the first five Qwen3-8B blocks, and score each donor using the question's attention to each row. A row at or below the fixed threshold can be reused. Active rows include the remaining passage rows and all uncached input rows. Both policies select one of the same two donors before target verification. Positive savings mean the frozen metadata-plus-L1 router picked a donor requiring fewer active rows on average than the frozen metadata-only router. The latter can also see token overlap. An additional outcome measures the error when using the earlier worker-specific L1 value to predict that worker's current L1, averaging the absolute difference over passage rows. It is independent of the router's choice.

The fit, threshold, 160 decisions and exact token IDs (by digest) were sealed before probing. Average both assignments within each article and bootstrap the eight paired article observations. Equal weighting across doses and owners is an experimental design choice. The 0/40 outcomes and these eight articles were known from previous research. The six intermediate conditions are controlled extensions of those articles. Spliced text may cut through sentences. Near and far restore different parts of each real context. The rich metadata comparator uses set overlap in a trailing window of 32 tokens including the fixed delimiter, so it can react differently to the placements even at identical overlap counts.

## Results

Across these eight articles, the history router gained most at 30 and 40 copied tokens. At 10 and 20 the effects were smaller and inconsistent. All 24 unique endpoint donor-cost pairs reproduced the earlier results. On the 16 endpoints with archived per-row measurements, all three per-row quantities reproduced bit for bit. The table gives mean savings in active rows against the rich metadata router and the mean absolute error when carrying forward the copied worker's previous L1 reading.

| Copied tokens | Rows saved, near | Rows saved, far | Prior L1 error, near | Prior L1 error, far |
|---:|---:|---:|---:|---:|
| 0 | −1.0000 | −1.0000 | 0.002427 | 0.002427 |
| 10 | +1.5625 | +0.1875 | 0.002166 | 0.001642 |
| 20 | +0.2500 | −0.5625 | 0.001820 | 0.001279 |
| 30 | +3.6875 | +2.6875 | 0.001268 | 0.000808 |
| 40 | +4.8125 | +4.8125 | 0 | 0 |

![Measured savings and carried-forward L1 error across copied context lengths, with 95% paired-family bootstrap bands](../results/kv/context_overlap/overlap.png)

The prespecified 20-token difference in savings was +0.8125 rows per request, with a 95% paired article-bootstrap interval of [−1.6250, +3.3125]. Three articles favored near copying, four favored far copying and one tied. One Black Death assignment at 20 near had 21 identical adjacent tokens because the next token already matched. Excluding that whole article gives +1.643 [−0.429, +3.929]. The evidence leaves the sign of the placement effect open. The exploratory 30-token savings intervals against rich metadata were [+2.4375, +5.1875] near and [+1.0000, +4.5625] far. No production threshold was selected.

The earlier L1 became more accurate as more tokens recurred in either position. At every **partial** dose it was more accurate when copying the **start** of the context. At 20, copying the start gave about 30% lower error. The paired difference (near minus far) was +0.000541 [+0.000124, +0.000955]. A full match reproduces the causal input through P so the zero current-versus-prior L1 error is expected even with a different later question. The question can still change the attention-weighted repair verdict.

A gain over metadata is a difference between two policies. At 20 tokens, the near condition required 129.75 rows with metadata and 129.50 with L1. The far condition required 127.94 and 128.50 respectively. Thus a larger *relative* saving near P coexisted with a larger *absolute* L1-router cost. Candidate costs and the comparator's decisions both move. At 30, L1 required 126.19 rows near and 126.13 far, even though its gains over the comparator differed by one row. This is why the experiment cannot establish that placing overlap nearer the passage makes reuse inherently cheaper.

### Sensitivity to the comparison policy

Positive numbers below mean fewer active rows with L1. The opposite-owner diagnostic always picks the other worker given the identity of the earlier request we copied. At zero copied tokens that rule has no identified owner. The two original policies have coefficients frozen before the earlier signal sweep.

| Copied tokens and position | L1 vs original metadata | L1 vs original margin + MSE | L1 vs opposite owner |
|---|---:|---:|---:|
| 0, either | −1.2500 | +0.2500 | — |
| 10, near / far | +0.0625 / −0.1250 | 0 / +0.3750 | +0.0625 / −0.8750 |
| 20, near / far | +0.6875 / −0.1250 | −0.6875 / 0 | +0.3750 / −0.5000 |
| 30, near / far | +0.7500 / +0.9375 | +0.5000 / +2.0625 | +0.8125 / +1.0625 |
| 40, either | +1.9375 | +1.5000 | +0.6250 |

At full recurrence, L1 left only 0.5625 rows per request above the better donor in hindsight. For the next independent article set, compare L1 against a metadata-only router with access to the full 40-token context, including the exact matching run from each end. Fit both on the same mixture of recurrence lengths before evaluating them on unseen articles. This tests whether history adds information beyond the position and length of the overlap. End-to-end latency and answer quality need their own measurements.

## Relation to KVShare and a trace with real arrivals

KVShare uses variable-length exact token segments and evaluates cache hits on ShareGPT, InstructionV2, LMSys and WildChat. The multi-tenant serving experiment regulates the rate of human instructions, and its quality evaluations use GSM8K, DROP and SAMSum. The reported hit rates do not give the distribution of consecutive tokens that recur immediately before a passage relative to a worker's earlier verifier request. Our five context lengths are controlled interventions. [KVShare, Figures 3 and 6 and Section 5](https://arxiv.org/html/2503.16525v2)

RAGPulse releases ordered passage IDs and lengths. For each repeated passage in an arrival, look at its most recent appearance at a strictly earlier timestamp. Walk backwards through the two preceding passage lists while IDs agree and sum their published lengths. Count the arrival once if any reused passage meets a threshold. Of 34,987 arrivals, 25,829 contained a previously seen passage. At 1, 10, 20, 30 and 40 matching passage tokens, the counts were 8,669, 8,669, 8,668, 8,668 and 8,666 respectively. Thus 24.77% of all arrivals, or 33.55% of arrivals with a seen passage, had at least 40 tokens of preceding content identifiable from matching IDs. These counts assume identical rendering of an identical passage ID, exclude separators, and describe global prior appearances. Different passage IDs may still share a lexical suffix. The trace's granularity explains the almost flat curve and prevents estimating the true frequency of the 10/20/30-token conditions. Replica residency and whether a worker verified the earlier request are separate requirements.

The two-replica replay tracks the ordered preceding passage IDs from each worker's latest local hit since admission. Round-robin dispatch, cold LRU caches, all-miss admission and equal-timestamp snapshot rules follow E0. A cache hit supplies a simulated verifier observation. An empty earlier context is a valid observation with zero identifiable preceding tokens. Each column counts arrivals, and both workers must have observed the **same** passage.

| Passage tokens per worker | Both have history | At least one has ≥40 matching preceding tokens | Both have ≥40 on the same passage | Equal total hit tokens and both have history | Of those, at least one has ≥40 |
|---|---:|---:|---:|---:|---:|
| 16,384 | 2,034 | 300 | 70 | 325 | 52 |
| 65,536 | 13,536 | 2,023 | 232 | 1,556 | 224 |

At the larger budget, the condition nearest the paired experiment occurred on 224/1,556 equal-hit opportunities (14.4%), or 224/34,987 arrivals (0.64%). The two workers can have hits on other passages too. Multiplying these incidence counts by the probe's savings would require knowing the joint distribution of real donor costs and context overlap. [Pinned RAGPulse data](https://github.com/flashserve/RAGPulse/tree/7da286becf0f049b2bcb1e5a11d9ba8eb638eff4/data)

## Reproduction

Run from the repository root. For the published measurements, the report uses the archived target row scores, the historical row scores from the earlier sweep and the sealed decisions. To regenerate the figure use Python with Matplotlib.

```bash
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_context_overlap_report
python3 -m analysis.kv_context_overlap_plot
python3 -m analysis.kv_context_overlap_trace ../RAGPulse-kv-study/data
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

For a fresh model run, use the assets and preparation commands from `docs/KV_HISTORY_SWEEP.md` through generation of the donor and prior shards. The fixed fits and previous endpoint counts are already in Git. Use a new output directory to preserve the published seal. Expected workload is 160 decisions, 120 unique target forwards and 240 donor-score arrays.

```bash
PY=../kv-e1-inputs/.pilot-env/bin/python
OUT=$(mktemp -d)
cp results/kv/context_overlap/protocol.md "$OUT/"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_context_overlap freeze --out "$OUT"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_context_overlap reveal --out "$OUT"
"$PY" -m analysis.kv_context_overlap_report --out "$OUT"
```

The proposed comparison has since been run on 16 unseen articles. [Exact-context and L1 experiment](KV_EXACT_RUNS.md)
