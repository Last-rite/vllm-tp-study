# Does attention help a failed-fraction router?

On archived H100 measurements, attention weighting gave a small, fairly consistent advantage on SQuAD. On SWE-agent, the sign changed across splits and the positive test mean depended on one task. This comparison measures active rows at the verifier layer. Serving latency and answer quality remain separate questions.

## What changed

Both routers see the same request metadata and the same most recent completed observation for each donor. Both may override metadata only when its predicted worker-cost difference is inside the original cutoff. Both summarize an observation as the fraction of its rows over a threshold. The weighted version uses the attention-weighted value drift from the original verifier. The unweighted version uses mean absolute value drift across heads and dimensions. Each version fits its own ridge coefficients using the same training families, target costs and regularization.

We calibrated the unweighted historical threshold on training rows only, including zeros. On SWE-agent, each method flagged exactly 45,641 of 88,950 historical training rows (51.31%). On SQuAD, each flagged 115,794 of 199,392 (58.07%). Both policies were scored against the identical original attention-weighted target verifier. The question is whether *past* attention helps predict that future cost. The comparison removes both attention magnitude and the distribution of attention over rows and heads. It does not identify which aspect matters.

## Held-out results

Each savings estimate is a mean in active rows per request, with equal weight for each task or article after averaging its requests. Positive values favor the first policy named in the column. Intervals use 10,000 paired family bootstrap resamples. The last column counts requests where placements differed, ordered as weighted wins / equal costs / weighted losses.

| Workload and split | Requests / families | Weighted vs metadata | Unweighted vs metadata | Weighted vs unweighted [95% interval] | Differing placements |
|---|---:|---:|---:|---:|---:|
| SWE-agent validation | 80 / 36 | −1.477 | −1.025 | −0.451 [−1.319, +0.104] | 2 / 2 / 4 |
| **SWE-agent test (primary)** | **85 / 41** | **+0.575** | **−0.309** | **+0.884 [−0.567, +3.329]** | **2 / 0 / 2** |
| SQuAD validation | 240 / 24 | +0.204 | +0.083 | +0.121 [−0.042, +0.296] | 6 / 5 / 2 |
| SQuAD test | 240 / 24 | +0.133 | −0.058 | +0.192 [+0.004, +0.392] | 11 / 13 / 2 |

On SWE-agent test the weighted policy saved 91 and 3 rows on two requests and added 5 and 31 rows on two others. It routed the other 81 requests identically. In a post-hoc sensitivity check, omitting the task containing the 91-row saving changes the family-weighted mean from +0.884 to −0.231. On SQuAD test, changes affected 26 requests in 18 articles. Thirteen changed placements had identical costs. Eleven articles had a nonzero average effect. Both SQuAD split means favored weighting, though the validation interval included zero. These workloads and their test sets have informed earlier policy designs.

## Transfer to 40 chronological SWE-agent tasks

We applied the SWE-agent fits to the same 40 ordered trajectories used in the [chronological pilot](KV_CHRONOLOGICAL_PILOT.md). Both versions used each donor's latest completed observation. Thirty-two tasks were outside the frozen metadata cutoff. On the eight tasks where history could change the decision, the two versions chose the same worker seven times.

| Policy | Total active rows | Total saved vs metadata | Mean saved per task |
|---|---:|---:|---:|
| Metadata | 4,742 | 0 | Reference |
| Unweighted failed fraction | 4,707 | 35 | +0.875 |
| Attention-weighted failed fraction | 4,701 | 41 | +1.025 |

Both history policies captured the largest saving. On `sqlfluff__sqlfluff-3354`, each chose B, which required 126 rows to A’s 161. Only the weighted policy switched on `juju__juju-crashdump-54`, choosing B (111 rows) over A (117). On that task, weighted historical failure rates for A and B were 94.1% and 87.4%. Unweighted rates were 100% and 98.3%. Both features favored B, but only the weighted input and its frozen coefficients produced a predicted cost gap large enough to reverse the metadata choice. The experiment does not separately identify the effect of the fitted coefficient and the change in the input signal.

Attention weighting saved six additional rows across 40 tasks, or **0.150 per task** with a paired 95% bootstrap interval of **[0.000, 0.450]**. One changed placement drives the full difference. Of the weighted policy’s 41 rows saved over metadata, the unweighted policy also captured 35. The two policies shared the same recency and thresholding rules. The next informative test would freeze both policies and count how often they disagree across independent tasks before investing in a serving-time comparison.

## Engineering journal and reproduction

The protocol was fixed in `45d7513`. Commit `e045e16` fixes the training calibrations, fitted coefficients and all 645 validation and test placements before this analysis joined them to the held-out worker costs. CPU replay independently checked historical threshold counts, per-worker failure fractions and choices against the original H100 NPZ files at Hengliao's commit `c160addf782983527fe2e47ac22d242efd8b57ee`, along with the 1,290 held-out worker costs. The existing weighted policy reproduced its previous choices. All 52 KV tests passed.

From the checkout root, with the pinned teammate worktree at `../kv-hengliao-evidence` and the project Python environment:

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_attention_ablation audit ../kv-hengliao-evidence
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

The audit should print `audit N42` and `audit N44`. Per-request changes, both donor costs, and aggregate results are in the [SWE-agent result](../results/kv/attention_ablation/N44-results.json) and [SQuAD result](../results/kv/attention_ablation/N42-results.json). The [protocol](../results/kv/attention_ablation/protocol.md) and the two lock files beside it document calibration, fits and placements.

### Nano5 acquisition and offline replay

The first connection required authentication before submission. After reconnection, Slurm job 512950 ran on one H100 for **18 seconds**. All eight input-file checksums matched. The job measured 24 historical donor/context pairs across eight eligible tasks and four control episodes. The payload contained only the cached origins and the completed historical contexts. The current target never entered this GPU job.

All **4,628** weighted failure flags reproduced exactly. All **1,718** raw control drift values matched the originals with maximum absolute error **0**. Commit `c29ba57` sealed the 40 paired placements after the controls passed and before the transfer analysis joined the earlier target outcomes. A second CPU replay reconstructed the decisions using the raw historical arrays, recomputed both worker costs for each task from the original target arrays, and verified the reported totals and intervals. The target outcomes were already known from a different policy comparison; this is a frozen-policy transfer check.

From the checkout root, run the following to replay the transfer comparison from the checked-in measurements alone:

```bash
OPENBLAS_NUM_THREADS=1 ../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_attention_transfer audit results/kv/attention_ablation/transfer-measured
```

Expect 4,628 verified flags, 1,718 verified raw controls, and totals of 4,742 (metadata), 4,707 (unweighted), and 4,701 (weighted). The [per-task choices](../results/kv/attention_ablation/transfer-lock.json), [paired result](../results/kv/attention_ablation/transfer-results.json), and [raw measurements and job record](../results/kv/attention_ablation/transfer-measured/) support the result.
