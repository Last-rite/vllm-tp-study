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

The results make attention worth retaining as a candidate. They do not establish a transferable SWE-agent advantage. An already planned follow-up uses real trajectory order and reuses the frozen SWE-agent fits across 40 separate tasks. This directly tests whether the unweighted router would also have made the two placements that previously saved 41 rows relative to metadata.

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

### Chronological transfer status

Prepared historical-only inputs for the eight metadata-eligible chronological tasks. Both policies necessarily select the same worker on the other 32. The preflight excluded the current target context and action from the payload. Four old N44 control episodes supply reference raw drift for 1,718 rows. The 4,628 historical failure flags across controls and pilot histories must all reproduce; the raw controls must also match numerically and give identical threshold decisions. The previous chronological export contains only attention-weighted scores. Those scalars cannot reconstruct unweighted value drift.

The Nano5 connection requested keyboard-interactive authentication before job submission. Acquisition remains pending. This experiment used zero new GPU allocations. To regenerate the local bundle:

```bash
WORK=../kv-history-reliability-work/attention-transfer
"$PY" -m analysis.kv_attention_transfer prepare "$WORK"
```

After reconnecting, stage `history.json.gz`, `transfer-checksums`, [the probe](../harness/kv_attention_transfer.py) and [the three-minute dev job](../scripts/nano5/attention_transfer.sbatch) in a fresh sibling of the existing reference run. Link its five checksummed reference files from that run and use the existing pinned environment. The job collects historical measurements only. After fetching `scores.npz` into the local work directory and preserving the job log, run the following commands in order:

```bash
"$PY" -m analysis.kv_attention_transfer freeze "$WORK"
"$PY" -m analysis.kv_attention_transfer evaluate "$WORK"
```

The first verifies compatibility and saves choices. The second replays those choices before joining the saved target costs.
