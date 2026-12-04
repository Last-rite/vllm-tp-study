# Does a second verifier observation improve routing?

On 40 previously unseen SWE-agent tasks measured on Nano5, the policy using the most recent verifier observation per donor saved **41 active rows** relative to metadata alone. Averaging two observations saved **6**. Requiring the observations to agree before using their average produced exactly the same placements as averaging alone. One request explains the entire 35-row difference.

An active row is a token row of the recurring tool output whose verifier score exceeds the reuse threshold. Fewer active rows indicate less potential recomputation. This experiment measured rows at the verifier layer. It did not time a serving system or score generated answers.

## What the scheduler saw

Each request came from a single recorded trajectory in which the same tool output appeared in seven distinct contexts. In time order, the first two occurrences supplied cached copies A and B. The next four supplied completed observations A1, B1, A2, B2. We then routed the seventh occurrence. These A/B worker assignments are simulated. The sequence of tool outputs and contexts is from the actual trajectory.

Metadata describes how the current prefix compares to each donor's origin and most recent context. The history feature is the fraction of rows that failed the verifier on an earlier use of that donor. We froze the previously fitted N44 coefficients, threshold and definition of a close metadata prediction. When the metadata prediction was close, the latest policy could override it using A2 and B2. The averaging policy used both earlier fractions for each donor. The agreement policy used that average only when both observations strictly favored the same donor. All three used metadata for the other requests. Target verifier scores and the recorded assistant action following the target were unavailable to the placement decision.

## Results

| Policy | Active rows over 40 requests | Total rows saved vs metadata | Mean saved per request, paired 95% interval |
|---|---:|---:|---:|
| Metadata only | 4,742 | 0 | Reference |
| Latest observation | 4,701 | 41 | +1.025 [0, +2.925] |
| Average of two observations | 4,736 | 6 | +0.150 [0, +0.450] |
| Average only on agreement | 4,736 | 6 | +0.150 [0, +0.450] |
| Best possible placement given both target outcomes | 4,616 | 126 | +3.150 [+0.900, +5.950] |

Uniform random routing would average 4,911 total active rows over repeated random placements. Each task contributes one request. We used 10,000 paired bootstrap resamples by task. The agreement policy's saving relative to latest was **−0.875 rows per request [−2.625, 0]**. With only one differing placement, the interval reaches zero and this sample gives little precision about performance on new tasks.

### Where the 41 rows came from

* On `juju__juju-crashdump-54`, metadata chose A (117 rows). Both historical observations favored B. All three history policies switched to B (111), saving six rows.
* On `sqlfluff__sqlfluff-3354`, the earlier failed fractions slightly favored A (21.57% vs 23.73%). The latest fractions favored B (31.76% vs 27.06%). Metadata chose A (161 rows). The latest policy switched to B (126), saving 35 rows. Averaging the two comparisons reduced the signal enough for the fitted router to stay with A. The agreement policy also stayed with A because the comparisons conflicted.
* On the other 38 requests all four policies picked the same worker. Metadata was close on 8 of 40. The observations agreed on 26 of 40, including 4 of those 8. Adding the agreement requirement to averaging changed zero placements, so its incremental effect here was zero.

An oracle could save 126 rows over metadata by seeing both target outcomes. Of those, 53 were available inside the close group and 73 outside it. The latest policy captured 41 of the 53 eligible rows. The remaining 73 identify a limitation of the fixed cutoff. A real scheduler would need to identify the better donor *before dispatch* to recover any of them.

**Policy implication.** Keep the latest-observation policy as the comparator for the next independent cohort. The next low-cost step is to count metadata-close requests across new tasks on CPU using the frozen cutoff. Predeclare a representative evaluation or a stratified sample with population weights before collecting GPU labels. More independent placement differences would help distinguish useful recency from a single favorable request. This pilot sampled one shard, one recurring-tool-output workload and one example per task.

## Engineering journal

1. Froze the chronology screen in `b49c249`. Screened all 6,670 trajectories across 307 tasks in the first shard. There were 761 qualifying trajectory/output combinations and 177 qualifying tasks. After excluding 137 tasks present anywhere in the prior N44 export, 40 remained. Matched one distinct tool output to each. The first shard met the prespecified pilot minimum.
2. Froze the roster, policy comparisons and numerical controls in `d06135b`. Each control uses one of the first four archived N44 episodes. Together they cover 16 worker/context pairs and 3,436 row decisions. The first H100 run (Slurm 512796, 9 seconds) matched 3,419 rows but missed one pair’s active-count tolerance. It stopped before producing pilot outcomes.
3. Recorded the retry design in `2638c15`, then added raw score persistence in `36e08a3`. The retry used the original attention capture and Qwen3 model blocks with the reference PyTorch and Transformers versions. Eligibility, policy fits, target inputs and all control tolerances were the same. Job 512812 matched all 3,436 control decisions, saved all 40 placements per policy, then measured both possible target outcomes for each task. Slurm recorded 31 seconds on one H100. Combined allocation across the two jobs was 40 H100-seconds.
4. Rebuilt all six metadata inputs from the frozen token inputs on CPU. Independently recomputed the 160 historical failed fractions, four policies' selections on each task and 80 target-worker costs from their saved row scores. The CPU replay recovered the Nano5 choices and outcomes exactly.

## Reproduce the results locally

From this checkout, with the project's scientific Python environment, the first command below verifies the checked-in row scores and reproduces the table. It needs neither a GPU nor a model download.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_chronological_report
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

Expected totals are metadata 4742, latest 4701, averaged 4736, agreement 4736, oracle 4616 and random expectation 4911. Read the per-request decisions, both alternatives' costs, raw per-token scores, dispatch feature deltas, environment versions and job log in [measured](../results/kv/chronological_history/measured/). The [machine-readable summary](../results/kv/chronological_history/pilot-results.json) contains intervals, counts and signs.

For a full input audit, put shard 0 in `../kv-history-reliability-work/shard0.parquet`, the Qwen tokenizer in `../kv-e1-inputs/tokenizer.json`, and Hengliao’s checkout at commit `c160addf782983527fe2e47ac22d242efd8b57ee` in `../kv-hengliao-evidence`. The screen checks the tokenizer and shard SHA-256. The final audit checks the digest of the tokenized episodes and reconstructs the dispatch metadata. [Pinned trajectory dataset](https://huggingface.co/datasets/nebius/SWE-agent-trajectories/tree/68195a1450865274106246d0d0296a1d6807b88e)

```bash
"$PY" -m analysis.kv_chronological_history 0
"$PY" -m analysis.kv_chronological_prepare
"$PY" -m analysis.kv_chronological_report --audit-inputs
```

The [pilot protocol](../results/kv/chronological_history/pilot-protocol.md) records the predeclared comparisons. The [reference job](../scripts/nano5/chronological_reference.sbatch) and the [acquisition checksums](../results/kv/chronological_history/measured/reference-checksums) identify the successful GPU acquisition.
