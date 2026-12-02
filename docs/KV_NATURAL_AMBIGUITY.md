# When does verifier history change a natural SWE routing decision?

**Nine of 48 fresh metadata-ambiguous tasks had histories that differed by at least ten percentage points. History changed the route on three.** A target-timing pilot required six independent cases and four changed routes. The screen supplied nine distinct repositories and three switches, so no target timing was collected. This experiment establishes frequency and policy disagreement. The speed and quality outcomes of these switches remain unknown. [Frozen protocol](../results/kv/natural_ambiguity/protocol.md) · [Screen results](../results/kv/natural_ambiguity/summary.json)

## Which arrivals qualified?

We read three previously unscanned SWE shards, pinned to the existing dataset and tokenizer revisions. All 904 task IDs survived the prior-task exclusions. The inputs were original tool observations. For a recurring passage, we used four earlier full-length occurrences as A's origin, B's origin, A's completed verification prompt and B's completed verification prompt, respectively. The current request was the next occurrence. This constructs causal worker histories from a trajectory. The trace itself does not record actual worker assignments, cache retention or live queues.

| Successive criterion | Observation arrivals | Distinct tasks with at least one |
|---|---:|---:|
| All nonempty tool observations counted | 519,979 | 904 |
| Fifth or later occurrence of the same observation text | 112,154 | 770 |
| Previously unused passage hash and 256–420 eligible rows | 8,904 | 321 |
| All five views have 1,024 tokens | 8,904 | 321 |
| Donor origins differ | 2,697 | 295 |
| Arriving prompt differs from both origins | 1,321 | 224 |
| The donors' matching suffix lengths differ by at most 16 tokens | 833 | 179 |
| Frozen metadata forecasts also differ by at most 0.50 ms | **686** | **150** |

Metadata ambiguity occurred on 51.9% of the 1,321 eligible partial-reuse arrivals, or 0.132% of all counted arrivals. For each of the 150 tasks we retained its earliest qualifying event, then selected 48 tasks by hash across 37 repositories. The denominators below are task representatives. The other 102 representatives have no measured verifier histories in this experiment. [Cohort and sampling manifest](../results/kv/natural_ambiguity/cohort.json)

## What did the H100 probe establish?

Nano5 job 513708 measured the two historical failed-row fractions for each of the 48 tasks. The probe received the two origins and two historical prompts only. In this setup a failed row is one the verifier would recompute. A high fraction on one donor and a low fraction on the other can favor different placements, but the calibrated metadata router may already favor the donor history prefers.

- **9/48 (18.75%)** had a historical gap of at least ten percentage points. Across these nine, the median absolute gap was 20.2 percentage points.
- **6/9** kept the metadata choice even after adding history. **3/9** switched. As a fraction of the whole ambiguous task sample, the prespecified gated policy changed **3/48 (6.25%)**.
- The calibrated carry-forward and fitted metadata-plus-history policies chose the same worker on all nine joint cases. The suffix-only rule with metadata fallback also agreed with metadata on all nine. We preserved every agreement in the denominator and kept the original gate and sample size. [Frozen worker decisions and forecasts](../results/kv/natural_ambiguity/h100-lock.json) · [H100 accounting](../results/kv/natural_ambiguity/probe-accounting.txt)

| Task with a switch | Last failed rows A | Last failed rows B | Metadata → carry-forward | Current 1,024-token prompt equals a completed prior |
|---|---:|---:|---|---|
| ros-tooling/cross_compile-177 | 55/407 | 0/407 | A → B | Neither |
| glotzerlab/signac-622 | 66/317 | 2/317 | A → B | A's prior |
| iterative/dvc-6519 | 71/261 | 129/261 | B → A | Both priors |

## Implications for the policy

B always had the newer donor origin and the more recent completed verification because of the chronological assignment. B had the lower historical fraction in 8/9 joint cases. Carry-forward selected B in 8/9 and metadata selected B in 7/9. One switch favored the older donor, so recency alone does not reproduce every decision. We still need a most-recent-donor baseline to measure the independent value of verification.

Five of the nine joint requests, including two of the three switches, exactly repeated at least one completed verification prompt. An exact historical prompt on the same donor generation can supply previously measured repair work for that prompt. It does not imply that the whole target KV remains resident. These exact repeats, the intermediate single-repeat case and genuinely changed current prompts should be reported separately. Only one of the three switching requests differed from both prior prompts. This breakdown was diagnostic after the primary screen. [Prompt-equality audit](../results/kv/natural_ambiguity/exact-prior.json)

**Next decision.** Use the other 102 metadata-ambiguous representatives as a separately frozen replication. Keep this run's three switches in the discovery results. Compare the history policy with calibrated metadata, suffix and “choose the newer donor” under identical queues. Record whether zero, one or two historical prompts equal the target; evaluate a simple rule that reuses the known failure count where it is an exact replay. Lock the comparisons and timing sample before measuring any target. A reproducible positive result on changed prompts would support history transfer; a gain confined to exact repeats would support remembering earlier verification results for the same prompt and generation.

## Reproduction

Protocol commit `a0278e6` preceded source inspection. Commit `f2a1335` locked the natural roster before measuring the selected histories. One H100 was held for 14 seconds. The local CPU fallback was stopped when Nano5 became available; every reported verifier measurement came from the pinned H100 probe.

From the repository root, audit the committed 96 historical arrays, frozen cutoffs, input and output hashes, and per-task summary with the existing research environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_natural_ambiguity_report
"$py" -m unittest discover -s tests -p 'test_kv*.py'
```

On the original checkout with the pinned trajectory shards 3–5 under `../kv-natural-ambiguity-work`, the previous 96 training tasks, tokenizer and original N44 records, the following commands also regenerate the event funnel, protected input hashes, choices and exact-prior indicators. The data release is `nebius/SWE-agent-trajectories` at `68195a1450865274106246d0d0296a1d6807b88e`; the cohort manifest records the individual shard hashes.

```bash
"$py" -m analysis.kv_natural_ambiguity scan
"$py" -m analysis.kv_natural_ambiguity h100
"$py" -m analysis.kv_natural_ambiguity_report --exact-input-audit
```
