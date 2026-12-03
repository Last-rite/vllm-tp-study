# When does recurring tool text change a routing decision?

## Controlled result

More repeated tool text made the verifier's past observations available much more often. On this held-out panel those observations seldom changed execution, and the changes they made were worse at predicting whether reuse would clear the existing threshold. That is a result about this policy, threshold and workload. Client latency requires a physical serving experiment.

We used 48 repositories with 111 distinct repeated tools. Every run had 222 setup requests and the same 403 target slots. A changed-prefix request repeated the exact tool tokens after different preceding tokens. A fresh request replaced the tool. An exact-prefix request retained the first 4,064 donor tokens and changed the final 32. All prompts had 4,096 tokens. Within each of eight orders, arrivals, nominal load, service time and cache capacity were fixed across all mixtures. The two predictors and their calibration were frozen from earlier work. Target labels came from archived H100 verifier masks. The replay used only completed, worker-local observations for each decision. The held-out filters excluded 467 training or reserved repositories and 1,599 previously measured or fitting prompt hashes. [Protocol](../results/kv/recurrence_sweep/protocol.md) · [Input manifest](../results/kv/recurrence_sweep/inputs.json)

| Changed-prefix fraction of 403 targets | Changed targets | Targets with usable history | Metadata/history decisions that differed |
|---|---:|---:|---:|
| 0% | 0 | 0 | 0 |
| 10% | 40 | 25.75 | 0.25 |
| 25% | 101 | 67.50 | 1.25 |
| 50% | 202 | 138.13 | 1.38 |
| 75% | 302 | 217.50 | 1.75 |
| 100% | 403 | 298.88 | 2.00 |

Entries are mean counts per run for the primary four-lane cache-aware scheduler. At 100% recurrence, 74.2% of target slots had a usable history, and only 0.50% of target slots changed mode. Averaging the eight orders does not make them eight independent datasets. The all-exact control instead found a 4,064-token ordinary prefix on average 378.63 times out of 403. The all-fresh control had zero selective history. Disabling feedback also yielded zero available histories. [All 384 comparisons](../results/kv/recurrence_sweep/summary.json) · [Cold-history control](../results/kv/recurrence_sweep/cold-history.json)

**What the forecast got right.** A case cleared the policy's cutoff if the verifier actually accepted at least 820 of the 4,096 input rows. On the full-recurrence primary path the mean absolute error was 53.15 rows for metadata, 47.71 for metadata plus history and 59.07 for copying the previous count. The 5.44-row improvement for history had a 95% repository-bootstrap interval of −1.09 to +12.22 rows, with positive indicating improvement. Withholding one family at a time gave +4.36 to +6.86. The bootstrap describes variation among these sampled families and does not establish a general accuracy advantage. [Forecast and resampling results](../results/kv/recurrence_sweep/summary.json)

**What the mode choice got wrong.** The target tool was long enough to clear the cutoff in an average of 195 observable cases per run, across 41 repositories over all orders. The verifier actually accepted that many rows on just two appearances per run on average. Across the eight orders, three distinct origin/target pairs ever cleared the cutoff. All came from one repository, `devsnd/tinytag`. Metadata classified every primary-path appearance correctly. The history rule introduced on average 0.875 false reuse choices and 1.125 missed reuse choices. Its five distinct disagreements, covering four distinct origin/target pairs, all favored metadata on this endpoint. Earlier H100 work found that history could save time by avoiding expensive verification on a different panel. These results can coexist because a row threshold and measured service time are different outcomes. [Sealed choices and hardware eligibility](../results/kv/recurrence_sweep/h100-roster.json) · [Earlier physical measurements](KV_DEC3_EXTENSION_REPORT.md)

**Sensitivity to order and feedback costs.** At full recurrence, interleaving one, four and sixteen active tool tracks produced 71.13, 298.88 and 328.00 observable priors per run. With four tracks, choosing the shortest queue instead gave 296.75. All six combinations of order width and worker policy concentrated their mode switches in one family. The primary reference path performed 148.5 verification calls to acquire an observation when no usable prior was available per run, including setup. Their real costs would count in a deployment. The replay assigns every execution 140 ms to isolate availability and cannot establish a service or p95 gain. The new hardware gate required at least three families. No controlled-panel pair was retimed. [Sensitivity and counts](../results/kv/recurrence_sweep/summary.json)

## Independent natural traffic

We replayed twelve additional source segments, preserving their real eight-stream request order and all 79,579 arrivals. The traces supply order, so the arrival timestamps and two-worker service clock were modeled. These segments were new to this history replay. Earlier corpus-wide work had already examined coarse cache geometry on these shards. [Segment selection](../results/kv/recurrence_sweep/natural-roster.json)

| Natural traffic screen | Appearances | Share of all arrivals |
|---|---:|---:|
| Previously seen tool contents under a different preceding input | 19,047 | 23.94% |
| Completed, usable previous verifier observation on the selected worker, all lengths | 3,504 | 4.40% |
| Such observations at 4,096 tokens after the held-out exclusions | 1,735 | 2.18% |
| Also physically long enough to reach the 20% cutoff | 615 | 0.77% |
| Also lacking an ordinary prefix alternative on either worker | 605 | 0.76% |
| Historical count could change the choice at the frozen cutoff | 138 | 0.17% |

The last row spans 31 repositories. It is an upper bound computed before measuring past or current outcomes for those appearances. For the same request metadata, the historical predictor is linear in the prior accepted fraction before clipping and monotone calibration. Evaluating zero and full acceptance therefore bounds every possible choice. This check distinguishes a short tool, a missing local observation and a model insensitive to that observation. The estimate covers one tool per eligible request and the 4,096-token policy panel. [Natural counts](../results/kv/recurrence_sweep/natural.json) · [Bounds](../results/kv/recurrence_sweep/natural-bounds.json)

## What the H100 actually observed

A single Nano5 H100 measured all 136 distinct historical origin/previous-request pairs needed for the 138 potential disagreements. The Slurm job completed successfully in 26 allocated GPU-seconds. Its input contained the origin and previously completed request for each observation. No focal outcome was supplied to that decision. The identical frozen predictors then chose fresh on 136 appearances and verification on two; **they agreed on every appearance**. For the other 467 of the 605 eligible appearances without an ordinary alternative, agreement already followed from the analytical bound. Within this prespecified subset, the policies therefore made identical execution choices across **605/605**. We did not measure the service cost or output quality of their two shared verification choices, or serve this traffic live. [H100 accounting](../results/kv/recurrence_sweep/independent-recurrence-priors-accounting.json) · [Prospective choices](../results/kv/recurrence_sweep/natural-prior-choices.json)

**How close was the policy to acting differently?** The median previous observation accepted 294 candidate rows, equivalent to 7.18% of the 4,096-token focal input. Holding each request's metadata fixed, I found the nearest integer prior count that would make the historical policy disagree with metadata. The smallest required change was 87 rows, the median was 833, and none were within 32 rows. This distance is a property of the fitted forecast and cutoff. A change to the physical kernel, tool span, or worker waiting time can move the service break-even point independently. [Per-request threshold distances](../results/kv/recurrence_sweep/natural-distance.json)

## Research decision

The joint worker and execution comparison is complete. At the original modeled waits history changed zero of 2,364 eligible decisions. The wait-gap intervention identified one repeatable individual win and one repeatable individual loss. [Follow-up experiment](KV_JOINT_FINISH.md)

A fresh two-GPU run would send these eligible natural requests down identical execution paths under both fitted rules when worker assignments and histories are held fixed. The next informative comparison is a *joint worker and execution choice*. Select real requests where each of two workers has a viable but different cached donor, or where one worker's cache advantage could offset its longer wait. On held-out inputs, first pair optimized fresh and verified service measurements with the pre-dispatch wait gap. Test whether history changes which worker is predicted to finish first and whether the measured completion order agrees. Keep always-fresh and ordinary-prefix routing as comparators, and account for acquiring history. Require a repeatable advantage across several repositories before a two-GPU latency trial. This would directly test the proposed routing contribution under an input regime in which it can affect the destination.

## Reproduction

From the repository root, with the project's existing input and environment directories present, use the commands below. The preparation, replay and scoring commands run locally. The final command block applies to the frozen independent prior-only study and goes through the course's one-H100 dev Slurm job.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_recurrence_inputs
"$py" -m analysis.kv_recurrence_replay
"$py" -m analysis.kv_recurrence_natural
"$py" -m analysis.kv_recurrence_score lock
"$py" -m analysis.kv_recurrence_score reveal
"$py" -m analysis.kv_recurrence_summary
"$py" -m analysis.kv_recurrence_bounds
"$py" -m analysis.kv_recurrence_prior prepare
```

```bash
"$py" -m analysis.kv_recurrence_prior submit
"$py" -m analysis.kv_recurrence_prior collect
"$py" -m analysis.kv_recurrence_prior decide
"$py" -m analysis.kv_recurrence_distance
```

The single-submit guard preserves the original job receipt. For an existing completed run, use its saved decisions and receipt. The local summary can be regenerated from committed artifacts without the private full-text packets. [Engineering journal](KV_RECURRENCE_SWEEP_JOURNAL.md) · [Independent prior-only design](../results/kv/recurrence_sweep/natural-priors-design.json)
