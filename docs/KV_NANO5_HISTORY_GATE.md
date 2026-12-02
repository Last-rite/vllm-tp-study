# Does selective verifier history improve placement on Nano5 probe data?

## Finding

A software gate that uses past L1 drift only when the metadata prediction is close produced no repeatable row saving on two measured Nano5 workloads. Metadata alone selected near-optimal workers on SQuAD. The SWE-agent benchmark had more opportunity, but the historical drift feature rarely identified a beneficial switch. This is an offline placement experiment with actual H100 scores for both workers.

| Held-out H100 workload | Episodes / independent families | Mean gap between workers | Rows metadata could still save with perfect placement | Rows saved by selective L1 over metadata (95% interval) | Rows saved by metadata over random | Rows saved by selective L1 over random |
|---|---:|---:|---:|---:|---:|---:|
| N42 SQuAD | 240 / 24 articles | 25.13 | 0.60 | −0.10 (−0.38 to +0.17) | 11.96 | 11.86 |
| N44 SWE-agent | 85 / 41 tasks | 21.45 | 5.07 | −1.02 (−3.46 to +0.38) | 5.66 | 4.64 |

One unit is one active passage row per request, averaged within each family and then across families. Positive savings favor the named policy. Uniform random cost is the exact midpoint of both measured worker costs. Separate validation-family estimates for selective versus metadata were +0.10 rows on N42 and −0.96 on N44. On both test sets, always using L1 had the same mean cost as using it selectively. N44 had one different decision between those policies with equal measured cost.

## Why the gate had little value

* **SQuAD.** Metadata picked a cheapest worker on every one of the 113 test episodes where it predicted a large gap. The gate permitted L1 on the other 127. Within the full test set, L1 switched the worker 33 times, with eight improvements, ten regressions and fifteen cost ties. The large gap between the two donors therefore says little about the incremental value of history once the router already sees their contexts.
* **SWE-agent.** The gate permitted L1 on 32 of 85 test episodes and changed 13 decisions. Three improved, six worsened and four tied. A retrospective bound quantifies what could be recovered by screening these particular switches. Accepting only the beneficial proposed switches would have saved **0.26 rows** over metadata across all test families. The corresponding bound on SQuAD was **0.17**. This uses both target outcomes and is only a diagnostic ceiling for the fixed proposals. For SWE-agent, **5.07** rows of ideal placement opportunity versus only **0.26** reachable by screening the proposals points to the choice of proposed worker changes as the larger problem.

The preceding CPU replication used a different model, shorter contexts and synthetic variations of SQuAD questions with a shared passage. It found +0.69 rows over metadata on fresh leading contexts (95% interval −0.44 to +1.91). The Nano5 comparison tests the same practical question under different workloads and model inputs. The three studies do not isolate a CPU-versus-GPU effect.

## What Hengliao measured and what this adds

The source is `hengliao/p1-p3-routing-results` at `c160addf782983527fe2e47ac22d242efd8b57ee`. N42 (job 510938) exported two-donor measurements from Qwen3-8B BF16 on an H100 for 1,120 SQuAD episodes. N44 (job 511900) produced 420 episodes from recurring tool outputs in SWE-agent trajectories. Both measured block-4 verifier scores for both logical donors. N44 sampled the donor, prime and target roles from distinct histories, so its logical order establishes a constructed replay. Its target verifier uses observed subsequent action tokens. Our router has access only to the context **before** the shared passage and earlier measurements. A regression test changes the trailing action and checks that the decision inputs stay identical.

Hengliao's fit audit evaluated several prediction models and combined validation and test as held-out data. We trained two matched request-level models separately per workload, using the native train split. Both see the same context suffix lengths, token overlaps and positional shifts against each worker's donor and previous verifier context. The augmented model adds one historical L1 feature. The selective policy permits this augmentation only when the metadata-predicted absolute cost difference falls in the lower half of training, weighted by family. The thresholds were 21.48 predicted rows for N42 and 3.79 for N44. All choices were fixed before joining target outcomes from validation or test. This is a new comparison on previously studied data. Each interval resamples complete articles or tasks, with no multiple-comparison adjustment.

## Nano5 decision and teammate handoff

Keep metadata as the default for a two-replica prototype. Defer a live two-H100 comparison of this selective policy. The H100 rows provide little scope for that policy to improve on metadata, and a row count alone cannot predict the latency of gathering KV or running sparse attention.

The next useful GPU result in the original plan is the executor owner's **single-H100 paired timing with fixed donor states**, once the forced sparse and full-shape paths agree. For a performance claim, record per-layer query counts and synchronized service time for both alternatives, alternate AB/BA order, run an identical-donor A/A noise control and use different repeats for oracle selection and evaluation. For the quality check, report matched dense and routed answers under the same threshold. Hengliao's separate 333-request quality run at pass0.50 reported −1.54 F1 points versus dense (reported interval −3.61 to +0.52); that run does not establish the project's proposed one-point quality budget for this policy. The N43 run was interrupted. The two-GPU P3 split/pooled simulation and the existing transfer microbenchmarks answer different questions from paired sparse service time. This study consumed zero additional Nano5 SU.

## Reproduction

Use the local scientific Python environment from the routing study and a separate worktree of Hengliao's revision. The code checks the Git blob IDs of both compressed episode and Parquet sources. The protocol was committed at `ae01615` and the locked placements at `abe5f80`. From Ian's repository root with this experiment checked out, run:

```bash
git fetch origin hengliao/p1-p3-routing-results
git worktree add --detach ../kv-hengliao-evidence c160addf782983527fe2e47ac22d242efd8b57ee  # once
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_nano5_history_gate audit ../kv-hengliao-evidence
"$PY" -m analysis.kv_nano5_history_gate evaluate ../kv-hengliao-evidence
"$PY" -m analysis.kv_nano5_history_gate verify ../kv-hengliao-evidence
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

Expect audit, evaluate and verify completion lines for both N42 and N44. Verification independently reconstructs all 1,290 validation and test worker costs from the original H100 NPZ arrays and checks them against the episode-level results. The resulting JSON contains 480 and 165 validation-plus-test decisions respectively, both costs for each episode and article/task-weighted summaries. Full inputs and their source checksums, policy coefficients and membership in the low-gap group are bound in each lock. The original acquisition jobs recorded a dirty probe checkout, so Git pins the exported observations precisely while an independent rerun of the original H100 probe has weaker provenance.
