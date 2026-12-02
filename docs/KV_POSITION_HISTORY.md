# Does historical drift need its row position? Does closeness help?

## Results

Using the true row positions of historical L1 did not deliver a clear placement gain on the previously studied H100 workloads. **Restricting the new router to close metadata predictions had exactly zero effect on test placement.** Every test request where the aligned router disagreed with metadata was already inside the close group.

All numbers below are mean active passage rows saved per request on the test split, averaged within each article or task first. Positive savings favor the policy named first. Brackets give 95% paired family-bootstrap intervals.

| Comparison | SWE-agent, 85 requests / 41 tasks (primary) | SQuAD, 240 requests / 24 articles |
|---|---:|---:|
| Position-aware L1 versus metadata | −0.47 [−3.49, +2.24] | +0.09 [−0.22, +0.44] |
| True position versus shuffled position | −0.58 [−2.06, +0.40] | +0.11 [−0.08, +0.31] |
| True position versus a drift distribution without position | −0.19 [−0.64, +0.07] | +0.13 [−0.07, +0.36] |
| Close-only versus always allowing position-aware L1 | 0.00 [0, 0] | 0.00 [0, 0] |

On SQuAD validation the aligned model saved 0.29 rows over metadata [0.03, 0.64]. The smaller test result leaves that gain uncertain. SWE-agent validation showed −0.85 rows [−3.52, +0.95]. The two position summaries in this experiment were a linear trend across the passage and extra emphasis on its first eight rows. Other positional representations and richer verifier signals remain open.

### Interpreting the closeness rule

The existing cutoff is the median absolute metadata-predicted cost difference in training, separately for each workload. Predictions within 3.79 rows qualified on SWE-agent, and within 21.48 on SQuAD. We applied the same cutoff as in the mean-L1 experiment.

* On SWE-agent, the gate allowed history on 32 of 85 test requests. The aligned model changed 13 metadata choices within that group. Four saved rows, eight cost rows and one tied. On the other 53 requests both models already chose the same worker.
* On SQuAD, 127 of 240 requests qualified. The aligned model changed 40 choices within that group. Twelve saved rows, nine cost rows and nineteen tied. On the other 113 requests the choice always agreed.
* The rule did sometimes bind on validation. On SWE-agent it changed three choices relative to always allowing aligned L1, improving one and worsening two, with +0.009 rows saved per request overall. These results concern the chosen cutoff and the measured repair counts; we did not benchmark savings from skipping the L1 feature calculation.

A retrospective diagnostic separates where the opportunity lies from whether this router finds it. On SWE-agent, perfect placement could have saved 5.07 rows over metadata across all requests. Of those, 2.78 were inside the close group and 2.29 outside, expressed on the same all-request denominator. A policy permitted to override metadata only inside the gate therefore had access to about 55% of this benchmark's potential. Even a perfect filter on the aligned model's actual proposals would have recovered only 0.99 rows. Its adverse switches cost 1.46 on the same basis. On SQuAD all 0.60 rows of opportunity lay inside the gate. These ceilings use measured outcomes and describe the evaluated samples.

### Implication

Closeness identifies many requests where history might change a choice. It does not tell us that a change will help. A direct follow-up for the policy is to test the prior **verifier margin** (how far a prior row's score was above or below the reuse threshold) against prior L1 magnitude. Fit the same metadata model and request-level objective, keep the existing close-only comparator, and include a margin-only control. Hengliao already evaluated margin-based models on these archives. The purpose of a matched comparison would be to isolate the signal responsible for beneficial switches under this design. Any selected variant still needs fresh episodes. Neither new GPU time nor latency claims are warranted by this comparison alone.

## Experiment record and reproduction

1. Fixed the models, original train/validation/test splits, closeness cutoff, paired metrics and 16 equally weighted shuffle controls in the protocol at `b545e26`. Each control shuffles within a worker and preserves the drift distribution while breaking its correspondence to row position.
2. Trained on the original training families only and froze predictions in `655eae6`. All held-out predictions reproduced from pre-dispatch inputs. Tests cover preserving the distribution under shuffling, symmetry under worker exchange and invariance to a changed future action.
3. Joined predictions with the two measured worker costs after verifying the parent evaluation against Hengliao's raw NPZ files. The 645 validation and test episodes provide 1,290 worker costs in total. The archived benchmarks had already been analyzed, so the comparison is exploratory. No new Nano5 allocation was used.

From this checkout with the pinned Hengliao worktree described in `docs/KV_NANO5_HISTORY_GATE.md`, run:

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_position_history audit ../kv-hengliao-evidence
"$PY" -m analysis.kv_position_history evaluate ../kv-hengliao-evidence
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

The reports for N42 and N44 under `results/kv/position_history/` contain every family-level effect. The locks record the individual placement choices and the trained coefficients for reproducing predictions.
