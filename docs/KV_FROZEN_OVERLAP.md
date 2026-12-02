# Does more context overlap make verifier history more useful?

## Study design and journal

1. Pinned the two new-only 16-article fits from the preceding question-owner experiment at commit c75941c. The earlier 20/40 experiment found a repeat-training effect of only +0.125 active rows per repeat and an incremental L1 gain of +1.172 under new-only training. The new study tests whether context overlap changes the available worker cost gap or the amount the frozen L1 router saves over its metadata-only counterpart.
2. Drew articles 65–80 from the pinned SQuAD ordering. Checked the 80 articles for duplicate context spans, passages and question IDs and confirmed the earlier training and evaluation families. Recorded the holdout identities, prompt-manifest digest and fit digest in the split before scoring.
3. Pinned the primary contrast to new questions at 40 versus 0 copied context tokens. The 20-token condition, previous questions from either worker and 32 complete replays serve as secondary analyses. Zero overlap means a fresh leading context; the passage stays cached. Each article supplies 15 distinct prompts. The three fresh prompts have no context owner and are evaluated once each.
4. Launch the unchanged Qwen3-8B CPU probe to prepare two donor caches and historical measurements per article. After preparation the pipeline freezes 480 worker choices, independently replays them, and measures both donors on each unique target. For each of the 32 full historical replays it also checks the corresponding worker's scores against the recorded historical scores.

## Reproduction

Use the local assets and Python environment described in the preceding question-owner experiment. From the repository root, run one stage at a time. Intermediate score files are checkpointed by article. The report contains the raw worker costs, per-article means, bootstrap intervals, captured fractions and paired contrasts.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
W=../kv-frozen-overlap-work
"$PY" -m analysis.kv_frozen_overlap_inputs
"$PY" -m analysis.kv_e1_probe prepare ../kv-e1-inputs "$W/episodes.jsonl" "$W/paired"
"$PY" -m analysis.kv_frozen_overlap freeze
"$PY" -m analysis.kv_frozen_overlap audit
"$PY" -m analysis.kv_frozen_overlap reveal
"$PY" -m analysis.kv_frozen_overlap_report
```
