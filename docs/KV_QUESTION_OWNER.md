# Does training on repeated questions change how the router uses the question's worker?

## Question and comparison

In the previous study both 16-article routers chose the worker that had seen the repeated question on 144/144 targets, and both 32-article routers chose the other worker on 144/144. Those were new-question-only fits, and the question and copied context always came from different workers in the repeat condition. This study changes the training mixture and crosses the two worker identities on a new holdout.

For each article make two contexts, each with the nearest 20 of 40 tokens copied from a different worker's verifier request. Ask three questions with each context: the new question, the same worker's earlier question, and the opposite worker's earlier question. Each repeated question appears with both contexts; the trailing question is the only change within a context. The leading 20 tokens stay fresh so no target is a complete historical replay. Both workers have the same passage and complete prior observations.

Train exact metadata and exact metadata + L1 with two curricula on identical articles. The new-only curriculum gives all training weight to the two new-question prompts. The mixed curriculum gives half to new questions, one quarter to same-worker repeats and one quarter to opposite-worker repeats. Both normalize to the same total fitting weight. The primary fit uses 16 training articles, with a nested eight-article stability check. The primary endpoint is the reduction in active rows on repeated questions when moving the L1 router from new-only to mixed training. Incremental L1 versus metadata is a separate contrast.

## Journal

1. Verified the previous branch on the remote at commit 37dab59 before starting this follow-up.
2. Continued the pinned shuffled SQuAD draw. Verified articles 33–48 exactly reproduce the previous holdout, now used only for training. Articles 49–64 form the new 16-article holdout. Checked titles, questions, contexts and passages for cross-family reuse.
3. Pinned the protocol and split and checked the two reusable training targets for all 16 training articles against archived scores and prompt digests. The remaining four training prompts per article require new model measurements. All six holdout prompts per article must be scored after the freeze.

## Reproduction

From the repository root, use the local Python environment and pinned inputs in `docs/KV_TRAINING_SIZE.md`. Training uses the archived training-size and input-setting studies and the matching preparation shards. All model work runs on the local CPU. Start in a new output tree containing the protocol when regenerating the experiment.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_question_owner_inputs
"$PY" -m analysis.kv_e1_probe prepare ../kv-e1-inputs ../kv-question-work/episodes.jsonl ../kv-question-work/paired
"$PY" -m analysis.kv_question_owner train
"$PY" -m analysis.kv_question_owner fit
"$PY" -m analysis.kv_question_owner freeze
"$PY" -m analysis.kv_question_owner audit
"$PY" -m analysis.kv_question_owner holdout
"$PY" -m analysis.kv_question_owner_report
```
