# Does training on repeated questions change how the router uses the question's worker?

## Result

Mixed training changed how the router placed repeated questions. On the primary 16-article fit, the router with historical L1 sent **58 of 64** repeats to the worker that had seen the question under new-only training, falling to **35 of 64** under mixed training. Its average cost went from **129.031 to 128.906 active layer-five rows per request**, a saving of **0.125 rows** (95% article-paired bootstrap interval **−0.891 to +1.234**). This sample supports a change in routing behavior. The cost data allow either a modest saving or a modest regression.

### Effect of training on repeats

Both columns use exact metadata plus historical L1. Only the training mixture changes. Positive savings mean fewer active rows with mixed training. The 64-repeat row pools the first two rows, with both context owners tested for each article.

| Held-out question and context | Requests | New-only training | Mixed training | Rows saved per request (95% interval) |
|---|---:|---:|---:|---:|
| Question and copied context from same worker | 32 | 128.844 | 128.781 | +0.063 (−1.156 to +1.438) |
| Question and copied context from opposite workers | 32 | 129.219 | 129.031 | +0.188 (−0.906 to +1.344) |
| All repeated questions | 64 | 129.031 | 128.906 | +0.125 (−0.891 to +1.234) |
| New question | 32 | 130.813 | 131.188 | −0.375 (−1.125 to +0.125) |

Of the 23 repeated-question placements that changed, nine saved 57 rows combined, thirteen added 49, and one tied. That gives eight rows saved across 64 repeats. On the 32 new questions, mixed training cost twelve extra rows. Across all 96 prompts in this particular test mixture, it cost four extra rows. Five of the sixteen articles improved on repeats, seven worsened and four tied. The difference in training benefit between the same-worker and opposite-worker groups was −0.125 rows (95% interval −1.313 to +1.156).

Choosing the worker that had seen the question was cheaper on 17/32 same-worker requests and 15/32 opposite-worker requests, with one tie in each group. Across all repeats it was cheaper 32 times, dearer 30 times and tied twice. Both workers were measured for every request, so these counts are directly observable. A router that could see both costs in advance would average 126.703 rows on repeats, 2.203 below the mixed L1 router. That is an upper bound on what better placement could save in this setup.

### Effect of adding historical L1

Here the training mixture is held fixed and only the router's access to historical L1 changes. The comparison baseline is a separately fitted metadata-only router with access to the same context and question features.

| Training on 16 articles, evaluating all 64 repeats | Metadata only | Metadata + L1 | Rows saved by L1 (95% interval) |
|---|---:|---:|---:|
| New questions only | 130.203 | 129.031 | +1.172 (+0.219 to +2.234) |
| Mix of new and repeated questions | 129.844 | 128.906 | +0.938 (−0.453 to +2.438) |

Under mixed training, L1's mean incremental saving was 1.625 rows on same-worker repeats, 0.250 on opposite-worker repeats and 1.031 on new questions. The descriptive eight-training-article check yielded +0.375 rows from mixed versus new-only training on repeats (−0.844 to +1.625), but adding L1 to mixed metadata cost 0.297 rows per repeat. The eight-article fit shares its holdout and half its training articles with the primary fit.

### Implication for the next experiment

Keep the new-only metadata and metadata + L1 pair as the reference. Test that pair with frozen fits on another independent set of articles, crossing fresh, partial and full context overlap with the same question-owner conditions. Measure the available gap between the two workers and how much of that gap the router captures at each overlap. This tests whether context recurrence changes the value of history. The current experiment held overlap at 20/40 tokens nearest the passage, so it cannot establish that relationship. All costs here are layer-five row counts from a CPU model probe. GPU latency and answer quality require separate measurements.

## Question and comparison

In the previous study both 16-article routers chose the worker that had seen the repeated question on 144/144 targets, and both 32-article routers chose the other worker on 144/144. Those were new-question-only fits, and the question and copied context always came from different workers in the repeat condition. This study changes the training mixture and crosses the two worker identities on a new holdout.

For each article make two contexts, each with the nearest 20 of 40 tokens copied from a different worker's verifier request. Ask three questions with each context: the new question, the same worker's earlier question, and the opposite worker's earlier question. Each repeated question appears with both contexts; the trailing question is the only change within a context. The leading 20 tokens stay fresh so no target is a complete historical replay. Both workers have the same passage and complete prior observations.

Train exact metadata and exact metadata + L1 with two curricula on identical articles. The new-only curriculum gives all training weight to the two new-question prompts. The mixed curriculum gives half to new questions, one quarter to same-worker repeats and one quarter to opposite-worker repeats. Both normalize to the same total fitting weight. The primary fit uses 16 training articles, with a nested eight-article stability check. The primary endpoint is the reduction in active rows on repeated questions when moving the L1 router from new-only to mixed training. Incremental L1 versus metadata is a separate contrast.

## Journal

1. Verified the previous branch on the remote at commit 37dab59 before starting this follow-up.
2. Continued the pinned shuffled SQuAD draw. Verified articles 33–48 exactly reproduce the previous holdout, now used only for training. Articles 49–64 form the new 16-article holdout. Checked titles, questions, contexts and passages for cross-family reuse.
3. Pinned the protocol and split and checked the two reusable training targets for all 16 training articles against archived scores and prompt digests. The remaining four training prompts per article require new model measurements. All six holdout prompts per article must be scored after the freeze.
4. Added a synthetic paired-cost check covering favorable and adverse routing changes, worker preferences and the distinction between curriculum savings and incremental L1 savings. All 38 KV tests passed.
5. Froze the eight fits and all 768 placements, replayed the choices from pre-dispatch inputs and saved the freeze at commit `f472d8f`. Measured all 96 target prompts on the 16 fresh articles.
6. Verified each target's raw score arrays against the freeze, independently reconstructed both worker costs for every prompt, and reproduced the subgroup means for all eight routers. `results/kv/question_owner/report.json` contains every choice, measured cost, article-level contrast and interval. The `observations/` and `training_scores/` subdirectories retain the raw scores.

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
