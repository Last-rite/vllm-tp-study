# When does historical L1 help on the learning-curve holdout?

## Findings

On the 32-article fit with **new questions**, mean rows saved by adding L1 were −0.125, +0.563, +0.906, +0.531 and +1.000 at 0, 10, 20, 30 and 40 copied tokens. The curve did not increase steadily. At 20 tokens the near and far gains were +2.000 and −0.188; the article-paired position difference was +2.188 [−0.563, +6.375]. At 30 tokens they were +1.875 and −0.813, a +2.688 difference [+0.375, +5.813]. A degree of recurrence can be informative without defining a reliable deployment cutoff. These are descriptive comparisons on 16 articles and several cells were examined.

The nearest analogue to the original full-recurrence finding was +1.000 rows at 40 tokens with a new question [−0.625, +2.938]. Paired directly with zero overlap on the same articles, full recurrence raised L1's gain by +1.125 [−1.188, +3.375]. Extending a fresh context by 128 tokens also gave a +1.000 average L1 gain with a new question [−0.188, +2.500]. All six policies made identical placements before and after the extension at a fixed question. Their choices could still save different numbers of rows because the extension changed donor costs. Raw prompt lengths and absolute passage positions changed together.

### Why did the repeated-question curves reach exactly zero?

For each question repeat, one worker had seen that exact question. On **all 144 distinct repeated-question targets**, adding L1 changed zero placements for the 16-article fit and zero for the 32-article fit. Each model pair consequently incurred identical costs at every dose and on extended prompts. The zero interval is a feature of these observed choices. It gives no guarantee for future repeated questions. The cheap worker still varied: even at full recurrence, the 32-article pair left 3.875 rows/request above the best donor.

| Training articles | Metadata chose the worker that saw this question | Metadata + L1 chose that worker | Placements changed by L1 |
|---:|---:|---:|---:|
| 8 | 0/144 | 92/144 | 92/144 |
| 16 | 144/144 | 144/144 | 0/144 |
| 32 | 0/144 | 0/144 | 0/144 |

The 16- and 32-article pairs therefore have different behaviors despite identical incremental gains of zero. At full recurrence with a repeated question the two 16-article policies used 127.313 rows apiece and the two 32-article policies used 128.938. The 8-article pair diverged: L1 saved 2.875 rows here but cost 1.125 rows at zero overlap with a repeated question. Across the equal five-dose mixture, the repeated-question L1 gains were +0.650, zero and zero at sizes 8, 16 and 32. Corresponding new-question gains were +0.525, +0.994 and +0.575.

The nested training mixture used new questions throughout. The feature measuring token-set dissimilarity between the incoming and prior question ranged from 0.50 to 0.958 across the 64 worker/article pairs at training size 32. Repeating a question gives its earlier worker a value of **zero**, outside this training range. The learned coefficient for question dissimilarity changed sign between the 16- and 32-article fits in both arms. This helps explain why the observed direction is sensitive to training. It does not establish the best worker for repeated questions.

Across the 144 fixed-context comparisons, changing only the question flipped the verifier's reuse decision for 3,857 of 39,780 donor rows (9.7%) and strictly reversed which worker was cheaper in 13 pairs. At size 32 the repeat-minus-new change in the incremental value of L1 averaged −0.575 rows over the standard five-dose mixture [−1.488, +0.288]. A targeted follow-up would include exact question repeats on either worker in training, balance whether the question and context recur on the same or opposite worker, and evaluate on new articles. This would test whether the strong worker preferences arise mainly from extrapolating the question feature.

[All setting tables, headroom, training-size changes and intervals](../results/kv/size_input_settings/tables.md) · [Numerical results](../results/kv/size_input_settings/report.json)

![Incremental L1 savings by question type, training size and copied context length](../results/kv/size_input_settings/input_savings.png)

## Design and journal

The reference policy uses passage, question and context metadata, including the exact matching runs at both ends of the 40-token window before the passage. The augmented policy additionally uses the earlier verifier's per-row L1 distance. The three model pairs were trained on 8, 16 and 32 articles. Keep their coefficients and decision rule frozen and use the same 16 holdout articles, both donor caches, both earlier observations, equal cache coverage and equal queues.

1. Replayed all pre-existing new-question choices and confirmed exact agreement on the original 160 weighted settings. Each article contributed eight distinct targets because near and far agree at zero and full overlap.
2. For each fixed prefix, replaced the new question with the earlier question asked on the other worker. The context owner and question owner differ, even at full recurrence, so the repeated condition never replays an entire historical request. Also prepended 128 article tokens to the novel 40-token context, as in the earlier input-setting experiment, and tested both questions. The extension changes content, length and passage offset at once. Both extended and ordinary prompts use the 40 content tokens immediately preceding the delimiter for exact-run features. The other metadata retain the actual passage offset. Shift was constant in training. The extension is an out-of-training-setting stress test.
3. Locked all 352 weighted setting records for each of the six routers before scoring any new target. Across 16 articles there are 128 known targets and 160 new targets. Each distinct new target gets a real local five-block Qwen3-8B forward and both candidate donors are scored against it. The model, threshold and attention-weighted verifier are the same as in the nested-size experiment.
4. Summarize each condition by article before taking means or bootstrap intervals. The full-minus-fresh, repeated-minus-new and interaction estimates are paired on article. Dose comparisons average the two placements. For intervals on the overall question effect, weight the five doses equally. Counts of physical question-only gate flips use distinct prompts. The same articles supplied the previously examined new-question results, and the intervals across these descriptive cells have no multiplicity adjustment.

## Reproduce

Run the report using committed scores and choices from both studies. Costs are active input rows. A positive saving equals metadata's cost minus metadata + L1's cost.

```bash
PY=../kv-e1-inputs/.pilot-env/bin/python
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_size_settings_report
"$PY" -m analysis.kv_size_settings_tables
python3 -m analysis.kv_size_settings_plot
"$PY" -m unittest discover -s tests
```

For a new measurement run in a fresh checkout, regenerate the episode manifests and donor preparation files as described in `docs/KV_TRAINING_SIZE.md`, using the pinned SQuAD corpus, tokenizer and model. Run the freeze and reveal stages in a copy of the checkout with an empty `results/kv/size_input_settings` directory containing the tracked protocol. The original learning-curve observations stay in `results/kv/training_size`.

```bash
export OPENBLAS_NUM_THREADS=1
"$PY" -m analysis.kv_size_input_settings freeze
"$PY" -m analysis.kv_size_input_settings reveal
"$PY" -m analysis.kv_size_settings_report
```
