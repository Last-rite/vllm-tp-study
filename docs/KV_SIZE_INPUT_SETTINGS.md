# When does historical L1 help on the learning-curve holdout?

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
"$PY" -m unittest discover -s tests
```

For a new measurement run in a fresh checkout, regenerate the episode manifests and donor preparation files as described in `docs/KV_TRAINING_SIZE.md`, using the pinned SQuAD corpus, tokenizer and model. Run the freeze and reveal stages in a copy of the checkout with an empty `results/kv/size_input_settings` directory containing the tracked protocol. The original learning-curve observations stay in `results/kv/training_size`.

```bash
export OPENBLAS_NUM_THREADS=1
"$PY" -m analysis.kv_size_input_settings freeze
"$PY" -m analysis.kv_size_input_settings reveal
"$PY" -m analysis.kv_size_settings_report
```
