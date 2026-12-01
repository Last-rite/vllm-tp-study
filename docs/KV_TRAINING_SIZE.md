# Does training on more independent articles improve an L1-based routing decision?

## Design and engineering journal

1. Kept the original six metadata features, exact consecutive run lengths at the start and end of the 40-token context, threshold and L1 transform. Each training size produces a separately fitted pair of routers. Both estimate reusable passage rows per worker and select the larger total, breaking ties toward worker A. Only the augmented model gets the worker's prior per-row L1 distance. All six use identical donor availability, equal queue costs and article weights.
2. Continued the earlier seeded draw from the pinned SQuAD training release. Eligible articles 1–8, 1–16 and 1–32 form nested training sets. Articles 33–48 are the common untouched holdout. The first 16 articles were holdouts in a previous study and training data in this one. Regenerated their prompts byte for byte. The original eight development-release training articles are excluded from this curve, which keeps the data source and one-owner-per-article design constant. The earlier eight-article coefficients therefore are not the eight-article point here.
3. Pinned titles, request IDs, serialized input hashes, model-scoring protocol and the two primary comparisons before measuring the new holdout. Verified that article titles, selected question IDs, passages and the five 40-token contexts do not cross families. Assign the earlier prefix owner alternately across articles, producing balanced owners at every size. Each article contributes two placements at five doses, with the same question and passage throughout, or eight distinct target prompts.
4. Reused archived target scores and prior L1 on the first 16 articles. For the next 16 training articles, measure both donor caches, the two earlier verifier requests, and both target alternatives for each distinct prompt. For the holdout, the preparation phase can see only donor caches and earlier verifier observations. Lock all six models and their choices together before computing target donor costs.
5. Keep the sum of fitting weights constant at 16 for all sizes. Scikit-learn's penalized logistic regression depends on the sum of sample weights. Letting that sum grow would also weaken regularization relative to the data term. With our weighting every donor in every article gets the same fraction of the fitting objective.

## Reproduction

From the repository root use the local Python environment and pinned inputs described in `docs/KV_EXACT_RUNS.md`. No network access is required when the data and model are present. For a quick audit with archived measurements, regenerate the pinned manifests, replay all six routers from the saved pre-dispatch inputs and recompute the paired report. Rebuilding the numerical report alone requires only files in Git.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_training_size_inputs
"$PY" -m analysis.kv_training_size audit
"$PY" -m analysis.kv_training_size_report
"$PY" -m unittest discover -s tests
```

To independently refit all six models from the archived training observations, use an empty directory, copy the protocol, split and additional training measurements, run the fit, then compare the resulting file.

```bash
O=results/kv/training_size
T=$(mktemp -d)
cp "$O/protocol.md" "$O/split.json" "$T/"
cp -r "$O/additional_observations" "$T/"
"$PY" -m analysis.kv_training_size fit --out "$T"
cmp "$O/fits.json" "$T/fits.json"
```

For a new model probe run, regenerate the manifests as above and copy only `protocol.md` and `split.json` to a fresh output directory. Point `--out` at this directory for each of the stages below. The preparation program includes the two historical verifier requests and two donor caches for each new article. It never measures test targets in this stage.

```bash
W=../kv-size-work
D=../kv-e1-inputs
RUN=$(mktemp -d)
cp "$O/protocol.md" "$O/split.json" "$RUN/"
"$PY" -m analysis.kv_e1_probe prepare "$D" "$W/prepare.jsonl" "$W/paired"
"$PY" -m analysis.kv_training_size additional --out "$RUN"
"$PY" -m analysis.kv_training_size fit --out "$RUN"
"$PY" -m analysis.kv_training_size freeze --out "$RUN"
"$PY" -m analysis.kv_training_size audit --out "$RUN"
"$PY" -m analysis.kv_training_size reveal --out "$RUN"
"$PY" -m analysis.kv_training_size_report --out "$RUN"
```
