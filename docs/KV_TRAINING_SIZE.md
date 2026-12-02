# Does training on more independent articles improve an L1-based routing decision?

## Held-out results

L1 saved rows on average at each training size. Its incremental gain rose from 0.525 at 8 articles to 0.994 at 16, then fell to 0.575 at 32. The prespecified 32-minus-8 change was +0.050 rows per request, with a paired 95% article-bootstrap interval of [−1.375, +1.338]. These results leave the sign of the training-size effect uncertain.

| Training articles | Exact metadata rows | Exact metadata + L1 rows | Rows saved by L1 (95% interval) | Metadata headroom | Remaining headroom with L1 |
|---:|---:|---:|---:|---:|---:|
| 8 | 125.494 | 124.969 | +0.525 [−0.775, +2.056] | 2.581 | 2.056 |
| 16 | 125.206 | 124.212 | +0.994 [−0.019, +2.137] | 2.294 | 1.300 |
| 32 | 124.744 | 124.169 | +0.575 [−0.2875, +1.4875] | 1.831 | 1.256 |

Headroom is the average number of additional rows above the better donor in hindsight, which required 122.9125 active rows. At 32 articles the prior L1 recovered about 31% of the baseline's remaining headroom, or 0.46% of the baseline's total active rows. It helped on five test articles, tied on eight and hurt on three. Every model was evaluated on the same 128 distinct prompts, weighted as 160 settings. These estimates measure layer-five work at the provisional gate. They do not estimate serving time or answer quality.

![Incremental savings and remaining headroom at each training size](../results/kv/training_size/learning_curve.png)

### Does the gain depend on recurrence?

Positive values below are mean rows saved by adding L1 to exact metadata. Each dose uses the same 16 articles. The family-bootstrap intervals in the final column describe individual doses and were not adjusted for searching over doses.

| Copied tokens out of 40 | 8 training articles | 16 training articles | 32 training articles | 95% interval at 32 |
|---:|---:|---:|---:|---:|
| 0 | −0.313 | +1.000 | −0.125 | [−1.500, +1.500] |
| 10 | −0.094 | +0.594 | +0.563 | [−0.625, +1.938] |
| 20 | +0.781 | +1.594 | +0.906 | [+0.344, +1.531] |
| 30 | +0.563 | +0.844 | +0.531 | [−0.313, +1.469] |
| 40 | +1.688 | +0.938 | +1.000 | [−0.625, +2.938] |

Going from 8 to 32 improved the metadata router's absolute average by 0.750 rows and the L1 router's by 0.800. Most of the improvement was common to both. On fully recurring contexts, the 32-article L1 gain was +1.00. On fresh contexts it was −0.125. Both intervals include zero. The full-overlap effect measured here, the −0.50 in the previous exact-run study, and the original +4.81 used different article cohorts or fits. Their differences cannot be attributed to training size. Only the within-table contrasts isolate the planned change of nested training set on this fixed holdout.

For the next systems measurement, exact metadata is a reasonable reference and the 32-article L1 model a paired comparator. The result at 16 does not select 16 as an optimum. Before making a general training-size claim, replicate across independent training draws and another untouched holdout. Small row gains would also need a measured conversion to latency at matched quality before supporting a deployment claim.

## Design and engineering journal

1. Kept the original six metadata features, exact consecutive run lengths at the start and end of the 40-token context, threshold and L1 transform. Each training size produces a separately fitted pair of routers. Both estimate reusable passage rows per worker and select the larger total, breaking ties toward worker A. Only the augmented model gets the worker's prior per-row L1 distance. All six use identical donor availability, equal queue costs and article weights.
2. Continued the earlier seeded draw from the pinned SQuAD training release. Eligible articles 1–8, 1–16 and 1–32 form nested training sets. Articles 33–48 are the common untouched holdout. The first 16 articles were holdouts in a previous study and training data in this one. Regenerated their prompts byte for byte. The original eight development-release training articles are excluded from this curve, which keeps the data source and one-owner-per-article design constant. The earlier eight-article coefficients therefore are not the eight-article point here.
3. Pinned titles, request IDs, serialized input hashes, model-scoring protocol and the two primary comparisons before measuring the new holdout. Verified that article titles, selected question IDs, passages and the five 40-token contexts do not cross families. Assign the earlier prefix owner alternately across articles, producing balanced owners at every size. Each article contributes two placements at five doses, with the same question and passage throughout, or eight distinct target prompts.
4. Reused archived target scores and prior L1 on the first 16 articles. For the next 16 training articles, measure both donor caches, the two earlier verifier requests, and both target alternatives for each distinct prompt. For the holdout, the preparation phase can see only donor caches and earlier verifier observations. Lock all six models and their choices together before computing target donor costs.
5. Keep the sum of fitting weights constant at 16 for all sizes. Scikit-learn's penalized logistic regression depends on the sum of sample weights. Letting that sum grow would also weaken regularization relative to the data term. With our weighting every donor in every article gets the same fraction of the fitting objective.

6. Refit all six models using the archived training arrays in a separate output directory. The coefficients file matched byte for byte. Replayed 160 decisions per router using only prompt metadata and archived prior L1. For sizes 8, 16 and 32, L1 changed the worker on 58, 52 and 36 of the 128 distinct holdout prompts respectively. These counts were known before inspecting holdout costs.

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

Regenerate the figure with `python3 -m analysis.kv_training_size_plot` using a Python environment with Matplotlib.

For the follow-up by question, context extent and placement, see [Input settings on the same holdout](KV_SIZE_INPUT_SETTINGS.md).
