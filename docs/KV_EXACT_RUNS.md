# Does the verifier's earlier L1 measurement still help once both routers know where the context matches?

## Design

An incoming request contains 40 context tokens, a fixed delimiter, a passage, and a new question. Workers A and B each have a cached copy of the passage and a completed earlier verifier request. The copies can differ because they were created in different contexts. Routing chooses one worker. The outcome is the number of input rows that must remain active under the same provisional layer-five repair gate as E1.

Both primary routers know the existing metadata (passage length, row position, passage offset difference, and token-set overlaps with the donor context, prior context and prior question). They also get two counts for **each candidate worker**, computed directly from the incoming and earlier tokens. Starting at the beginning of the 40-token context, count consecutive matches until the first mismatch. Repeat from the end. Exclude the fixed delimiter and normalize each count by 40. A full match gives (40, 40) before normalization. An incidental token match can lengthen a run. The router sees the actual runs and receives no experimental dose or source-worker label. Only the augmented router also gets that worker's earlier per-row L1 (mean absolute difference in cached values) on a log scale.

Reuse all eight previously studied context-overlap families for fitting. They provide outcomes across both workers, both placements and all five overlap lengths. Every model trains on exactly the same mixture, with each family and dose weighted equally. Four separately fitted logistic regressions form a two-by-two ablation of exact counts and earlier L1. The historical threshold and L1 scaling come from the earlier training experiment. There is no model selection on the new cohort.

Draw 16 articles from the full pinned SQuAD 1.1 training release. In this experiment they serve exclusively as **test** articles. The earlier research used the separate development release. Check all development titles for collisions, exclude articles with any duplicate development paragraph and verify that the three selected question IDs per article are new. Use one passage and a new question per article. Copy the old context of A in eight families and B in the other eight. At each of 0, 10, 20, 30 and 40 copied tokens, compare placing them at the start and the end across the same 16 families. The zero and full endpoints are identical across placements. There are 160 logical settings and 128 distinct target prompts. The design gives equal weight to each overlap length. A bootstrap sample draws 16 articles with replacement, preserving all within-article dependencies.

## Held-out results

The exact-context metadata router used 121.556 active rows per request and the same feature set augmented with historical L1 used 122.194. Adding L1 therefore saved **−0.638 rows** on average, with a paired article bootstrap 95% interval of **[−1.84, +0.44]** (rounded). Four articles benefited, seven tied and five lost. Among 128 distinct prompts, L1 reduced work on 15, tied on 91, and increased work on 22. One of the 38 changed placements had equal measured cost on both workers. The primary mean gives each dose equal weight, so it counts the common endpoints in each placement as specified. These are layer-five active-row counts.

| Model fitted on the same overlap mixture | Active rows per request | Excess above the better donor in hindsight |
|---|---:|---:|
| Existing metadata | 121.694 | 1.631 |
| Existing metadata + prior L1 | 122.488 | 2.425 |
| Metadata with exact start and end runs | **121.556** | **1.494** |
| Metadata with exact runs + prior L1 | 122.194 | 2.131 |
| Better donor in hindsight | 120.063 | 0 |

Adding exact lengths to metadata saved 0.138 rows on average. Without those lengths, adding L1 saved −0.794 rows. With them it saved −0.638. The difference between those two L1 effects is +0.156 [−0.212, +0.650]. The adverse L1 point estimate therefore exists even before adding exact lengths. The experiment gives little evidence that exact lengths themselves explain the change from the previous study. The metadata baseline had only 1.494 rows of room for improvement to begin with.

| Copied context tokens | L1 savings above exact metadata, rows/request | Paired family 95% interval |
|---:|---:|---:|
| 0 | +0.438 | [−0.625, +1.563] |
| 10 | −1.000 | [−3.313, +0.906] |
| 20 | −1.031 | [−2.844, +0.500] |
| 30 | −1.094 | [−2.469, +0.094] |
| 40 | −0.500 | [−1.500, +0.250] |

![Incremental effect of L1 with and without exact context runs](../results/kv/exact_runs/l1_gain.png)

On the 16 full-match prompts, the L1-augmented exact router saved +0.813 rows against the simple opposite-worker rule [−0.688, +2.563]. Its gain against exact metadata on those same prompts was −0.500. Across doses the two largest article-level losses were Brain (−6.4 rows/request) and Iran (−5.5). The two largest gains were Federalism (+3.0) and Solar Energy (+2.3).

### Comparison with the previous +4.81 finding

As a post hoc transfer check, replay the **old frozen pair** without refitting on any new labels. On these 16 articles the old L1 model saved +1.625 rows at full recurrence relative to its old metadata comparator [−2.563, +6.563]. Across all doses the old pair saved +0.913 [−0.925, +3.100]. The old metadata router used 123.788 rows and its L1 version used 122.875. Even the latter required more work than the newly fitted exact metadata alone (121.556). The previous +4.81 was measured on only eight other articles, averaging both prefix owners. This transfer check holds the old coefficients fixed but changes the articles and samples one balanced owner per family. It cannot assign the entire change to article choice alone.

The simplest supported routing reference for the next systems experiment is metadata with exact context runs. The current data leave room for a small average L1 benefit as well as a loss. All four newly fitted policies learned from only eight independent families. They use additive feature terms, equal donor hit counts, available histories, and equal queue costs. More diverse **training** articles, a separately frozen holdout, and an answer-quality-calibrated gate would be needed to distinguish a weak signal from a poorly estimated router and to translate rows into serving performance.

## Engineering journal

1. Inspected the earlier frozen choices, fitting code and target observations. All 48 development articles were used in previous experiments. The local training-release JSON was incomplete. Fetched the full file from the same pinned SQuAD revision locally and recorded its hash (3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955).
2. Recorded the comparison, weights, primary outcome, ablations and holdout procedure before computing target outcomes. Reused the original article and prompt builder. Regenerating both earlier episode files reproduced the archived input bytes.
3. Measured only the two donor caches and two historical observations per test family during preparation. Fit the four models on the earlier overlap study. The metadata-only feature path accepts no L1 array. Tests check that exchanging two workers' L1 readings affects only models configured to use L1, and that each exact count is computed against the candidate worker's own context.

## Reproduction

From the repository root, use the pinned Python and Qwen assets described in `docs/KV_E1_CPU_PILOT.md`. Recompute the published report from the archived source decisions and target scores with one command.

```bash
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_exact_runs_report
```

To audit every routing choice, regenerate the 16 test episodes using the pinned dataset and tokenizer, then replay the compact archived prior L1 vectors. This audit does not read a target observation or load model weights.

```bash
D=../kv-e1-inputs
W=../kv-shape-work
mkdir -p "$W"
curl -fL https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/dataset/train-v1.1.json -o "$W/train-v1.1.json"
"$PY" -m analysis.kv_exact_run_inputs "$D" "$W/train-v1.1.json" > "$W/episodes.jsonl"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_exact_runs audit --work "$W"
```

For a full model run, the eight training articles come from the previous overlap study and its tracked observation shards. Regenerate its episode manifest with `analysis.kv_history_requests` if necessary. Use a new output directory.

```bash
OUT=$(mktemp -d)
cp results/kv/exact_runs/protocol.md "$OUT/"
"$PY" -m analysis.kv_history_requests "$D" > "$W/training.jsonl"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_exact_runs fit --training "$W/training.jsonl" --out "$OUT"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_e1_probe prepare "$D" "$W/episodes.jsonl" "$W/paired"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_exact_runs freeze --work "$W" --out "$OUT"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_exact_runs audit --work "$W" --out "$OUT"
OPENBLAS_NUM_THREADS=1 "$PY" -m analysis.kv_exact_runs reveal --work "$W" --assets "$D" --out "$OUT"
"$PY" -m analysis.kv_exact_runs_report --out "$OUT"
```

4. Locked all four models and their 160 decisions on 16 test articles. An independent replay from the archived historical L1 vectors reproduced each choice with no target outcomes. Exact metadata and exact metadata + L1 disagreed on 38 of 128 distinct target prompts (46 of 160 weighted settings). Adding the run lengths by themselves changed five distinct choices for each version of the metadata router. These are decision counts before model scoring. Once both donors are scored, only the disagreement cases can affect the gain.

5. Added a secondary diagnostic for the previously published full-match rule after freezing the four model predictions and before inspecting new donor costs. When exactly one worker's earlier verifier context matches all 40 tokens, select the opposite worker and compare that cost with the exact + L1 policy. The rule reads the worker-specific matching runs. This descriptive diagnostic is separate from the primary comparison and uses one full-match prompt per article.


To regenerate the descriptive transfer check and the figure, run `"$PY" -m analysis.kv_exact_runs_transfer` with the default episode location and `python3 -m analysis.kv_exact_runs_plot` with Matplotlib installed. The source decisions and target scores should reproduce the primary mean of −0.6375 rows per request.

The follow-up varies training size while sharing one new holdout. [Nested training-size experiment](KV_TRAINING_SIZE.md)
