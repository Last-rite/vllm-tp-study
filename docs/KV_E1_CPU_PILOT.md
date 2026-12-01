# E1 first paired row experiment

## Design frozen before target evaluation

One independent request per SQuAD 1.1 development article. The seeded selection uses 40 of 48 articles, with 24 training, eight validation and eight test articles. These split names refer to this local experiment. All passage and distractor selection stays inside the assigned article. Each target has three different human questions available and a complete supporting paragraph. The tokenizer encodes fixed segments independently, then concatenates their token IDs. Each replica stores the same passage after a different 40-token prefix. The two earlier verifier requests and the final target use three more distinct prefixes. All five contexts come from different paragraph texts in the article. Wait is zero, exact prefix credit is zero, hit counts are equal, and a donor generation is immutable for its episode. Each replica is primed by a different earlier request on that worker. This models available history on both sides. RAGPulse models a different arrival distribution.

Use unquantized Qwen3-8B release weights for blocks 0–4 with the Transformers eager CPU reference in BF16. The probe reads raw V and attention at block 4 and computes the score in FP32. Every question anchor attends over all visible keys. Verify normalization and causality before recording the scores. The first training episode additionally compares identical values and changes only the later question. Prompts range from 113 to 279 tokens. This first local experiment tests the mechanism before moving to the planned approximately 1K-token H100 setting.

Fix the provisional row gate at the median positive paired training score. Use both donors on the training targets to fit pooled L2 logistic models. Normalize each worker/request to weight one. Estimate scaling from training rows, including separate positive medians for L1 and MSE. Compare metadata, previous pass bit, previous margin, margin plus L1 drift, and margin plus MSE. Both drift models use the same question-overlap interaction and feature count. The predeclared primary comparison is margin plus MSE against metadata on test families. The L1 comparison checks whether storing squared drift adds value. A frozen row-count cost determines placement. E2 must calibrate the gate against answer quality before deployment.

The prepare stage saves two prior score vectors per family and reveals target scores only on training families. Freeze saves a prediction for both donors under every arm on all remaining families. Reveal computes their target scores in a separate invocation. Evaluate verifies the prediction digest and reports both splits separately. Principal metrics are excess active rows versus the perfect donor, row savings versus metadata, request-weighted Brier score and active-row MAE. Bootstrap paired savings over article families. The eight-family test interval is exploratory. This design has one event per family and does not estimate system-wide coverage, answer quality, or elapsed GPU latency.

## Reproduce locally

Use an empty output directory. Set D to an external asset directory containing the pinned files, and PY to the CPU Python interpreter. The reference environment uses Python 3.13.9, PyTorch 2.8.0, Transformers 4.57.3, tokenizers 0.22.2, safetensors 0.8.0, NumPy 2.4.1 and scikit-learn 1.8.0. The Qwen files are config.json, tokenizer.json and model-00001-of-00005.safetensors at revision b968826d9c46dd6066d109eabc6255188de91218. Use dev-v1.1.json from SQuAD-explorer revision eee5fdbf62f8613a7812b03419e6b29617b74fd1. Dataset SHA-256 is 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9 and shard SHA-256 is 31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f.

```bash
"$PY" -m analysis.kv_e1_episodes "$D" > "$D/episodes.jsonl"
"$PY" -m analysis.kv_e1_probe prepare "$D" "$D/episodes.jsonl" "$D/paired"
"$PY" -m analysis.kv_e1_oracle freeze "$D/episodes.jsonl" "$D/paired"
"$PY" -m analysis.kv_e1_probe reveal "$D" "$D/episodes.jsonl" "$D/paired"
"$PY" -m analysis.kv_e1_oracle evaluate "$D/episodes.jsonl" "$D/paired"
```

SQuAD was released by Rajpurkar and colleagues. Episode token sequences and reference answers are derived from that dataset and are regenerated locally. [SQuAD and CC BY-SA 4.0 license](https://rajpurkar.github.io/SQuAD-explorer/) · [Qwen release](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

## Secondary visibility check

Before revealing validation/test scores we specified three additional history masks. With neither donor visible use both frozen metadata estimates. With only A or only B visible use its margin-plus-MSE estimate and the metadata fallback on the other donor. Keep both donors resident and preserve the same underlying repair labels. Average the two one-sided savings within each family before bootstrapping. This is a controlled missing-history sensitivity check. Real miss frequency and eviction remain questions for trace replay.

In the separate RAGPulse extension, equal positive released passage-token totals and a shared observed passage coincided on 325/34,987 arrivals at 16,384 tokens and 1,556/34,987 at 65,536. Its replay rechecks all common counters against Appendix A. Equality refers to the total lengths of locally hit passages. Run `python3 -m analysis.kv_e0_equal_hits ../RAGPulse-kv-study/data` to reproduce.

## Findings

The CPU probe finished on all 40 families. There are 22,340 aligned observations, counting both earlier primes and the two offline target alternatives. The 24 training families supplied 6,680 target labels. Their median positive score set τ to 0.0010917953914031386. The eight validation and eight test families each have one held-out target. One actual placement would verify only its selected donor. The paired alternative is available in the offline evidence.

| Mean rows per request | Validation (8 families) | Test (8 families) |
|---|---:|---:|
| Absolute difference between donor choices | 8.375 | 5.250 |
| Metadata excess over the better donor | 3.625 | 1.375 |
| Previous pass-bit excess | 2.625 | 0.250 |
| Previous margin excess | 3.875 | 0.875 |
| Margin + L1 excess | 1.375 | 0.250 |
| Margin + MSE excess | 1.375 | 0.250 |
| Primary savings vs metadata, 95% paired family bootstrap interval | 2.250 [−1.750, 6.000] | 1.125 [−0.750, 4.125] |

The metadata and margin-plus-MSE policies both chose the cheaper donor on six of seven non-tied test requests. Their errors had different costs. For Economic inequality, choosing B saved 11 rows over metadata. For Construction, choosing A cost two. The other six had the same cost. L1 and MSE made identical placement choices across all 16 evaluation families. The pass-bit model also matched their mean test regret and had the lowest test row Brier score (0.118 versus 0.195 for margin plus MSE). Under the one-sided visibility sensitivity, balanced savings fell from 1.125 to 0.438 rows on test, with interval [−1.875, 3.750].

The paired test donor gap bounds the difference between the better and worse alternative. The average 1.375-row excess of the metadata policy is the tighter ceiling on improvements over that particular baseline for these inputs and this gate. The small intervals of prompt lengths, the constructed five-context pattern, the provisional gate, and the eight independent test families limit generalization. This pilot measured required rows. Answer quality, BF16 agreement on H100, upper-layer sparse execution and service time remain open.

## Handoff and independent verification

Raw observation table, prediction digest, frozen coefficients, per-family outcomes, numeric controls, split reports and the regret figure are in `results/kv/e1_cpu/`. The published configuration uses logical event ticks. Prime A is ready at tick 1 and prime B at 3, the final arrival is at 4 and both offline outcomes are assigned tick 5. These ticks express ordering. The JSONL predictor file was written before the reveal invocation. Its SHA-256 is 81eb5edf3dcd242a60c7d73e83203c96d82b7db2f2672db0ea2ea8ff0d012e02.

Verify from the retained files with PyArrow 20.0.0, NumPy and scikit-learn. Matplotlib 3.10.8 regenerates the figure.

```bash
O=results/kv/e1_cpu
tmp=$(mktemp -d)
"$PY" -m analysis.kv_e1_export recheck "$O" > "$tmp/report.json"
diff -u "$O/report.json" "$tmp/report.json"
"$PY" -m analysis.kv_e1_visibility "$O" > "$tmp/visibility.json"
diff -u "$O/visibility.json" "$tmp/visibility.json"
"$PY" -m analysis.kv_e1_plot "$O/report.json" "$tmp/family_regret.png"
```

Both diffs are empty. The observation export can also be rebuilt after a full forward pass with `"$PY" -m analysis.kv_e1_export export "$D/episodes.jsonl" "$D/paired" "$tmp/observations.parquet"`.

**Verifier owner.** Start with training request `56beb97c3aeaaa14008c92dc` (Super Bowl 50). Regenerate episodes using the command above. The first target is 113 tokens with 58 eligible passage rows starting at offset 41. Both donors have the same offset. The CPU gate leaves 107 and 108 upper active rows for A and B. Compare raw s, e and mean absolute drift by original position on the H100. Report threshold flips and the distance from τ for each flip. The first CPU control recorded zero self-donor drift, zero change in earlier V after changing only the question, and a 0.05468 maximum change in averaged anchor attention.

**Executor owner.** Use the same training request to test dense equivalence and forced masks at the real positions. For a small timing comparison preselect held-out families by a reproducible rule covering ties, small gaps and large gaps; repeat AB/BA and include an A/A noise control. Validate the quality-calibrated gate and measure the complete sparse path before expanding to a two-worker run.

**Ian.** Keep the pass-bit baseline alongside the two equal-storage variants. Prioritize independent families with longer prompts and unequal hit counts for the next episode batch. Measure oracle headroom again before using cluster resources for a latency comparison. Increasing the number of correlated rows within these same eight test families cannot establish generality.
