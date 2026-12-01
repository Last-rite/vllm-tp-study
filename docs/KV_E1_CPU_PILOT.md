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
