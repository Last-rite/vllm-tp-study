# Reusing an exact prefix and a repeated tool response in the same prompt

The initial cumulative-prompt pilot stopped on a dense-versus-prefix numerical control. The follow-up isolated a BF16 split effect and qualified a same-prefix control across all 14 calibration and held-out worker alternatives. On the four held-out file views, verified interior reuse saved 75.21 ms per alternative, or 68.31 ms per request on the longest-prefix worker. Both adaptive top-token disagreements occurred on one Pydantic issue. [Held-out measurements and interpretation](KV_MATCHED_PREFIX_SERVICE.md)

## What ran on the H100

The input was a 7,464-token conversation from `getmoto__moto-6913`. Worker 0 had an exact 1,488-token prefix resident. The 2,048-token file excerpt started at token offset 1,700. Ordinary caching could skip the first 1,488 tokens and still had 5,976 tokens to process. The combined path used **both** caches. It processed the uncached suffix through the first five blocks, then accepted 2,024 of the file excerpt's 2,048 rows for KV reuse in the upper blocks. Verifying, moving and assembling those rows costs time. An acceptance count alone cannot price it. The alternative worker and the three remaining issues have no GPU outcomes. [Frozen cases](../results/kv/openhands_loops/openhands-cumulative-prefix-design.json)

Each column below reports the largest difference over vocabulary logits on one prediction. Position 0 is the first prediction following the prompt. At positions 1–3 every path consumed the same preceding token chosen by dense execution. All three alternatives agreed with dense on all four top tokens.

| Execution compared with dense | Position 0 | Position 1 | Position 2 | Position 3 |
|---|---:|---:|---:|---:|
| Ordinary exact prefix | 0.71875 | 0.68750 | 0.515625 | 0.480469 |
| Exact prefix and all interior rows computed fresh | 0.71875 | 0.68750 | 0.515625 | 0.500000 |
| Exact prefix and verified interior | 1.18750 | 0.62500 | 0.562500 | 0.734375 |

The 0.5 maximum and top-token gate applied to the first two rows. The data contain each alternative's distance to dense. Equal distances in two rows cannot establish that those two logit vectors were identical. The first-prediction KL divergence from dense was 0.001228 nats for ordinary prefix and 0.001391 for verified interior. The four top-token agreements measure a short continuation from one prompt. [Quality results](../results/kv/openhands_loops/openhands-cumulative-prefix-stopped-results.json)

The original 13.13 ms saving applied to selected, cropped prompts with zero prefix coverage and used dense fresh execution as the comparator. This pilot asks how much verified reuse adds once an exact prefix is already cached. A two-GPU routing claim additionally needs measured policy decisions across requests. [Earlier OpenHands results](KV_OPENHANDS_LOOPS.md)

## Engineering journal

1. The prior 26-request study deliberately excluded any worker with ordinary prefix coverage. A GPU timing from that panel cannot establish a benefit on the original cumulative conversation. In the published replay frame, 46 of 295 dual-donor arrivals met the existing close-prefix, close-wait screen. Removing issues used by the earlier cropped and constructed hardware panels left 30 arrivals from 22 issues, before the pilot's length bound. I froze the selection, timing arms and quality controls before looking at H100 outputs. [Pilot protocol](../results/kv/openhands_loops/cumulative-prefix-protocol.md)

2. I added cached-prefix continuation to the packed executor. The suffix queries use absolute rotary positions and can attend to every earlier key in the resident prefix. A seeded tiny Qwen3 test compared the cached and uncached implementations at three prefix lengths, including a prefix ending exactly where a repeated tool response begins. All per-layer KV tensors, verifier scores and four continuation positions passed. The original resident prefix stayed byte-identical across branches.
3. The donor length bound removed three of the 30 remaining arrivals. The frozen sample draws four distinct issues and repositories from 27 arrivals in 20 issues. The targets range from 3,977 to 8,799 tokens. Across the eligible worker alternatives, the median 2,048-row candidate covers 35.1% of the suffix after a prefix hit. This is the maximum removable fraction of upper-layer query rows if every candidate row passes. GPU time and verifier acceptance require separate measurements.

4. Job 515852 stopped on the first worker of the first issue before recording service times. At the prompt boundary, ordinary prefix continuation and forced all-fresh packing each differed from the dense logits by 0.71875. This exceeds the 0.5 limit even when every interior row is computed fresh. Their next token agreed at all four positions. I kept the gate fixed and preserved the partial output. To check the split independently, I selected two short slices around this request's real split and the five locally available trained blocks. I will compare a full call, a repeated full call, a correct native cached continuation and a deliberately wrong rotary-position reset in FP32 and BF16. This diagnostic uses the stock Transformers model on CPU and measures hidden-state differences.

5. I independently checked the prefix inputs against the recorded requests. For each of the 27 eligible arrivals, I replayed the original four-issue schedule, checked both workers' prefix lengths and waits, and looked for an already-completed request on that worker with the same token IDs from position zero. All 54 worker alternatives had such a record. For 28 the matching records came only from the current rollout, for 24 only from other rollouts, and for two from both. On the tested worker the 1,488-token exact prefix occurred on another rollout. The additional 2,048-token interior began 212 tokens beyond the end of that prefix. This directly checks the two opportunities for reuse. Residency and completion times come from the replay. [Prefix witnesses](../results/kv/openhands_loops/openhands-cumulative-prefix-witnesses.json)

6. Native Transformers split-prefill produced measurable BF16 differences on CPU with no packed executor or interior reuse. Both dense repeats were bit-identical in each precision. On the two slices, the last-token hidden-state differences at trained block five were as follows. Each slice preserves the real split location in the conversation. The truncated model works on a short local window and has no language-model output head. These numbers have different units from the full-model H100 logits. The precision effect is consistent with accumulation and kernel-order differences. Its magnitude on Nano5 remains unconfirmed. [Native precision diagnostic](../results/kv/openhands_loops/openhands-cumulative-prefix-cpu-native-precision.json)

| Slice and split point | Correct split, FP32 maximum | Correct split, BF16 maximum | Reset suffix position to zero, FP32 maximum |
|---|---:|---:|---:|
| 128 tokens, split at 48 | 0.000000954 | 0.03125 | 0.1583 |
| 256 tokens, split at 96 | 0.000000834 | 0.12500 | 0.2944 |

## Design of the full-model precision check

Run the same 7,464-token request on one H100 as a correctness-only diagnostic. Use the installed, unpatched Transformers forward for one-shot dense and exact-prefix continuation at the recorded split, in BF16 and FP32 with TF32 disabled. Compare the packed all-fresh result directly to ordinary continuation at the same split as well as to unsplit dense. Record max absolute logit error, KL, top-two margin and per-block last-token differences. A difference that persists in FP32 points toward positions, masking or cache construction. A small FP32 difference and a reproducible BF16 difference in the stock path would calibrate the effect of changing computation shape. Any revised equivalence criterion needs a separate calibration group and a frozen threshold before evaluating new issues. Keep this stopped pilot in the record.

## Reproduction

Use the project pilot environment, the archived OpenHands token bank and the pinned model's first weight shard. The reference executor is available in team commit `96b5b5e4a776be8375f019131fad234dcf2f8231`. The following local commands replay selection, check the recorded timing stop and reproduce the two CPU diagnostics.

```bash
py=../kv-e1-inputs/.pilot-env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
"$py" -m analysis.kv_openhands_cumulative_prefix prepare
"$py" -m analysis.kv_openhands_cumulative_prefix stopped-report
"$py" -m analysis.kv_openhands_prefix_witnesses
"$py" -m analysis.kv_openhands_prefix_precision
"$py" -m unittest discover -s tests -q
```

Slurm recorded 19 seconds on one H100 for job 515852, approximately 0.264 SU at the project accounting rate. The four-request timing panel has zero completed worker timings. [Slurm receipt](../results/kv/openhands_loops/openhands-cumulative-prefix-stopped-accounting.json)

## Full-model diagnostic journal

1. For the follow-up I locked the original failed request and its recorded prefix. Two independent comparisons matter here. Changing the split in stock Transformers measures what ordinary caching alone can change. Changing only the implementation with the exact same cached keys and values measures the additional difference from our packed path. All paths will use the stock decoder and common continuation tokens. I froze these comparisons before running hardware. [Diagnostic protocol](../results/kv/openhands_loops/full-prefix-precision-protocol.md)

2. The local test exercised the four execution paths on seven Qwen3 blocks. Under FP32 all four predictions agreed, and the direct packed-versus-stock whole-cache error was below 0.00001. The test also passed a distinct three-token continuation to verify that the diagnostic can hold later inputs fixed. I staged only the original worker's prompt and split.

3. Job 515872 reproduced the 0.71875 BF16 discrepancy using the stock attention forward. With FP32 weights loaded from the same checkpoint and TF32 disabled it fell to 0.000295877, roughly 2,429 times smaller. Repeated native dense calls were identical. At the same split, the stock and forced all-fresh packed branches had zero difference in every cached key and value across 36 blocks, in the final prompt-token residual of each block, and in all four logit vectors. The last-token residual first differed between stock split and unsplit at block 2 in BF16 and block 1 in FP32. All four top tokens agreed within each precision. This isolates the split/precision effect on this input. It leaves the choice of a specific attention or matrix-multiplication kernel unresolved. The Slurm allocation lasted 40 seconds, about 0.56 SU. [Full-model results](../results/kv/openhands_loops/openhands-full-prefix-precision-results.json)

4. For the next service comparison I used the study's causal question directly: given the same exact prefix, does verifying a repeated interior pay for itself? The numerical control now requires zero difference between packed all-fresh execution and stock ordinary prefix execution in both the entire cache and four logit vectors. The original pilot's 0.5 dense-reference gate remains failed. I reserved three other Moto issues for qualification and the four remaining eligible non-Moto issues for timing. Their timings and verifier outcomes were unknown when selected. [Follow-up protocol](../results/kv/openhands_loops/matched-prefix-service-protocol.md)

5. All seven selected targets are recorded file views, and the two modeled queues have equal wait at those arrivals. Dask, Conan, Pydantic and MONAI supply the held-out issues. The local branch smoke exercised real verification, both execution orders and stock decoding before submission. To relate the fixed-worker measurement to routing, I will also report the simple deployable rule that puts each held-out request on the worker with its longest exact prefix. I will compare it to trying verification on that same worker. As a separate exploratory diagnostic, I will check whether any faster alternative worker remains after verification using the observed median service times. That hindsight comparison cannot be used for a routing decision on the same requests.

6. Job 515876 stopped on the first calibration worker. All cache values and the prefill logit vector matched exactly. The next stock prediction also matched. The two later stock predictions differed by maxima of 0.28125 and 0.59375. No held-out worker ran. The allocation took 16 seconds (0.22 SU). To investigate the evaluator, I froze a same-cache stock-versus-stock repeat and a second single-token decoder using the math SDPA backend. Only if the second decoder reproduces the same logits exactly will the original calibration and holdout panel proceed. The timed prefills keep their original kernels. [Stopped control](../results/kv/openhands_loops/openhands-matched-prefix-service-results.json) · [Decoder repeat protocol](../results/kv/openhands_loops/stock-decode-repeat-protocol.md)

7. On the failed Moto calibration prefix, rerunning the default stock decoder twice from the same stock cache gave zero difference. Switching to the independently allocated packed cache, whose K/V values were identical, again changed two later default-decoder logit vectors (0.28125 and 0.78125). All four top tokens still agreed. With math SDPA for the three decode steps, the stock repeats and the packed continuation all agreed exactly. This reproduces a decoder-backend-dependent effect on this input. The particular kernel or cache-layout detail responsible is undetermined. The qualification and timing pipeline therefore proceeded under the predeclared exact-match gate.

8. All 14 matched-prefix controls passed with zero maximum cache and logit error using the fixed diagnostic decoder. All eight held-out worker alternatives favored verified interior service in all six rounds. The mean paired reduction was 75.21 ms. Longest-prefix placement achieved 68.31 ms savings and selected the faster verified worker on each issue. Two adaptive predictions disagreed with stock prefix on Pydantic. An independent calculation from raw round times reproduced the primary mean and the four placement choices. [Measurements and limits](KV_MATCHED_PREFIX_SERVICE.md)
