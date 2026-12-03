# When repeated coding-agent input creates a routing decision

**Coding loops supplied abundant prefix reuse. On 26 held-out eligible issues, selective history saved 13.13 ms per request over fresh and 0.53 ms over full-context metadata. The interval for the latter spans a small loss to a small gain.** The clearest repeated mechanism was recognizing when both reusable donors were expensive enough to warrant fresh execution.

## The trace and the cache

The SWE-Gym project published OpenHands transcripts with tool calls, their responses, and multiple attempts at the same software issue. The pinned release contains **6,055 trajectories, 2,438 issues, 11 repositories and 114,461 recorded assistant calls**. We replayed the full release locally. The first 128 issues were chosen by hash for the initial protocol. They supplied 6,888 calls. The other 2,310 issues supplied 107,573 calls and formed a disjoint extension. All issue outcomes were eligible, and exact transcript deduplication removed zero attempts. The dataset supplies text and order within a trajectory. It supplies neither live arrival times nor the original model providers' cache keys. [Author's data release](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories/tree/baf3a4e4bff514d48ddc08a93a2ade5c126212c7) · [Authors' OpenHands harness](https://github.com/SWE-Gym/SWE-Gym/blob/main/docs/OpenHands.md) · [Full source manifest](../results/kv/openhands_loops/full-source.json)

A coding agent often sends its earlier conversation back with a new tool result attached. An ordinary prefix cache can reuse the earlier computation exactly when the tokens match from the start. The distinct opportunity for verifier history is a tool output appearing under a changed preceding conversation. The earlier computation of that text may still be useful, but which donor requires the least repair is uncertain.

We reconstructed one prefill per assistant turn with deterministic role boundaries, tool schemas, call IDs, tool arguments and the project Qwen tokenizer. The arriving assistant's reply enters the cache only on its completion. In the full-corpus reference schedule we interleaved four issues and up to two sibling rollouts per issue. Each rollout's next call waits for its predecessor to finish. The router chooses between two simulated workers using the prefix match and queued work. Each worker has 32K tokens of ordinary prefix cache and a separate 32K-token budget for candidate tool spans. We use 16-token prefix blocks, a modeled 140 ms service time and deterministic 20–80 ms think times. Cache state resets between issue groups. These choices define the timing and residency of this simulation. The uncropped CPU replay includes 16,609 prompts longer than 32K tokens. The service experiment uses only 4,096-token prompts. [Frozen protocol](../results/kv/openhands_loops/protocol.md) · [Replay](../analysis/kv_openhands_replay.py)

## Ordinary repetition and usable history

Each row below uses the same 114,461 assistant calls. At each arrival we tracked the first 2,048 tokens of the latest new tool result, provided they were fully visible with at least 32 later tokens. For a completed history, the origin and previous verification must belong to the current cached generation on that worker. The previous verification must finish before this arrival. The current, previous, and originating contexts must differ. Both donor histories are counted only when neither worker's ordinary prefix covers any part of the candidate interval.

| Quantity | Cumulative conversation | Rolling last 4,096 tokens |
|---|---:|---:|
| Prompt tokens already served by the chosen worker's ordinary prefix | 82.26% | 10.96% |
| Visible new tool results meeting the size criterion | 8,730 | 2,749 |
| Same exact region already completed under a different context | 2,415 | 699 |
| At least one worker with usable completed history | 1,135 | 324 |
| Two distinct donors with usable completed histories | **295** | **126** |
| Independent issues contributing those two-donor arrivals | **83** | **36** |

In the cumulative replay the previous turn's completed prefix was fully available to block precision on **83,908 calls**. The two-donor opportunities accounted for **0.258%** of all calls at the specified tool position and length. Of the 295 opportunities, **187** followed editor file views, **69** editor undo operations, and **39** shell outputs. On **225**, the donor origins came from different recorded rollouts. This identifies repeated file inspection across alternative attempts as a concrete workload for testing historical routing. It does not imply that a file reopen guarantees identical token content or a faster donor. [Full census with per-target provenance](../results/kv/openhands_loops/full-census.json)

All 295 cumulative two-donor arrivals also had an ordinary prefix available. The median gap between the two workers' ordinary prefixes was **5,248 tokens**, larger than the 2,048-token candidate. At **46 arrivals across 35 issues and nine repositories**, that gap was at most 2,048 tokens and the modeled waits were within 4 ms. This is a prospective screen for a closer comparison. It does not assert that token counts translate linearly into GPU time. Cropping gives a different workload. Only 2,749 leading spans survived intact there, while all 8,730 trailing spans still fit. For the trailing 2,048 tokens the cumulative and cropped layouts produced 370 and 104 dual-donor arrivals respectively. The positions and span lengths overlap and cannot be added. [Complete sensitivity cells](../results/kv/openhands_loops/full-census.json)

## A constructed reread isolates earlier conversation state

Each 4K input contains 1,504 tokens of varying earlier coding history, the same 512-token recent context, the same 2,048 tool tokens and the same 32 subsequent tokens. The first origin supplies the observed long tool body. The second origin uses a different rollout of the same issue. A prior query and a later focal query take separate earlier-context windows from the first rollout. These inputs are controlled recombinations of authentic fragments. The common recent text makes the short-context similarity exactly one for both donors, so the full-context comparator can still inspect the earlier 1,504 tokens. The bounds and selection were fixed before GPU measurements. [Mechanism protocol](../results/kv/openhands_loops/mechanism.md) · [Selected source rows and turns](../results/kv/openhands_loops/rereads.json)

Sixty-seven issues in ten repositories supplied the required materials. Four issues from two repositories were used for a service-offset calibration diagnostic. Twelve other issues from eight repositories supplied the actual comparison. We obtained prior counts from the optimized serving receiver itself, sealed every routing choice in Git, then timed both donors and fresh on an H100 with eight balanced repetitions. The frozen selective rule can veto marginal metadata reuse or use history when two profitable donors tie. Direct carry projects the last accepted count into a service gain and can also choose fresh. Forcing a donor on every request answers a different question.

| Equal-wait policy | Mean ms saved over fresh |
|---|---:|
| Fresh execution | 0.00 |
| Original metadata | −11.30 |
| Full-context metadata | −11.38 |
| Frozen selective history | −7.04 |
| Fitted history | 0.00 |
| Direct carry | 0.00 |

The optimized receiver accepted **78–706 of 2,048** candidate rows on the focal inputs. Every donor had a negative paired median gain over fresh. The closest lost by 4.10 ms. All 24 donor routes agreed with fresh on the next token. Selective history recovered **4.34 ms** versus full-context metadata, with a descriptive issue-bootstrap interval of **0.00 to 9.93 ms**, but still paid 7.04 ms per request versus fresh. Fitted history and direct carry chose fresh throughout. If forced to use a donor, carrying the last count beat full-context similarity by just **0.16 ms**, with an issue interval of **−0.37 to +0.73 ms**. The twelve issues represent eight repositories. The timing repetitions estimate noise within those issues. [Sealed predictions](../results/kv/openhands_loops/choices.json) · [Paired device outcomes](../results/kv/openhands_loops/measured.json)

## H100 discovery on actual recorded 4K requests

In the disjoint replay extension, 124 cropped requests had dual completed histories. After requiring zero ordinary prefix on both workers and 4,096-token origin, prior and focal views, **118 arrivals from 34 issues and eight repositories** remained. We selected one issue per repository and one arrival per issue by a fixed hash. Service was physically measured on one H100. Waits were taken from the frozen simulation. The timer covers prefill with a warm model and the donor KVs already available. Creating the old donor, acquiring prior observations, network transport and subsequent decoding are outside this service timer. These are genuine recorded message fragments in a modeled 4K context window. The results do not measure the end-to-end latency of an OpenHands deployment. [Selection funnel](../results/kv/openhands_loops/natural-eligibility.json) · [Choices sealed before timing](../results/kv/openhands_loops/natural-choices.json)

| Policy on eight recorded issues | Mean ms saved over shortest-wait fresh |
|---|---:|
| Original metadata | +2.45 |
| Full-context metadata | +4.41 |
| Frozen selective history | **+7.08** |
| Fitted history | +6.58 |
| Direct carry | +3.56 |

Selective history gained **2.68 ms per eligible request over full-context metadata**, with a descriptive issue-bootstrap interval of **0.00 to 8.03 ms**. All of that difference came from `facebookresearch__hydra-2124`, an editor undo response. With equal queues, full-context metadata selected verification on worker 0. That route lost **21.42 ms** versus fresh. History chose fresh. The two policies took identical actions on the other seven arrivals. Under the original queue waits the selective policy chose the fastest measured median option on seven of eight targets. For `python__mypy-10308` it paid about 0.6 ms extra. Strong metadata and selective history both picked routes agreeing with fresh on the next token in all eight cases. Three of the sixteen alternative donor routes changed that token, illustrating why an unchecked faster alternative is insufficient. [Per-request H100 outcomes and wait sensitivity](../results/kv/openhands_loops/natural-measured.json)

![Full-corpus opportunity counts and physical service time differences for the eight recorded discovery cases](figures/kv-openhands-loops.png)

The right panel compares physically measured service with interleaved dense fresh timing, before the modeled queue wait. A point to the right of zero means that worker's donor beats fresh on service. The left panel counts modeled arrivals on the full source. The two panels have intentionally different denominators.

## Confirmation on every remaining eligible issue

The eight-issue discovery result led to an issue-held-out test on the other **26 issues** in the 34-issue eligible frame. They came from 6 repositories and each contributed one hash-selected arrival. The policy, thresholds, signal availability and text-only comparator were frozen. A faster prior-only measurement path reproduced all four archived reference masks exactly. We timed the 34 distinct donor routes needed by the competing policies across both wait settings. Comparisons assigned fresh by both policies remain in the average. [Protocol](../results/kv/openhands_loops/replication-protocol.md) · [Prospective choices](../results/kv/openhands_loops/replication-choices.json)

| Per-issue saving for selective history | Mean at simulated replay waits (95% issue interval) | Mean at equal waits (95% issue interval) |
|---|---:|---:|
| Over full-context metadata | +0.53 ms (−0.28 to +1.89) | +0.57 ms (−0.27 to +1.98) |
| Over shortest-wait fresh | +13.13 ms (+8.36 to +17.76) | +15.13 ms (+10.19 to +19.87) |

History took a different action on **4/26** requests at replay waits, winning on **2** and losing on **2**. The other 22 had exactly zero incremental difference. Leaving out one repository at a time produced means ranging from −0.15 to +0.86 ms against full-context metadata. The selective and metadata policies had 0 and 0 next-token disagreements with dense fresh respectively. Agreement at one token cannot establish whole-answer quality.

| Issue | Full-context metadata | Selective history | ms saved by history |
|---|---|---|---:|
| iterative__dvc-9395 | verify on worker 0 | fresh on worker 1 | +16.28 |
| python__mypy-10430 | verify on worker 0 | verify on worker 1 | −0.23 |
| dask__dask-8597 | verify on worker 1 | verify on worker 0 | −2.51 |
| iterative__dvc-3576 | verify on worker 0 | verify on worker 1 | +0.30 |

The predeclared live-test criterion was **unmet**. The study separates the effect on a conditional eligible issue from its frequency in the original workload. A paper- or issue-weighted gain from cropped inputs cannot be applied to all cumulative agent turns. [Confirmation results](../results/kv/openhands_loops/replication-results.json)

Slurm recorded 879 H100-seconds across 8 single-device jobs. These include historical observations, controls, timing calibration and focal service. The full cumulative replay and eligibility screening ran locally. [Device and input audit](../results/kv/openhands_loops/audit.json)

The largest replication gain was a DVC file view. History skipped a verification and finished **16.28 ms** sooner. This reproduces the defensive mechanism seen in the discovery Hydra issue on a different project and operation. The three held-out donor-to-donor changes had a combined effect of **−2.44 ms**. The next experiment should equip the H100 harness with a real ordinary-prefix prefill comparator, first verifying it against dense outputs. Then time the 46 cumulative opportunities where prefix lengths and modeled waits are relatively close, with the complete 295-arrival frame retained for weighting. Measure attainable savings and multi-token quality before a two-GPU client-latency run.

## Reusable local inputs

The follow-up matched ablation refits three nested policies using the same decision rules and separately checks the deployed history veto against its own text-only control. Two additional H100 route timings completed all 26 recorded-wait comparisons. Selective feedback saved 0.55 ms per eligible issue (−0.28 to +1.93 ms), with one 16.68 ms verification veto accounting for the positive mean. [Request history and verifier feedback](KV_OPENHANDS_HISTORY_ABLATION.md)

The local harness examples are self-contained JSON files. Each contains the current prompt, the two candidate workers' originating prompts, the previous queries, their actual completed receiver counts, and the modeled wait difference. Prompts are expressed as Qwen token IDs. The `start` field in each view locates the 2,048 reusable tokens. Focal verifier outcomes and timings are excluded. The recorded and constructed examples are deliberately labeled. Run from the checkout with the prepared private view banks.

```bash
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_example recorded ../kv-openhands-work/recorded-example.json
"$py" -m analysis.kv_openhands_example constructed ../kv-openhands-work/constructed-example.json
```

Use `--issue` to select another issue from the corresponding choice lock. To reproduce the data from scratch, place the three upstream Parquet shards under `../kv-openhands-work`. The input builder checks their SHA-256 hashes against the pinned release. The following commands run locally with the project's existing study environment and saved H100 outputs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_inputs
"$py" -m analysis.kv_openhands_replay
"$py" -m analysis.kv_openhands_inputs --full
"$py" -m analysis.kv_openhands_census
"$py" -m analysis.kv_openhands_hardware prepare
"$py" -m analysis.kv_openhands_hardware lock
"$py" -m analysis.kv_openhands_hardware report
"$py" -m analysis.kv_openhands_natural
"$py" -m analysis.kv_openhands_natural_measure prepare
"$py" -m analysis.kv_openhands_natural_measure lock
"$py" -m analysis.kv_openhands_natural_measure report
"$py" -m analysis.kv_openhands_replication prepare
"$py" -m analysis.kv_openhands_replication lock
"$py" -m analysis.kv_openhands_replication report
"$py" -m analysis.kv_openhands_report
python -m analysis.kv_openhands_figure
"$py" -m unittest discover -s tests -q
```

[Complete CPU census](../results/kv/openhands_loops/full-census.json) · [Recorded H100 cohort](../results/kv/openhands_loops/natural-eligibility.json) · [Engineering journal](KV_OPENHANDS_LOOPS_JOURNAL.md)

The cumulative-prefix pilot ran an exact-prefix continuation and a verified-interior continuation on the same recorded file view. Its dense-equivalence gate stopped the H100 test before timing. [Cumulative-prefix results and journal](KV_CUMULATIVE_PREFIX.md)

A follow-up using a matched ordinary-prefix control measured a 68.31 ms mean service reduction on the longest-prefix worker over four held-out file views. That worker was the faster verified destination on all four. [Qualified H100 timings and output checks](KV_MATCHED_PREFIX_SERVICE.md)
