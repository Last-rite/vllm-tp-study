# What worker placement, mode selection and verifier history each buy

## Two physical GPUs, one frozen dispatch snapshot per coding issue

On 26 recorded OpenHands tool rereads, the joint scheduler reduced estimated finish time from **149.76 to 145.61 ms** compared with SGLang's request-count placement and two workers that always attempt verified reuse. That is **4.15 ms per request, or 2.77%**. The advantage came from seven decisions to skip verification. Each of those seven paid off. The confidence interval for the additional contribution of verifier feedback crosses zero. [Design and sealed decisions](../results/kv/openhands_loops/prior-crossover-design.json) · [H100 measurements and attribution](../results/kv/openhands_loops/prior-crossover-results.json)

| Baseline and comparison | Mean saving per eligible request | 95% issue bootstrap interval |
|---|---:|---:|
| SGLang placement with ordinary prefix → full joint policy | 12.86 ms | 8.09 to 17.48 |
| SGLang placement with fixed verified interior → full joint policy | 4.15 ms | 1.36 to 7.48 |
| Shortest remaining wait with fixed verified interior → full joint policy | 4.30 ms | 1.57 to 7.57 |
| SGLang placement → our placement, with both arms forced to verify | −0.04 ms | −0.43 to 0.25 |
| Force verification on our chosen worker → let our policy choose its mode | 4.18 ms | 1.47 to 7.50 |
| SGLang placement with fixed verification → our text-only joint scheduler | 3.51 ms | 0.95 to 6.63 |
| Our matched text-only joint scheduler → add completed verifier feedback | 0.64 ms | −0.13 to 2.04 |

The first two comparisons answer different questions. Ordinary prefix caching reuses identical leading tokens. Both workers have zero matching prefix blocks on these sliding-window prompts. The fixed verification comparator still gets the same matched 2,048 interior tokens, the same donor and the same repair implementation on whichever worker it selects. The prior placement is an exact trace implementation of SGLang's TOTAL_REQUESTS dispatch rule, including the first-rank tie. Each outstanding count was independently reconstructed from simulated completions. With an actual SGLang controller, reports can be stale. Preble's E2 uses additional prompt-aware load estimates. A deployment comparison against Preble remains open. [SGLang implementation](https://github.com/sgl-project/sglang/blob/49a73ae3b9a0e6e6bd68f91f742428447132418c/python/sglang/srt/managers/data_parallel_controller.py#L147-L162) · [Preble](https://arxiv.org/abs/2407.00023)

There are two ways to attribute the same 4.15 ms. Changing placement under forced verification saved −0.035 ms. Permitting mode selection on the chosen worker then saved 4.185 ms. Alternatively, giving a text-only scheduler the full worker/mode action space saved 3.506 ms. Adding matched verifier history saved another 0.644 ms. These decompositions start from the same baseline and must not be added together. The text-only policy uses information about previous requests, their geometry and lexical similarity. It is a project comparator with the same action space. The separable history claim concerns the numerical result of a past verification on a particular donor. [Matched feature definitions and original leakage tests](KV_OPENHANDS_HISTORY_ABLATION.md)

The two-card job completed all 52 worker routes on each of two distinct H100s. It closes the 16 missing worker routes, including all five missing same-worker veto controls. Swapping the physical cards gave 4.22 and 4.08 ms for the primary comparison. Fifteen actions were identical, ten changed for the better and one for the worse. The seven individually profitable vetoes saved 4.53–25.19 ms. Leaving out one repository at a time gave 3.37–5.68 ms for the primary comparison. For feedback alone, leaving out DVC changed the mean to −0.08 ms. Every arm in the table matched the ordinary next-token decision on all 26 issues on both cards. The optimized and alternate reference verifiers nevertheless disagreed on 4–51 row decisions per route. The two physical cards agreed on every optimized mask, including the 36 routes already measured earlier. Whole generated answers and task success remain unmeasured here. [Raw GPU output](../results/kv/openhands_loops/prior-crossover-raw.json) · [Slurm accounting](../results/kv/openhands_loops/prior-crossover-accounting.json)

KVShare contributes selective recomputation and hit-rate-based request prioritization in continuous batching. The externally sourced part of our fixed-verify comparator is SGLang's replica dispatch rule. The project receiver is identical across the fixed-verify and selectable-mode arms. This comparison identifies a system-level contribution under a common executor. A claim of algorithmic priority over published chunk-reuse or scheduling methods needs a separate comparison. [KVShare](https://arxiv.org/abs/2503.16525) · [Cache-Craft](https://arxiv.org/abs/2502.15734)

These are paired service times plus modeled waits from a common cache snapshot. The reported estimates exclude dispatcher CPU overhead and network transport. Both policies averaged 16.62 ms of replay wait. Device service averaged 133.15 and 129.00 ms respectively. The trace contains real request contents and order within an attempt. Recorded human or client arrival times are unavailable. This experiment uses warm resident caches, independent GPU replicas and synchronized host timings. It measures neither live client tail latency nor cache trajectories after changing the scheduler. Each interval resamples whole issues from six repositories, conditional on this eligible panel.

## Which coding-agent patterns create an opportunity?

We ran six append-only replays over all **114,461 arrivals**, **2,438 issues**, and **11 repositories**. Each arm saw every request. The streams differed in the number of sibling attempts at an issue that could be active simultaneously and in the dispatch rule that populated each worker's cache. A useful observation had to be completed, local to the donor generation and applicable to the repeated interior span. The two-sibling prefix-and-wait replay reproduced the earlier full census, including the tool-level counts. [Protocol](../results/kv/openhands_loops/sibling-opportunities-protocol.md) · [Counts by tool and cohort](../results/kv/openhands_loops/sibling-opportunities.json)

| Placement | Maximum concurrent attempts per issue | At least one usable history | Two distinct ready donors | Also within 512 prefix tokens and 20 ms wait |
|---|---:|---:|---:|---:|
| Prefix and remaining wait | 1 | 1,299 | 108 | 23 |
| Prefix and remaining wait | 2 | 1,135 | 295 | 42 |
| Prefix and remaining wait | 4 | 1,005 | 264 | 20 |
| SGLang request count | 1 | 1,208 | 268 | 52 |
| SGLang request count | 2 | 1,104 | 356 | 41 |
| SGLang request count | 4 | 983 | 326 | 27 |

Two siblings produced more two-donor opportunities than four under both placements. A higher raw match count can still leave one worker clearly faster. At two siblings, file views accounted for 40 of the 42 closely matched arrivals with prefix-and-wait placement and 39 of 41 with SGLang placement. This makes file rereads a defensible source of placement cases, while 41/114,461 gives their scale in the overall trace.

Mode selection can operate with one donor and a fixed worker. At two siblings with request-count placement, the chosen worker had a usable prior on 299 of 1,355 undo arrivals (22.1%), 364 of 46,684 file-view arrivals (0.78%), and 114 of 24,397 shell arrivals (0.47%). Thus undo has the highest rate while file views supply more cases. These counts establish eligibility. The fixed-worker gate still needs to predict when executing verification will cost more than it saves. Across all tools, 777/114,461 arrivals had usable history on the chosen worker in this modeled schedule. [Local donor and input manifest](../results/kv/openhands_loops/worker-local-opportunities.json)

## Experiment log

1. Froze the external dispatch rule, comparison arms, quality checks and issue-level analysis. Expanded the original five-route follow-up to both workers on every issue so that decisions involving a different worker could be scored on identical hardware.
2. Replayed the original grouped stream locally to recover queue counts and check their agreement with unfinished completions. Sealed the prior and project choices before submitting job 515936. The prior and full policy disagreed on 11 actions before any new timings were available.
3. While the two H100s ran, varied sibling concurrency and placement independently on the full corpus. The high rate for undo operations prompted a second CPU audit of history on the actual destination, including prior/focal context lengths and repository coverage.
4. Registered a prospective fixed-worker transfer on complete conversation prefixes. Selected one issue per example with a disjoint development/confirmation repository split. The first single-H100 job receives preceding requests for both sets and development focal requests. The held-out focal packet is built only after sealing predictions. [Transfer protocol](../results/kv/openhands_loops/local-mode-transfer-protocol.md)

5. Checked the length of the focal request, the previous observed request and the relevant portion of the donor. All 299 chosen-worker undo opportunities had positive prefixes on both requests. Zero previously unmeasured undo issues fit the 12,288-token receiver envelope. Expanding the envelope to 32,768 would expose five arrivals from four new issues. At 65,536 it would expose **142 arrivals from 78 issues**. A 12K file-view result therefore says little about a 64K undo workload. [Context-limit sensitivity](../results/kv/openhands_loops/worker-local-context-limits.json)
6. Froze the fixed-worker roster at 30 issues across nine repositories. It contains 16 file views and 14 shell calls. The training packet passes every matched-prefix control on all 30 earlier donor observations and all 16 development targets. Every development case benefited from verification (44.62–117.02 ms). Both models therefore selected verification on all 14 remaining issues before their targets reached the GPU. This already sealed a zero incremental action effect for feedback. The untouched target timings still determine whether the two policies missed a profitable veto and whether stock and verified predictions agree. [Pre-dispatch decisions](../results/kv/openhands_loops/local-mode-transfer-choices.json)

7. All 14 held-out targets from four repositories passed the stock-versus-forced-fresh numerical controls. The standard verifier beat ordinary prefix by **58.40 ms per request** (95% issue interval 46.13–69.78), ranging from 9.77 to 95.52 ms. The seven file views averaged 50.52 ms, the seven shell results 66.27 ms. Both the text-only and feedback models chose the faster action on every issue, as did always verifying on the prior worker. Adding history reduced forecast MAE from 10.80 to 9.94 ms but changed zero decisions and saved **0.00 ms**. The verified path agreed with stock on 52/56 next-token predictions along four common-token positions per request. These are paired prefill implementations with different kernels. The service gain combines their kernel and KV reuse effects. The evidence does not establish equivalent generated tool calls. This transfer uses one H100 at fixed worker placement; it complements the separate two-H100 experiment. [Held-out timings, quality and predictions](../results/kv/openhands_loops/local-mode-transfer-results.json)
8. As a retrospective stress test on the cropped panel, chose the faster always-verifying donor using half of the repetitions and priced that choice using the other half, then reversed the halves. Even against this timing-informed fixed verifier the deployed joint policy saved 3.72 ms (0.87–7.11). Allowing the timing-informed selector to choose among all four actions saved another 0.90 ms (0.05–2.06) over the deployed joint policy. The identity of the best fixed donor was stable across halves for 25/26 requests. This measures observed decision headroom on these inputs. A real dispatcher cannot see current-request service times before choosing. [Split-repetition analysis](../results/kv/openhands_loops/fixed-verify-headroom.json)

## Decision for the next round

Use the broad system comparison and the matched ablation side by side. The two-H100 result supports a mode-selecting scheduler on cropped tool rereads, including against a baseline already capable of interior reuse. The 14 new cumulative cases support verified execution, but every case favored the same mode. That population is a negative control for claims of feedback-guided routing. The two studies also differ in prefix position, prompt length and receiver implementation, so the difference between their gains cannot be attributed to cropping alone.

The next development experiment should vary the length of the matching interior span within the **same file reread**, retaining the exact prefix, worker, donor origin and remaining prompt. Use predetermined lengths such as 256, 512, 1,024 and 2,048 tokens. Time ordinary prefix, verified interior and a forced-fresh pass through the same packed implementation. The third arm measures how much of the contrast comes from kernel choice. Measure the completed historical failure fraction at each candidate length. Look for development regimes that contain both profitable verification and costly verification, especially when the text-only time estimate is close to zero. Then freeze one rule and test it across fresh issues and repositories, reporting the number of all arrivals it affects, its effect per decision, and its effect over all arrivals. This directly tests whether the extra verifier information changes the sign of a decision correctly.

For long-context transfer, real undo operations are the best-supported opportunity by **frequency**. At a 65,536-token envelope, 78 new issues have candidate observations. Qualify the receiver's memory, numerical control and multi-token output quality at those lengths before timing a large test. For the separate placement question, use file rereads with two distinct ready donors and similar finish costs. Keep both GPUs in verified mode when scoring placement. A confirmatory live two-worker test should allow cache contents and queues to evolve under each policy and report client p95, mean latency, throughput and task quality at identical offered load. This is where to compare a full prior cache-aware server such as Preble. A deployment claim would need its corresponding live evidence.

## Reproduction and allocation

Run from the repository root with the archived private source inputs present. These commands rebuild the replay counts, verify the saved H100 receipts and regenerate the reports locally. The single-H100 transfer consumed 160 and 76 GPU-seconds in jobs 515938 and 515945. The two-card crossover consumed 638 GPU-seconds in job 515936. The three jobs total **874 GPU-seconds**, approximately **12.14 SU** at the project's estimated conversion of 72 GPU-seconds per SU. [Crossover receipt](../results/kv/openhands_loops/prior-crossover-accounting.json) · [Training receipt](../results/kv/openhands_loops/local-mode-train-accounting.json) · [Confirmation receipt](../results/kv/openhands_loops/local-mode-test-accounting.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_sibling_opportunities
"$py" -m analysis.kv_worker_local_opportunities
"$py" -m analysis.kv_worker_local_opportunities --context-limits
"$py" -m analysis.kv_prior_crossover_report
"$py" -m analysis.kv_fixed_verify_headroom
"$py" -m analysis.kv_local_mode_transfer lock
"$py" -m analysis.kv_local_mode_transfer report
"$py" -m unittest tests.test_kv_external_baseline tests.test_kv_openhands tests.test_kv_openhands_history_ablation
```
