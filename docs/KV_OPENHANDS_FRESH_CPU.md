# How often can an interior donor change OpenHands routing?

Across **41,148 admitted turns on previously unmeasured issues**, the joint worker-and-mode policy changed the Dynamo-plus-local-mode decision **147 times (0.36%)**, spanning 137 issues and all 11 repositories. A simple fallback also chose the same move on 141 of those turns. The full decision table gives a smaller and more informative comparison for the learned scheduler. It disagreed with the fallback on **29 turns across 28 issues and eight repositories**. The historical verifier signal changed **zero** decisions. These are CPU replay counts. There are no new GPU timings or generated tool calls in this study. [Counts and repository breakdown](../results/kv/openhands_fresh_cpu/coverage.json) · [Independent decision audit](../results/kv/openhands_fresh_cpu/audit.json)

## Population and controls

The three pinned OpenHands shards contain 6,055 recorded trajectories, 114,461 assistant turns, and 2,438 software issues. We retained whole conversations and original tool definitions when rendering the native checkpoint prompt. The current assistant response was withheld. The replay admitted 50,547 prompts across the whole release. We reserved 127 previously selected or measured issues for comparison and counted fresh decisions on the other 2,311. The excluded issues still contributed chronological cache traffic. Of the 127, 124 appear in prior measurement or development records and three were conservatively excluded for prior selection. The holdout is by issue. All 11 repositories had appeared before. [Frozen protocol](KV_OPENHANDS_FRESH_CPU_PROTOCOL.md) · [Source manifest](../results/kv/openhands_loops/full-source.json)

| Fresh cohort | Turns | Distinct issues |
|---|---:|---:|
| Recorded assistant arrivals | 92,114 | 2,311 |
| Within the 12,288-token context limit | 41,148 | 2,309 |
| Eligible interior donor on at least one worker | 310 | 229 |
| Joint policy changed the Dynamo-plus-local-mode decision | 147 | 137 |
| Joint policy disagreed with the simple fallback | 29 | 28 |
| At least one donor had a comparable earlier verifier event | 17 | 13 |

The original native shortlist required prior verification and contained 57 eligible turns on 36 issues. All 36 had already been measured. Screening every turn also captures the first time a resident donor can serve a later prompt. In the fresh cohort, 2,854 admitted turns contained a tool result long enough for the 2,048-token span and its 32-token anchor. Only 310 had a matching, usable worker-local donor. In particular, a tool that prints a long file need not print the same span again in a different context before eviction. [Per-issue denominators](../results/kv/openhands_fresh_cpu/issue-denominators.json)

Each logical worker has its own exact-prefix and interior cache. Both use identical capacities and implementations for ordinary prefill and verified interior reuse. The simulated arrival order and completion clock, cache capacities, context limit and frozen cost coefficients are shared. At each focal decision both queues are idle. **A+** uses the native NVIDIA Dynamo 1.6.0 worker decision, then scores local verification on that worker. **B** uses the same text-based cost estimates to choose the worker and execution mode jointly. The **fallback** chooses the Dynamo worker unless only the other worker has an eligible donor, then verifies whenever the chosen worker has a donor. **C** adds the frozen verifier-history decision to B. On every fresh request, A+ also agreed with A*, which always verifies an eligible donor on the Dynamo worker. [Four-policy definitions](KV_FOUR_ARM_SCALE.md)

## What caused a different decision?

| Decision among the 310 donor-eligible fresh turns | Turns | Interpretation |
|---|---:|---|
| All three of A+, B and the fallback agreed | 140 | Timing the selected action again cannot distinguish the three choices. |
| B and the fallback moved to the only donor | 141 | A+ chose ordinary prefill on the Dynamo worker. |
| B and A+ stayed with ordinary prefill | 23 | The fallback moved to the other worker for verification. |
| Only B moved to the other donor | 6 | Both workers could verify. A+ and the fallback kept the Dynamo worker. |

The 23 decisions to stay put matter as much to the comparison as the six decisions to switch donors. Sampling only requests where B overrode Dynamo would omit every one of those 23. Across the 147 moves versus A+, 96 followed file views and 51 followed shell results. Moto accounted for 36 moves, mypy for 30 and MONAI for 29. The largest contribution from any one issue was three turns. Upstream tie-breaking also matters. There were 110 changes under every admissible equal-prefix tie choice and 180 under at least one choice. The recorded draw gave 147. These are sensitivity bounds on the count. [Sealed per-turn actions and tie alternatives](../results/kv/openhands_fresh_cpu/donor-decisions.json.gz)

The 17 turns with a comparable earlier verifier event never reached a decision where an unknown numerical observation could affect the answer. Checking both orientations of every upstream tie also produced zero B–C disagreements. Under this cache configuration and idle decision setup, collecting new failure fractions for these turns cannot distinguish the policies. Different context limits, donor sizes, queue loads or histories induced by live routing would constitute a different experiment.

## Consequences for a paper showcase

OpenHands provides a natural example of a prefix-aware router overlooking an interior donor on the other worker. This occurred on issues from every repository. The 141 moves shared with the fallback show exactly how much of that behavior can be obtained by checking donor availability alone. The earlier 36-issue H100 sample measured 3.27 ms saved per selected request with a 95% issue-bootstrap interval from −0.11 to +8.92 ms. It was enriched for rereads. Applying that number to the 41,148 fresh turns would mix populations. [Earlier H100 timings and output checks](KV_FOUR_ARM_SCALE.md)

For a later GPU comparison with a tight budget, the 29 B-versus-fallback disagreements provide a targeted test of whether the learned choice improves service or preserves the next tool action. Include both the 23 decisions to stay and the six decisions to move. Pair the two actions on identical snapshots, reverse physical-card order, and check generated tool names and arguments against an ordinary-prefill control. A workload-wide service estimate also needs the natural denominator and allowance for dispatch overhead, even on agreements. The wider three-way comparison has 170 disagreement turns on 151 issues. The separate 137-entry issue-level roster selects one turn per issue from B-versus-A+ moves only and serves that narrower comparison. [Conditional issue roster](../results/kv/openhands_fresh_cpu/conditional-roster.json)

## Verification and reproduction

All 36 original focal requests reproduced their native token hashes, cached prefix lengths, donor identities, history keys, frozen scores and chosen actions. A second pass compared render metadata for all 9,140 overlapping turns across 551 trajectories and every token in their 4,304 admitted prompts. The local Dynamo binary matched the pinned upstream wheel. Source shards and private token views stayed on the workstation. GPU allocation and SU use were zero.

The commands below run on CPU from the repository root with the existing local input and runtime caches. The second invocation of `screen` reuses sealed upstream tie draws and checks the reconstructed decision records for equality.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=../kv-four-arm-work/runtime:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_fresh_cpu render
"$py" -m analysis.kv_openhands_fresh_cpu clock
"$py" -m analysis.kv_openhands_fresh_cpu screen
"$py" -m analysis.kv_openhands_fresh_cpu report
"$py" -m analysis.kv_openhands_fresh_cpu audit
```
