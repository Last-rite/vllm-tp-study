# Larger matched routing experiment

## Protocol frozen before GPU outcomes

Use one request per software issue from the prior outcome-blind OpenHands census at the 12,288-token receiver limit. Choose the minimum SHA-256 rank within each issue using the fixed salt `native-scale-issue-v1`, record ID and turn. Keep the four pilot requests and the historical 30 mode-transfer issues outside the frame. Publish sizes, exclusions and unchanged decisions. This is a workload enriched for real file rereads. It estimates a conditional placement effect across issues.

Render genuine conversation prefixes and tool definitions with the checkpoint template and thinking disabled. The recorded target assistant response stays out of all policy inputs. Replay chronological prefix and donor caches from earlier completed requests under the neutral two-sibling request-count placement, four issues per group. Use two independent 32,768-token prefix banks and 16 worker-local 2,048-token interior entries per worker. Admit only native prompts within the 12,288-token test envelope, retain their prefill tokens on completion, and exclude generated continuations from the cache. A native tool segment must fit wholly inside the returned text and leave room for 32 anchor tokens. If a re-rendered match disappears or the prefix covers it, ordinary prefill remains available. Freeze idle-queue snapshots to isolate service.

Run the adapted four policies from the pilot. A* uses upstream Dynamo placement with fixed eligible verification. A+ uses the same placement with the frozen text-based gain estimator on the selected worker. B chooses worker and mode jointly. C adds the historical marginal veto and the previously published exact-tie rule where two comparable donors have qualified prior measurements. Collect only historical verification labels before sealing decisions. Freeze the existing cost coefficients and decision margin throughout this study. Cases with cold history fall back to text; identify such cases. The native Local-PIC system remains a separate external comparison.

Use both physical H100s, counterbalance worker/card mappings, and measure the chosen actions after warmup at identical prefix splits. Separately generate the next tool action using a common greedy decoder with a 256-token cap. Check every distinct policy-selected action against ordinary on Dynamo's chosen worker; compare full parsed arguments and names, and count cap hits as incomplete. Record tools as inert data. Exact forced-fresh cache and diagnostic logits are checked at tested verification boundaries. If controls fail, retain the issue as unresolved for affected comparisons. Report the absolute and relative paired mean service effects, leave-one-repository-out sensitivity, and an issue bootstrap interval with its independence assumption. Do not count repeated cards or timing rounds as new requests. Client latency, task success and all-arrival effects need separate measurements.

## Before the focal measurements

The 36 chronological groups contain 9,140 arrivals through the selected turn. Native rendering admitted 4,304 prompts and excluded 4,836 overlength background arrivals from cache updates. All 36 sampled targets fit. Nineteen have an eligible donor on both workers, six on one, and eleven on neither. Only two have qualified-by-geometry historical candidates on both workers. The two-stage procedure sent 23 distinct earlier observations to the H100, without any target packets. The paper's native external worker is still outside this comparison.

Use the upstream worker as the shared tie draw when ordinary predictions are tied. The frozen ordinary linear fit has a negative intercept at very short suffixes. Only its worker-to-worker difference enters the decisions, so the intercept cancels exactly. For a newly resident donor, substitute its origin context for the unavailable previous request and set the unknown prior-prefix length to zero for both text policies. A missing or numerically unqualified past verifier observation reduces C to the corresponding text estimate.

## Decision frequency, recorded before viewing focal timings

All 23 earlier verifier observations passed exact forced-fresh controls. Joint text-based placement changed the upstream-plus-text action on six requests. Five moved verification to the other worker. One changed ordinary prefill to verification on the other worker. A* and A+ agreed on all 36. C and B agreed on all 36. Among the 25 B verification selections, the minimum predicted advantage over ordinary was 49.38 ms. The predeclared veto considers only advantages up to 3.16 ms, and there were zero positive two-worker score ties. The data therefore test joint placement six times and offer no opportunity for the frozen feedback rule to alter an action. Raw prefill times cannot create a feedback benefit where dispatch chose the same path. The split audit found 36 unique target hashes, no overlap between the 36 issues and the earlier 30-issue study, and zero historical measurement prompts identical to a focal target.

## Paired H100 service results

The 36 measured prompts span 4,013–11,431 tokens, with a median of 8,138. Each issue contributes one observation. Both H100s executed every selected action with one warmup and four synchronized timing rounds. Each worker-to-card assignment contributes equally to the mean. Arms choosing the same worker and mode share the measurement. All 60 card-level forced-fresh checks passed, covering the 30 selected issue/worker verification paths on both cards. These checks establish that the reference path reproduces ordinary prefill at the same split. Approximate reuse requires its own action-quality check. [Per-issue timings and uncertainty](../results/kv/four_arm_scale/service-results.json)

| Policy | Worker placement | Mode selection | Mean prefill per issue |
|---|---|---|---:|
| A* | NVIDIA Dynamo 1.6.0 router | Verify whenever its chosen worker has an eligible interior donor | 157.29 ms |
| A+ | Same NVIDIA router | Text estimate on the chosen worker | 157.29 ms |
| B | Compare worker and mode jointly | Same text estimator across both workers | 154.02 ms |
| C | Same joint search as B | Add the frozen historical verifier rule | 154.02 ms |

B saved 3.27 ms per issue versus A+ (2.08%). Switching physical cards gave savings of 3.25 and 3.30 ms. The 95% paired issue-bootstrap interval is −0.11 to +8.92 ms (−0.07% to +5.56%). This interval treats issues as independent. The sample includes 22 Moto issues, eight DVC, three mypy and one each from Dask, MONAI and Pydantic. Removing one repository at a time gave mean savings from 2.38 to 3.68 ms. The repository check is descriptive given the small number of repositories. The older four-request estimate used another template and a different sample. Both remain separate.

| Issue | Rows accepted on A+ → B, out of 2,048 | A+ time minus B time |
|---|---:|---:|
| Moto #5885 | Ordinary prefill → 1,995 | +88.61 ms |
| Dask #6801 | 1,235 → 1,951 | +18.42 ms |
| DVC #5188 | 1,716 → 1,983 | +14.94 ms |
| Moto #7348 | 1,872 → 1,993 | +4.15 ms |
| Moto #6355 | 2,002 → 1,993 | −4.09 ms |
| Moto #6308 | 2,005 → 2,004 | −4.14 ms |
| Other 30 issues | Identical selected action | 0.00 ms |

The largest saving came when Dynamo chose a worker with a 32-token longer prefix, while the other worker could verify an interior block. That one request supplied 75% of the net saving. Removing it leaves 0.84 ms saved per remaining issue. On the five requests where both policies verified but chose different workers, the three faster routes also accepted more rows. Both slower routes gave up 96 exact-prefix tokens and accepted slightly fewer rows. These are observations on matched actions, rather than estimates of the independent cost of a row or token. The two cards agreed on every accepted-row count. [Raw rounds and verifier counts](../results/kv/four_arm_scale/service-raw.json)

![Per-issue change in prefill time for the six changed routes, alongside the 30 unchanged routes.](figures/kv-four-arm-scale.png)

## Generated next actions

The separate generation job executed all 66 distinct issue/route combinations required by the four policies and the ordinary control. For each issue, all outputs used the same card, checkpoint, native tool definitions, greedy decoder and 256-token cap. Decoding stopped when the first complete tool-call payload could be parsed. The offline check validated tool names and arguments against the schemas from each original transcript. Every recorded reference passed this schema check.

| Output measure | Ordinary on Dynamo worker | A* and A+ | B and C |
|---|---:|---:|---:|
| Schema-valid next actions, out of 36 | 35 | 35 | 35 |
| Reached token cap, out of 36 | 1 | 1 | 1 |
| Same tool and arguments as ordinary, among 35 completed | 35 | 33 | 34 |
| Exact match to recorded next action, out of 36 | 5 | 7 | 6 |

A+ and B produced identical complete tool calls on 34 of the 35 issues with completed calls. The exception was Dask #6801. Both chose the file editor, but they chose different paths. A+ reproduced the historical agent's path and B reproduced the ordinary control's path. On Moto #5885, the fastest switch, all arms produced the same call. DVC #9212 reached the cap under every arm, including ordinary. Timing includes all 36 issues. There was no execution of tool calls or measurement of downstream task success. [Per-route action hashes](../results/kv/four_arm_scale/quality-results.json) · [Declared-schema audit](../results/kv/four_arm_scale/tool-schema-results.json)

## What to test next

The larger sample supports a specific placement mechanism. Moving to an interior donor can pay even when the other worker has a slightly longer exact prefix. The magnitude across a population remains uncertain. Both B and C selected exactly the same actions, so this sample supplies zero opportunities to attribute a saving to history.

For a population estimate, freeze complete unseen coding-agent sessions from a broader set of repositories, keep every turn, and report the fraction that changes route before reporting aggregate latency. For a separate history test, count opportunities on CPU using only information observable at dispatch. Count both donors with qualified completed histories and close predicted costs, including ties and cases in the frozen veto range under realistic queue loads. Freeze those strata and their natural frequencies before any GPU timing. Measure B and C on all disagreements and a sampled set of agreements, report the within-stratum effect and weight by the original frequencies for any population claim. If the rule rarely activates even there, that frequency is a research result. Any new rule needs separate development and evaluation sessions.

## Replication and cost

From the checkout root, these commands regenerate the summaries using the sealed evidence. The service comparison and figure use committed artifacts. Quality validation also requires the private decoding output and pinned original transcript shards. The raw incoming prompts, generated arguments and model weights stay outside Git.

```bash
export PYTHONPATH=../kv-four-arm-work/runtime:.
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_scale_report service
"$py" -m analysis.kv_scale_report quality
"$py" -m analysis.kv_scale_tool_schema
"$py" -m analysis.kv_scale_plot
```

| Nano5 Slurm job | Measurement | H100s | Elapsed | Estimated SU |
|---|---|---:|---:|---:|
| 516086 | Historical observations | 1 | 65 s | 0.90 |
| 516087 | Paired service | 2 | 106 s | 2.94 |
| 516089 | Tool generation | 2 | 108 s | 3.00 |
| **Total** | | | | **6.85** |

All three jobs completed successfully. Allocation estimates use 50 SU per H100-hour and the unrounded elapsed times. The quality job's requested wall limit was reduced to nine minutes so even its maximum allocation would fit the study's 20-SU ceiling.
