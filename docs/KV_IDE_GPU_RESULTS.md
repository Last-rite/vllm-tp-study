# H100 results for short IDE completion requests

Joint placement won 14 of the 71 requests on which it changed the worker. On those 71, mean prefill rose from 140.25 to 152.96 ms. This adds 902.34 ms over the discovery trace, or **0.141 ms per arrival** across all 6,410 modeled requests. All 6,339 agreements contribute zero to the paired service difference on matched snapshots. Client p95, throughput under load and the absolute serving time of the full stream were outside this allocation. [Population screen](KV_IDE_INPUT_SCREEN.md) · [Frozen GPU protocol](KV_IDE_GPU_PILOT.md)

| Choice under local placement → choice under joint placement | Count | Local mean | Joint mean | Mean extra time | Joint wins |
|---|---:|---:|---:|---:|---:|
| Ordinary prefill → verify using the other GPU's donor | 43 | 129.52 ms | 150.30 ms | 20.78 ms | 0 |
| Verify → verify using the other GPU's donor | 28 | 156.74 ms | 157.05 ms | 0.32 ms | 14 |
| All changed placements | 71 | 140.25 ms | 152.96 ms | 12.71 ms | 14 |

## What the verifier bought

On the 43 ordinary-to-verified switches, the verifier accepted a median 347 of the 512 matching token positions. On average, accepted positions represented 8.63% of the entire prompt. The verifier processes the early layers, then skips accepted positions in the upper layers while computing the remaining prompt. Even the strongest match in this group, 504 accepted positions in a 4,416-token prompt, took 9.26 ms longer than ordinary prefill. These 43 decisions account for 893.51 of the 902.34 ms aggregate loss. The study timed whole execution paths. It does not separately measure kernel overhead or establish a hardware-independent threshold.

On the 28 donor switches the joint worker accepted more rows 12 times, the same number once and fewer rows 15 times. Mean acceptance went from 264.5 to 258.7 rows. The local and joint verification paths averaged 156.74 and 157.05 ms. Ordinary prefill, measured separately on the same prefix for those requests, averaged 131.78 ms. Ordinary was faster than either verifier choice on all 28 in the two-card mean. All 71 switches had the same zero-token cached prefix on both workers. This isolates a different failure mode from the earlier support data, where giving up a longer cached prefix accounted for much of the loss. A donor can be available and reasonably similar while the chosen execution path still costs more. [Timing and acceptance records](../results/kv/ide_gpu_pilot/analysis.json)

![Paired latency saving plotted against the number of accepted rows for the two switch types.](figures/kv-ide-pilot.png)

## Replication, output checks and scope

Each of two physical H100s ran every selected path for the 71 disagreements and 20 session-stratified agreements. Warmup, donor construction and original prefix preparation were outside the timed prefill. The mean penalties per changed request were 12.84 and 12.58 ms on the individual cards. Swapping the logical workers across physical cards gave penalties of 12.39 and 13.02 ms. For the 43 ordinary-to-verification switches, the sign was negative for joint placement on each card on every request. The 28 donor-to-donor differences were smaller. Eight favored joint placement on both cards, eight favored the local policy on both, and twelve differed in sign. The primary table includes all switches. [Device observations](../results/kv/ide_gpu_pilot/raw.json)

The two policies and the ordinary control returned the same greedy next token on all 71 switches, on both cards. All 152 per-request/card forced-fresh checks matched stock ordinary prefill exactly in KV state and logits. Setting the verifier to reject all rows also matched the forced-fresh execution exactly in all 152 checks. Both cards agreed on accepted-row counts and greedy tokens throughout the panel. Quality here is first-token agreement. No full completion was generated or evaluated.

The ten recordings with switches each had a net penalty. Removing any one of those recordings left a penalty of 0.090–0.141 ms per remaining arrival. A descriptive 95% recording-bootstrap interval on the 75 nonempty recordings was 0.039–0.252 ms extra per arrival. These recordings come from a single software project, with 61 switches from one contributor. The events were real edits and the autocomplete invocations were modeled. The comparison uses frozen prefix-affinity cache histories, an idle longest-prefix reference with a deterministic tie-break, and the same text estimator on both policies. This is a test of joint worker and mode selection. Changing numerical verifier history was outside its design.

## Decision and budget

Keep the 221 unused recordings reserved. Before a larger GPU replay, validate the ordinary-versus-verified cost estimate for short interior spans inside long prompts. Evaluate a revised rule on unseen recordings, against both the frozen joint policy and a local mode selector that can choose ordinary prefill. The current paired results give no evidence for scaling this version on this workload. Since both execution modes return the same first token on these 71 requests, this dataset permits a clean prefill cost comparison at the measured output depth.

Slurm job `516150` completed successfully in 191 seconds on two H100s, using **5.31 SU** at 50 SU per GPU-hour. The previous shared-pool estimate was 57.81 SU remaining. Subtracting unrounded usage gives **52.50 SU estimated remaining**. The two figures are allocation-based. [Slurm receipt](../results/kv/ide_gpu_pilot/cost.json)

Run these commands locally from the repository root to regenerate the analysis and plot from the saved measurements.

```bash
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_ide_pilot_report
"$py" -m analysis.kv_ide_pilot_plot
```
