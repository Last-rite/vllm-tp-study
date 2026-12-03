# Overnight measurement checkpoints

Times are local to Taipei. CPU verifier predictions of H100 time use the previously measured integer-row lookup table. Direct device measurements are identified separately.

<!-- start -->
## 03:14 CST · Measurement schedule

Two independently sampled panels use 12 source shards, eight interleaved trajectories and two placement rules. Each completed local measurement batch saves a routing lock and target evidence. This journal updates at panel completion and predefined sample sizes.

<!-- coverage-A -->
## 03:19 CST · Panel A workload coverage

Across 24,576 trajectories and 643,171 arrivals, round robin produced 1,559 changed requests with two genuinely observed verifier histories, two distinct origins, and a miss in both prefix caches. These covered 144 task IDs in 105 repositories. Another 799 requests had one history. Prefix/donor affinity produced 27 dual-history and 10 single-history requests. These counts measure possible choices in the cache model. [Panel evidence](../results/kv/overnight_residency/coverage-A.json)

<!-- portability -->
## 03:24 CST · CPU verifier control

The local five-block verifier differed from the archived H100 flags on 8 of 1408 eligible row comparisons across four donor/prompt pairs. The largest absolute score difference was 0.000624601. Both sides used the same threshold. [CPU/H100 control](../results/kv/overnight_residency/cpu-portability.json)

<!-- coverage-B -->
## 03:36 CST · Panel B workload coverage

Across 24,576 trajectories and 619,460 arrivals, round robin produced 1,387 changed requests with two genuinely observed verifier histories, two distinct origins, and a miss in both prefix caches. These covered 167 task IDs in 114 repositories. Another 858 requests had one history. Prefix/donor affinity produced 39 dual-history and 27 single-history requests. These counts measure possible choices in the cache model. [Panel evidence](../results/kv/overnight_residency/coverage-B.json)

<!-- proxy-A-4 -->
## 03:49 CST · Panel A, 4 of 139 tasks measured

Interim prefix of the preselected roster. Counts may change as later tasks finish. Positive time is a predicted saving over calibrated metadata on the same donor pair. Each proxy estimate uses actual current CPU verifier counts only after route choices were sealed.

| Prior histories | Tasks | Changed placements | Wins / losses | Mean proxy saving (ms) | Task-bootstrap 95% interval (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1 | 0 / 1 | -0.094 | [-0.188, +0.000] |
| 2 | 2 | 0 | 0 / 0 | +0.000 | [+0.000, +0.000] |

[Updated panel results](../results/kv/overnight_residency/proxy-A.json)

<!-- proxy-B-4 -->
## 04:15 CST · Panel B, 4 of 141 tasks measured

Interim prefix of the preselected roster. Counts may change as later tasks finish. Positive time is a predicted saving over calibrated metadata on the same donor pair. Each proxy estimate uses actual current CPU verifier counts only after route choices were sealed.

| Prior histories | Tasks | Changed placements | Wins / losses | Mean proxy saving (ms) | Task-bootstrap 95% interval (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1 | 1 / 0 | +0.074 | [+0.000, +0.147] |
| 2 | 2 | 0 | 0 / 0 | +0.000 | [+0.000, +0.000] |

[Updated panel results](../results/kv/overnight_residency/proxy-B.json)

<!-- proxy-A-16 -->
## 07:08 CST · Panel A, 16 of 139 tasks measured

Interim prefix of the preselected roster. Counts may change as later tasks finish. Positive time is a predicted saving over calibrated metadata on the same donor pair. Each proxy estimate uses actual current CPU verifier counts only after route choices were sealed.

| Prior histories | Tasks | Changed placements | Wins / losses | Mean proxy saving (ms) | Task-bootstrap 95% interval (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 5 | 1 / 4 | -0.255 | [-0.640, +0.029] |
| 2 | 8 | 1 | 1 / 0 | +0.265 | [+0.000, +0.795] |

[Updated panel results](../results/kv/overnight_residency/proxy-A.json)

<!-- proxy-B-12 -->
## 08:00 CST · Panel B, 12 of 141 tasks measured

Interim prefix of the preselected roster. Counts may change as later tasks finish. Positive time is a predicted saving over calibrated metadata on the same donor pair. Each proxy estimate uses actual current CPU verifier counts only after route choices were sealed.

| Prior histories | Tasks | Changed placements | Wins / losses | Mean proxy saving (ms) | Task-bootstrap 95% interval (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 1 | 1 / 0 | +0.025 | [+0.000, +0.074] |
| 2 | 6 | 2 | 1 / 1 | -0.864 | [-2.707, +0.114] |

[Updated panel results](../results/kv/overnight_residency/proxy-B.json)

<!-- deadline -->
## 08:00 CST · End of the five-hour observation window

All counts above use completed measurement batches. The stored rosters give the denominator for any unfinished measurements. Feasibility and proxy estimates are separate from hardware-service or client-latency evidence.
