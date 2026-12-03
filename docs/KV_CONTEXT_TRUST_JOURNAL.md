# Context trust engineering journal

## Freeze the question

The previous timing experiment found both an accurate low-survival prior and a prior that underestimated a rebound. A similar-context rule could distinguish these examples by chance. I am excluding both motivating families and the previous training and evaluation families, and selecting new source segments before looking at outcomes. The primary random comparison uses one donor state per repository. It will test whether the similarity criterion improves forecast accuracy even when a workload supplies few placement changes. [Protocol](../results/kv/context_trust/protocol.md)

## Fit on archived development cases

Among 995 distinct long-tool decision states from 41 development repositories, the weighted median threshold minimized count error. It selected a four-token-set Jaccard overlap of 0.237443. The gate achieved 54.85 accepted-row mean absolute error on these development data, versus 70.94 for metadata and 65.32 for uniform trust in history. These are fitted results. The new panel and GPU selection use the frozen threshold. [Fit](../results/kv/context_trust/gate.json)

## Distinguish tuning from a transfer check

The Nano5 SSH control socket was absent during preparation. While the new segments were being parsed I specified a local validation on the old cohort. Use one hash-chosen state per distinct target within a repository. Leave one repository out at a time, select the threshold on the other families with the same rule, and compare on the omitted family. As a diagnostic, shuffle the similarity scores between these targets within each family, leaving forecasts and actual counts fixed. This asks whether any advantage of the threshold comes from target-specific context beyond family membership. All those targets remain development evidence for the new experiment.

## Held-out counts

The random comparison has 48 distinct donor states, one per independently selected repository. The gated forecast had 39.37 rows of mean absolute error versus 71.12 for metadata and 44.93 for always using history. On the 32 high-similarity observations the prior-to-current accepted count changed by 34.72 rows on average in absolute value. For the 16 low-similarity observations it changed by 135.38. The four near-boundary comparison states all took the history branch. They can show whether history helped there, but cannot distinguish gating from unconditional history. I am keeping the service-time and accuracy endpoints separate. [Held-out count results](../results/kv/context_trust/count-results.json)

## Follow up the incremental routing decision

Primary single-H100 timings are complete. Among the identifiable gate versus metadata comparisons, five changes contributed +24.46 ms. The identical actions under uniform history on those five cases separate the historical-signal benefit from the benefit of gating it. At the realized modeled waits exactly 13 arrivals could still distinguish the gate from unconditional history. Every one has one low-similarity donor; none of the 13 earlier donor observations match the primary current-count measurements. I froze the completed primary outputs and a separate, exhaustive audit of these 13 remaining priors before reading any new outcome. [Residual protocol](../results/kv/context_trust/residual-protocol.md)

## Close the incremental comparison

Job 514887 completed in 15 H100-seconds. Measuring all 13 remaining priors produced zero additional disagreements. The gate and unconditional history therefore select identical worker/mode actions throughout the 1,363 eligible arrivals at the original waits. The primary comparison against metadata retains its original denominator and 77 unresolved cases. Across four successful Slurm jobs the total allocation was 136 H100-seconds. The held-out count result supports using context to identify a reliable prior. The incremental serving result supports screening for actual low-similarity, decision-changing arrivals before commissioning a two-worker live test. [Report](KV_CONTEXT_TRUST.md) · [Exhaustive comparison](../results/kv/context_trust/residual-results.json)
