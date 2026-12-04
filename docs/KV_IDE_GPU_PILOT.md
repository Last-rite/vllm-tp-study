# Two-H100 placement pilot on Crowd Code

## Decisions made before timing

Measure every one of the 71 sealed 512-token worker changes on the 6,410-request Python-edit replay, with the prefix-affinity cache history. Compare the frozen worker-local text policy against the joint text policy. Both have ordinary prefill and the same verifier. All disagreements have a zero-length reusable prefix on both workers. History-based vetoes are outside this comparison.

Include one agreement chosen by fixed hash per switched recording, plus one in each of ten other nonempty recordings selected by hash. These controls exercise the common path. The aggregate paired saving is the sum over the 71 disagreements divided by 6,410, since identical actions have a zero paired difference on matched snapshots. The agreement sample is not used to estimate a percent change in latency across the population.

Each H100 runs every selected path, plus ordinary prefill at the selected prefix, with the cache and donors prepared before timing. Use one warmup and three timed rounds and alternate action order across cards, requests and rounds. Compute within-card median times and average paired differences across the two cards. Positive means faster under joint placement. Record verifier-accepted rows, greedy first-token agreement with ordinary, and a forced-all-fresh diagnostic using the packed path. An additional reject-all verification checks the verifier against the same packed causal implementation. Report numerical disagreement with the stock ordinary path separately. A hash-based ordering interleaves the groups. Save partial checkpoints. Limit the single Slurm dev allocation to six minutes on two H100s, nominally 10 SU at the course rate.

For uncertainty, expose hardware-specific means and leave-one-switched-recording-out results. Bootstrap recording totals as a sensitivity analysis, preserving zero-change recordings and the number of arrivals per recording. Report the 43 ordinary-to-verification switches separately from the 28 donor-to-donor switches. No request queue, model adaptation, or hidden recordings are used for this pilot.
