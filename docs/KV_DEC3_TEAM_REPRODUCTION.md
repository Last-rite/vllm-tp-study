# Reproduce the December 3 results

Work from the root of the research checkout on branch `kv/ian-fresh-time-routing`. The commands in the first two sections read committed anonymized measurements and use standard Python 3.11 or later. They do not reserve GPUs or require model weights. The final three-hour receipt and Git history identify the exact code revision.

## Router and workload teammate

Run `python3 -m analysis.kv_dec3_public_audit routing`. The inputs are the sealed 256-repository choices, the independent whole-stream dynamic-programming bounds, the natural high-reuse population and the two prospective mode-choice reports under `results/kv/overnight_residency/`. Expect 34 worker changes and +1.047 repairs saved per repository for the frozen close gate. On the held-out complete paths, expect +0.00683 accepted rows per arrival for history and +0.02441 for the clairvoyant oracle. In the separate single-resident frame, five of 71,856 arrivals accepted at least 20% of a full prompt. The final lines also report the unseen-family and familiar-family mode comparisons. Positive savings favor history. [Matched worker decisions](../results/kv/overnight_residency/natural-close-confirmation-results.json) · [Prospective familiar-family dispatch lock](../results/kv/overnight_residency/natural-recurring-mode-decisions.json)

To inspect why a decision changed, select a `rows[].id` from the decision lock where `choices.metadata != choices.history`. Match that ID to `per_case` in the priced result. `medians.dense` and `medians.anchor` are measured milliseconds for the same prompt. The pre-dispatch choice uses `predicted` and the 20% cutoff. `accepted_anchor` and `accepted_upper` are evaluator-only observations produced after the choice. The previous count came from the exact completed resident generation identified by `prior`; acquisition of those counts and the focal measurements has separate Slurm receipts. The measured stream had fixed worker placement; the experiment changes local prefill mode. [Hardware pricing](../results/kv/overnight_residency/natural-recurring-mode-results.json) · [Sampling protocol](../results/kv/overnight_residency/natural-recurring-mode-protocol.md)

## Executor and verifier teammate

Run `python3 -m analysis.kv_dec3_public_audit service` and `python3 -m analysis.kv_dec3_public_audit quality`. The service command reads unprofiled H100 repetitions, recomputes medians and validates device receipts. Expect zero wins on four ordinary receiver comparisons, averaging −13.554 ms, and two wins on four high-reuse comparisons, averaging +3.368 ms. The quality command joins the 48 frozen decisions to the physically generated sequences. Expect 38 identical greedy continuations and a stratum-weighted fraction of 0.8223. [Service inputs and raw timing](../results/kv/overnight_residency/natural-anchor-service-raw.json) · [Generation evidence](../results/kv/overnight_residency/natural-anchor-quality-results.json)

On Ian's workstation, open the native Nsight Systems trace with the following commands from the checkout. The SHA-256 should begin `ba70960c4512`. Inspect the `kv_arm` ranges and the nested `kv_layer` ranges, numbered 0–35. The `kv_phase/rotary` ranges isolate receiver-side key realignment. The trace covers ten warmed forward passes; use the unprofiled timings above when quoting wall time.

```bash
sha256sum ../kv-overnight-residency-work/natural-kernel-trace/router-backends.nsys-rep
nsys-ui ../kv-overnight-residency-work/natural-kernel-trace/router-backends.nsys-rep
```

The trace binary is local. Its complete digest, sizes and kernel aggregates are in Git. The public checkout includes the receiver, measurement harness and launch recipes. Fresh model execution also requires the private staged token packets, the authorized Qwen model weights, and the pinned research environment. [Trace manifest](../results/kv/overnight_residency/natural-kernel-trace-profile.json) · [Kernel table](../results/kv/overnight_residency/natural-kernel-trace-results.json)

## Decisions for the next replication

Freeze the same optimized dense alternative and the same calibrated metadata model on both workers. Choose when to invoke a verifier from information published before dispatch. First obtain fixed-state measurements of naturally disagreeing choices in several independent repositories, including a repeated identical-policy timing control. A new live two-GPU comparison becomes informative when those choices save enough total service to exceed run-to-run variation on the full stream. Evaluate generated responses alongside queue latency. The four-row cutoff used in the age/same-session study failed its preregistered condition; preserve the unused 388-pair reserve for a genuinely new hypothesis. [Research plan](KV_TWO_GPU_RESEARCH_PLAN.md) · [Full results](KV_DEC3_EXTENSION_REPORT.md)

For the calibrated follow-up, the routing audit also checks ten priced disagreements, one unpriced disagreement, 45.110 ms saved in the measured sample and 0.6124 estimated microseconds saved per original arrival. The preceding raw-threshold study measured all six disagreements in its sampled frame. [Individual contributions and missing-case sensitivity](../results/kv/overnight_residency/natural-mode-choice-attribution.json)

The source and recorded measurements through the prospective calibration are in commit `81ca70d`. The later window seal identifies the final documentation revision. To audit all three sections in one invocation, run `python3 -m analysis.kv_dec3_public_audit all`.
