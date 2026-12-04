# Two-donor crossover journal

## Freeze the experiment

The previous H100 audit found fresh faster on each of 14 low-overlap single-donor targets. Here I want to know whether a choice between two distinct local donors can produce an opportunity, and whether verifier history identifies the profitable worker after accounting for fresh prefill. I froze a natural screen and a matched stable/switched context experiment before evaluating their outcomes. A saved-data reference will establish what the earlier experiment actually measured for complete pairs. [Protocol](../results/kv/two_donor_crossover/protocol.md)

## Natural screen and a prespecified-before-hardware follow-up

The 24 segments supplied 157,437 arrivals. After enforcing the two-worker and held-out rules, 171 had two distinct eligible donors, from 24 repositories. Metadata chose fresh on all 171. The historical forecast could change the action on at most 16 at their replay waits and the destination on at most two. With equal queues, the destination bound rose to 12. Both original-wait destination candidates arose at equal waits, where the fresh worker is a tie-break. One was outside the original eight-family hardware panel, so we added its prior observations to obtain complete placement coverage. The natural primary sample remains fixed. Three other eligible families supplied paired stable and switched-context targets. [Analytic bounds](../results/kv/two_donor_crossover/bounds.json) · [Placement addendum](../results/kv/two_donor_crossover/placement-addendum.md)

The five earlier complete two-donor measurements included one natural service crossover that persisted over all eight H100 repeats. Its favorable donor was slower to finish at its original queue wait. The controlled archive included a second crossover with signs sensitive to timing repeats. [Retrospective](../results/kv/two_donor_crossover/retrospective.json)

## Prepare the device measurements

The combined prior-only roster contains 24 distinct pairs for 15 incoming cases, including the supplementary natural arrival. Every staged token hash and shared candidate span matched its manifest. The focal prompt hashes and the origin/prior packet are disjoint. The CPU experiments and archive reanalysis have finished. The prospective GPU stage awaits a new authenticated Nano5 session. [Research handoff](KV_TWO_DONOR_CROSSOVER.md)

I reran the entire local screen from the prepared trace packets and reproduced seven selection, input, audit and results artifacts byte-for-byte. All 151 repository tests passed. Two isolated test fixtures also exercised subsequent decision locking and service roster generation at the extreme prior counts; neither fixture contributed data to the experiment.

## Start the prospective H100 run

Job 515239 was submitted with the checksum-verified, 24-pair prior-only packet. I found that the shared submission helper wrote its local receipt into the previous experiment's results directory. I matched the receipt to the job ID and the input digest, moved it alongside this experiment's manifest, and changed the helper to derive the destination from the manifest. The existing allocation supplies the measurements. Before opening the outcomes I also recorded an explanatory direct carry-forward comparator and a hindsight count-to-service diagnostic. [Diagnostic design](../results/kv/two_donor_crossover/hardware-diagnostics.md)

## Lock prior-based decisions

The prior stage completed in 15 allocated H100 seconds. Across 171 held-out natural arrivals, the two candidate destination changes both resolved to the same worker as metadata. For all eight primary natural targets and all three stable controlled targets, history, gated history and metadata chose fresh. In the switched controls, metadata and gated history chose verified reuse for crossplane and pystorm. Always-history and direct carry-forward chose fresh for both. The supplementary natural target tied metadata on placement and therefore requires no focal timing under the addendum. The decisions and rosters were committed at `50c4494` before submitting the natural service job. [Decisions](../results/kv/two_donor_crossover/choices.json) · [Carry-forward choices](../results/kv/two_donor_crossover/carry-choices.json)

## Inspect natural donor timings

Job 515244 completed in 116 allocated H100 seconds. All 16 natural donor alternatives were slower than their paired fresh arm on every repeat. The smallest median loss was 1.83 ms for aioftp. That donor accepted 761 rows and was already on the shorter queue. The eight offline best-finish choices therefore also selected fresh. The second service job, 515245, is measuring the controlled context switches on the separately sealed roster. [Natural measurement receipt](../results/kv/two_donor_crossover/crossover-natural-accounting.json)

## Scope a longer-tool workload after the hardware outcome

The two negative verified choices in the switched panel cost metadata 15.38 ms relative to always-history. No measured donor had a positive median saving. As a separate CPU-only feasibility check, I will allow the cache to admit genuine repeated tools through 4,064 tokens within the same 4,096-token prompts. I will retain original scheduling, prefix and exclusion rules and split sizes at 3,072. I will count naturally occurring two-donor placements and remaining independent families. That count can establish whether a larger useful span is testable in these same sources before committing further GPU time. It cannot establish the direction of any hardware gain.

## Close the timing and feasibility experiments

Job 515245 used 89 allocated H100 seconds. With the context switched to the other donor, metadata predicted that verification would beat fresh by 4.21 ms on crossplane and 2.99 ms on pystorm. Instead fresh won by 10.75 and 4.62 ms at the paired medians. The simple history carry-forward and fitted history policies both selected fresh on every timed input. Switching context reversed the faster donor in two of the three families, yet neither donor beat fresh at the median on any of the 14 measured targets. The common-fresh sensitivity gave a similar total over metadata and the same tie with fresh. Next-token outputs agreed on every route. [Full hardware results](../results/kv/two_donor_crossover/results.json) · [Decision decomposition](../results/kv/two_donor_crossover/diagnostics.json)

The local longer-tool replay counted 416 newly admissible arrivals, 402 without an ordinary prefix hit, 22 with any completed donor, and one with two distinct completed donors. The one belonged to an excluded repository, leaving zero held-out opportunities from the expanded length range. This rules out simply increasing the span limit on these sources as the next independent physical placement test. The three Slurm jobs consumed 220 H100-seconds. [Feasibility counts](../results/kv/two_donor_crossover/long-tool-feasibility.json) · [Report and research decision](KV_TWO_DONOR_CROSSOVER.md)

The final local replay reproduced all four new results and feasibility artifacts byte-for-byte. I also checked the three Slurm receipts against the raw file hashes, verified all 28 donor medians independently, and matched the locked choice files to their pre-timing Git commit. All 152 tests passed.
