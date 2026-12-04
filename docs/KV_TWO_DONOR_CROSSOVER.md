# When can two cached donors change where a request should run?

**Verifier history changed the worker on 0 of 171 held-out natural arrivals at their replayed waits.** On the eight natural requests timed on H100, even the faster of the two donors lost to fresh prefill. On the controlled switched-context inputs, history saved **15.38 ms total over metadata** by avoiding two costly verifications. It tied shortest-queue fresh. The controlled inputs reveal a benefit of using history to reject reuse. They yielded no case where verified reuse finished faster than fresh by median service time. [Measured outcomes](../results/kv/two_donor_crossover/results.json)

## What the new natural traffic establishes

The CPU replay covered 157,437 arrivals from 24 new trace segments. A request qualified for the experiment when it had a 4,096-token input, a repeated tool with at least 820 candidate rows, no ordinary prefix hit, and a distinct donor with a completed local verifier observation on each worker. The origin, prior and target had to belong to the same held-out repository. The source order is real. Queue waits are simulated with two workers and 70% nominal offered load. [Frozen protocol](../results/kv/two_donor_crossover/protocol.md) · [Source roster](../results/kv/two_donor_crossover/sources.json)

| Filter applied in order | Arrivals remaining |
|---|---:|
| All arrivals | 157,437 |
| Full-length request and sufficiently long candidate span | 31,123 |
| No ordinary prefix hit on either worker | 29,784 |
| Completed usable verification history on both workers | 679 |
| Distinct resident donors | 678 |
| Held-out source and repository checks | 171, across 24 repositories |

Metadata predicted fresh execution on all 171. I then swept each donor's historical accepted count from zero through the full reusable span under the frozen predictor. Its predicted saving is monotone for a fixed request. Comparing the extreme gain combinations bounds every action the historical policy could take. This test requires no current-request GPU outcome. [Complete bounds](../results/kv/two_donor_crossover/bounds.json)

| Queue assumption | Eligible | Could change execution mode or worker | Could change worker | Repositories with a possible worker change |
|---|---:|---:|---:|---:|
| Wait at dispatch in replay | 171 | 16 | 2 | 2 |
| Set waits equal, preserving the same cache states | 171 | 17 | 12 | 8 |

Both possible worker changes at the original waits involved tied queues. Fresh can run on either worker at identical modeled cost in those cases. A destination change counts as a latency gain only if verified service physically beats fresh. The 169 other arrivals have a fixed history-versus-metadata placement under every admissible prior result. Fourteen further cases could still change mode on the same worker. [Complete opportunity frame](../results/kv/two_donor_crossover/frame.json.gz)

## How the H100 cases were selected

The primary natural panel takes the strongest pre-dispatch candidate in each of eight repositories, prioritizing predicted opposite signs, then predicted saving and donor separation. One additional natural request covers the only possible worker change missing from that roster. Its earlier observations complete the natural placement census. Its measured history selected the same worker as metadata. Under the addendum this resolved its placement without requiring focal timings. [Primary selection](../results/kv/two_donor_crossover/prior-design.json) · [Placement census](../results/kv/two_donor_crossover/placement-addendum.md)

The controlled panel uses three additional repositories with long genuine tool spans, four distinct chronological source prompts, and divergent origin contexts. The spans have 1,510, 1,604 and 1,738 candidate rows. In each repository the same two origins and the same completed prior are used twice. On one trial the focal request shares the last 1,024 pre-tool tokens with the donor favored when creating the prior. On the other it shares those tokens with the other donor. Tool tokens, prompt length, anchor positions and queue conditions are held fixed. The earlier prefix blocks differ. The targets are controlled interventions on real text. The stable/switched pairing allows the test to distinguish using history well from simply sticking with a previously favorable donor. Metadata already recommends verification for two of the three switched targets and none of the three stable targets. A timing gain shared by both policies would count as a common benefit. [Case-level frozen forecasts](../results/kv/two_donor_crossover/bounds.json)

The sealed first device packet has 24 distinct origin/prior pairs. None of the 15 focal hashes occur in that packet. We measured those previous results in a prior-only job and froze all choices in commit `50c4494` before timing any current target. A physical crossover requires one donor to beat fresh and the other to lose on the same input. Measurements use eight balanced repetitions on one H100. Live two-GPU tail latency is a separate endpoint. [Combined device manifest](../results/kv/two_donor_crossover/combined-prior-design.json) · [Split and chronology audit](../results/kv/two_donor_crossover/audit.json)

## Natural and controlled timing results

A positive saving in the table means that the first policy finished earlier than its comparator. Each request contributes the median of eight paired timing differences. The natural panel uses its original modeled wait. The controlled workers have equal waits. The last column gives the completion savings achievable by choosing with knowledge of the measured donor medians.

| Panel | Requests | History changes worker vs metadata | Donor pairs on opposite sides of fresh | History over metadata | History over shortest-queue fresh | Best measured choice over fresh |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 8 | 0 | 0 | 0.00 ms | 0.00 ms | 0.00 ms |
| Controlled, stable context | 3 | 0 | 0 | 0.00 ms | 0.00 ms | 0.00 ms |
| Controlled, switched context | 3 | 2 | 0 | **+15.38 ms** | 0.00 ms | 0.00 ms |

The analytical exclusion and the two measured placement candidates together settle the destination comparison on all 171 natural arrivals. Using all available historical counts additionally proves an identical worker **and mode** for 164. Seven could still differ in execution mode on the same worker. Physical timings cover the eight selected natural targets. Across all 128 natural donor-versus-fresh pairs of repetitions, fresh won every time. The closest race was aioftp, where the donor accepted 761 rows and lost by 1.83 ms at the median. The comparison at equal waits also gave fresh the lowest median cost on all eight targets. [Full-frame action bounds](../results/kv/two_donor_crossover/full-frame-action-bounds.json) · [Natural H100 timings](../results/kv/two_donor_crossover/crossover-natural-raw.json)

### What changed when the preceding context switched donors?

The table gives verified service minus fresh service for each donor, expressed as **extra milliseconds**. The first donor in each column pair is the one whose suffix was used when constructing the prior. After the switch, the other donor shares the focal suffix.

| Repository | Stable, prior-favored donor | Stable, other donor | Switched, prior-favored donor | Switched, other donor | Cost avoided by history on switched request |
|---|---:|---:|---:|---:|---:|
| nginxinc/crossplane | 11.00 | 14.01 | 14.43 | 10.75 | **10.75 ms** |
| inducer/pytools | 7.03 | 17.43 | 7.56 | 14.85 | 0.00 ms |
| pystorm/pystorm | 15.59 | 16.72 | 22.32 | 4.62 | **4.62 ms** |

The donor sharing the current 1,024-token pre-tool suffix had the better median verified service on five of six requests. Switching the suffix reversed which verified donor was better in two of three repositories. Metadata identified that better donor on its two verification attempts, but fresh execution was faster still. For crossplane, metadata forecast 4.21 ms of savings and verification actually cost 10.75 ms extra. All eight repeats favored fresh there. For pystorm, metadata forecast 2.99 ms of savings and verification cost 4.62 ms extra at the median. Fresh won seven of eight repeats there. Using a common fresh timing across each request's donors gives a 14.81 ms total advantage for history over metadata. [Controlled raw timings](../results/kv/two_donor_crossover/crossover-controlled-raw.json) · [Comparisons under both timing conventions](../results/kv/two_donor_crossover/results.json)

On all three switched requests, pre-tool similarity to the previous request fell below the frozen threshold. The context gate reverted to metadata, including its two losing verifications. Always using the fitted history forecast and directly carrying forward the prior accepted count both chose fresh on every timed request. Even substituting the *current* accepted count into the frozen hardware conversion would have selected fresh everywhere. The largest observed count across the 28 donor alternatives was 761 rows against a fitted equal-wait break-even of about 820. In this input regime history helped avoid overly optimistic reuse predictions, but the simpler fresh policy achieved the same measured completion times. The two changes of destination happened with equal queues, where fresh worker identity alone has zero modeled time value. [Locked primary choices](../results/kv/two_donor_crossover/choices.json) · [Direct-carry and true-count diagnostics](../results/kv/two_donor_crossover/diagnostics.json)

The physical experiment used **220 allocated H100-seconds** across three sequential Slurm jobs, comprising 15 seconds for the prior counts, 116 for natural service and 89 for controlled service. All 28 verified donor routes and all 28 forced-fresh controls agreed with dense fresh on the next token. The control checks one next token per route. Service is measured on one H100 and each counterfactual uses the same reference queue path. Live two-GPU latency, policy-induced cache changes and the end-to-end cost of acquiring a prior remain open. [Prior receipt](../results/kv/two_donor_crossover/crossover-complete-prior-accounting.json) · [Natural receipt](../results/kv/two_donor_crossover/crossover-natural-accounting.json) · [Controlled receipt](../results/kv/two_donor_crossover/crossover-controlled-accounting.json)

## Could longer recurring tools supply a viable natural test?

The original parser admitted tools up to 2,048 tokens. After the H100 experiment I replayed the same 157,437 arrivals locally with admission extended through 4,064 tokens, still leaving 32 tokens in the 4,096-token prompt for preceding context. I recovered the long tool's identity from the original message tokens, kept the prefix-cache and local completion rules, and allowed the bigger objects to consume cache capacity. This is a new residency intervention. The original-length range consequently had 170 eligible appearances under the expanded cache policy, compared with 171 on the primary path. [Long-tool feasibility data](../results/kv/two_donor_crossover/long-tool-feasibility.json)

| Newly admitted tool length | Full-length arrivals | Without ordinary prefix hits | At least one completed donor history | Two distinct completed donors | After repository and source exclusions |
|---|---:|---:|---:|---:|---:|
| 2,049–3,072 | 312 | 302 | 16 | 0 | 0 |
| 3,073–4,064 | 104 | 100 | 6 | 1 | 0 |

Of the **416** longer arrivals, 168 involved an identical tool in multiple distinct prompts in the same repository and segment. Only 22 had any completed donor history available after accounting for prefix hits. The one two-donor event belonged to an excluded repository. In these sources, greater span length alone provides no additional held-out natural two-donor test. [Local reconstruction](../analysis/kv_crossover_long_tools.py)

## Research decision

The reproducible benefit here is defensive: verifier history prevented two unprofitable reuse attempts on a deliberately selected switched-context panel. The natural placement census, fresh-baseline comparison and long-tool feasibility screen give no basis for promoting this configuration to live two-GPU evaluation. The next informative input regime is an independently sourced workload in which a long shared document or tool genuinely recurs across different surrounding contexts. First measure how often two distinct workers actually retain donors and completed observations. On separate development documents, verify that at least one receiver can physically beat fresh. Then freeze the policy and evaluate both donors and fresh on untouched documents, keeping the natural arrival denominator. This distinguishes an opportunity supplied by the workload from a gain contributed by the scheduler.

## What earlier hardware already showed

In the earlier joint-finish archive, five targets had timings for both distinct donors. On the natural `Textualize/textual` request, median service savings versus each donor's interleaved fresh baseline were **+4.10 ms** and **−5.50 ms**. Both signs persisted across all eight repetitions. Worker 0, with the profitable donor, had 7.92 ms more queued work. Fresh on worker 1 was the best measured-service-plus-replay-wait choice. The four controlled requests included one median crossover from `devsnd/tinytag` whose signs varied across repeats. That selected archive demonstrates a physical mechanism. The new study measures transfer to different repositories. [Retrospective per-donor results](../results/kv/two_donor_crossover/retrospective.json)

## Reproduction and handoff

Run these commands from the project checkout with the existing research environment. The reports use the saved device measurements. The full-frame census and source audit also use the private trace packets.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_crossover_measure bounds
"$py" -m analysis.kv_crossover_outcomes
"$py" -m analysis.kv_crossover_audit
"$py" -m analysis.kv_crossover_measure report
"$py" -m analysis.kv_crossover_diagnostics census
"$py" -m analysis.kv_crossover_diagnostics report
"$py" -m analysis.kv_crossover_long_tools
```

The local source pipeline is `kv_crossover_sources`, `kv_crossover_screen`, followed by `kv_crossover_measure extend` in the `analysis` package. For hardware, `kv_crossover_measure submit prior` uses the authenticated Nano5 SSH master and Slurm dev. After its result is collected, `kv_crossover_measure lock` records all choices. The natural and controlled timing rosters use separate Slurm jobs run sequentially. The final report command is `kv_crossover_measure report` after both receipts are collected. [Engineering journal](KV_TWO_DONOR_CROSSOVER_JOURNAL.md)
