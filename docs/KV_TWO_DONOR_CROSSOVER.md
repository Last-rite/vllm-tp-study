# When can two cached donors change where a request should run?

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

## What the H100 experiment measures

The primary natural panel takes the strongest pre-dispatch candidate in each of eight repositories, prioritizing predicted opposite signs, then predicted saving and donor separation. One additional natural request covers the only possible worker change missing from that roster. Its earlier observations complete the natural placement census. Its two target routes are scheduled for timing only if the measured history changes the worker. It is reported separately. [Primary selection](../results/kv/two_donor_crossover/prior-design.json) · [Placement census](../results/kv/two_donor_crossover/placement-addendum.md)

The controlled panel uses three additional repositories with long genuine tool spans, four distinct chronological source prompts, and divergent origin contexts. The spans have 1,510, 1,604 and 1,738 candidate rows. In each repository the same two origins and the same completed prior are used twice. On one trial the focal request shares the last 1,024 pre-tool tokens with the donor favored when creating the prior. On the other it shares those tokens with the other donor. Tool tokens, prompt length, anchor positions and queue conditions are held fixed. The earlier prefix blocks differ. The targets are controlled interventions on real text. The stable/switched pairing allows the test to distinguish using history well from simply sticking with a previously favorable donor. Metadata already recommends verification for two of the three switched targets and none of the three stable targets. A timing gain shared by both policies would count as a common benefit. [Case-level frozen forecasts](../results/kv/two_donor_crossover/bounds.json)

The sealed first device packet has 24 distinct origin/prior pairs. None of the 15 focal hashes occur in that packet. The next steps are measuring the previous verifier results, freezing both worker choices, and timing each selected target on fresh and each donor. A physical crossover requires one donor to beat fresh and the other to lose on the same input. Measurements use eight balanced repetitions on one H100. Live two-GPU tail latency is a separate endpoint. [Combined device manifest](../results/kv/two_donor_crossover/combined-prior-design.json) · [Split and chronology audit](../results/kv/two_donor_crossover/audit.json)

## What earlier hardware already showed

In the earlier joint-finish archive, five targets had timings for both distinct donors. On the natural `Textualize/textual` request, median service savings versus each donor's interleaved fresh baseline were **+4.10 ms** and **−5.50 ms**. Both signs persisted across all eight repetitions. Worker 0, with the profitable donor, had 7.92 ms more queued work. Fresh on worker 1 was the best measured-service-plus-replay-wait choice. The four controlled requests included one median crossover from `devsnd/tinytag` whose signs varied across repeats. That selected archive demonstrates a physical mechanism. The new study measures transfer to different repositories. [Retrospective per-donor results](../results/kv/two_donor_crossover/retrospective.json)

## Reproduction and handoff

Run from the project checkout with the existing research environment. The first three commands reproduce the frozen CPU bounds, historical H100 reference, and audit using the existing prepared data.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_crossover_measure bounds
"$py" -m analysis.kv_crossover_outcomes
"$py" -m analysis.kv_crossover_audit
```

The local source pipeline is `kv_crossover_sources`, `kv_crossover_screen`, followed by `kv_crossover_measure extend` in the `analysis` package. For hardware, `kv_crossover_measure submit prior` uses the authenticated Nano5 SSH master and Slurm dev. After its result is collected, `kv_crossover_measure lock` records all choices. The natural and controlled timing rosters use separate Slurm jobs run sequentially. The final report command is `kv_crossover_measure report` after both receipts are collected. [Engineering journal](KV_TWO_DONOR_CROSSOVER_JOURNAL.md)
