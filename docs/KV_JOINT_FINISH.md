# Can verifier history choose the GPU that finishes first?

**At the waits the natural requests encountered in replay, adding verifier history changed zero of 2,364 eligible decisions.** Both schedulers used verified reuse three times. Together those choices saved a measured 20.42 ms over choosing fresh on the shortest queue. The incremental saving attributable to history was zero. We also found a reproducible individual win and a reproducible individual loss when we changed the wait gap. Both help explain what a successful routing policy would have to predict. [Complete pricing](../results/kv/joint_finish/breakpoints.json) · [Hardware and family audit](../results/kv/joint_finish/audit.json)

## What the scheduler knew

Before dispatch, each worker offered fresh execution and, if it had a resident donor and a completed local observation, verified reuse. Both schedulers could choose among those actions. One estimated accepted rows using prompt and donor metadata. The other added the donor's most recent failed fraction. Both used the same estimated queue waits, fresh fallback, hardware conversion, and tie rule. A hit in the ordinary prefix cache on either worker took the common prefix path and was counted separately. The controlled experiment ensured that each worker held a different donor and had already processed one qualifying prior. [Protocol and controls](../results/kv/joint_finish/protocol.md)

We fit the hardware conversion on 19 previously timed, distinct origin/target pairs of length 4,096. For predicted accepted fraction `f` of the whole prompt, the estimated saving over fresh execution was `−19.83 + 99.15 × f` ms. Leaving one calibration pair out at a time gave a mean absolute error of 3.16 ms. Each worker could always use fresh execution if its predicted saving was negative. If the verified savings on the two workers are `s0` and `s1`, the maximum extra wait worth paying for worker 1 is `max(0, s1) − max(0, s0)`. A worker that genuinely saves 12 ms of execution can absorb 4 ms of extra wait and still finish 8 ms earlier. [Calibration data and fitted coefficients](../results/kv/joint_finish/millisecond-fit.json)

The source traces preserve each software agent's request order but do not supply shared wall-clock arrivals. We replayed the same eight-stream interleavings from twelve segments, using 100 ms mean interarrival time, 140 ms service on the reference path, and two worker-local caches. The donor's prior had to complete before dispatch and match the current cache generation. We used archived H100 observations where available, measured missing past observations separately, and locked choices before reading any new target timing. The outcome combines modeled wait with physical service from one H100. It cannot establish a live two-GPU tail latency. [Sealed choices](../results/kv/joint_finish/choices.json.gz) · [Prerecorded timing roster](../results/kv/joint_finish/timing-roster.json)

## Natural arrivals and the controlled two-donor test

| Panel | Eligible targets | Different actions | Different workers | History gain over metadata | History gain over always fresh |
|---|---:|---:|---:|---:|---:|
| Natural requests at their modeled waits | 2,364 | 0 | 0 | 0.00 ms | +20.42 ms total |
| Controlled targets, one distinct donor per worker and equal waits | 181 | 3 | 2 | +1.46 ms total | 0.00 ms |

Across all 79,579 natural arrivals, 28,252 had ordinary prefix coverage on at least one worker. Of the 2,364 eligible for this new comparison, 1,891 had a usable donor on one worker and 473 had different usable donors on both. All 473 yielded identical decisions from the two policies. Across the full eligible panel, both picked a different worker than shortest-queue fresh exactly once. Even the common 20.42 ms saving is just 0.257 microseconds per original arrival under this reference workload. [Trace-wide decisions](../results/kv/joint_finish/exposure.json)

The reference path made 7,305 verification calls to acquire an observation when a usable prior was missing. Their physical costs and their other possible benefits were not measured in this experiment. As a sensitivity calculation, if these calls existed solely to earn the measured 20.42 ms and the other calls were cost-neutral, the allowable additional cost would be only 2.80 microseconds per acquisition. If verification is already performed for another purpose, its incremental measurement cost is a different quantity. Both fitted policies shared the acquisition path in this comparison.

The controlled targets reuse held-out tool tracks from the previous recurrence study. Their current service measurements were new. All three controlled equal-wait disagreements were from `devsnd/tinytag`. History chose fresh throughout the 181-target panel. On the three disagreements it gained 2.72 ms, gained 0.02 ms, and lost 1.28 ms. Two worker identities changed. With equal queues the fallback worker for fresh execution is a deterministic tie-break. The gain disappeared when that repository was held out. On the four deliberately selected timing targets the mean was +0.36 ms per target; resampling the eight timing repeats within each target gave −0.06 to +0.81 ms. That interval only describes repeat-level timing noise for those four inputs. [Request-level timings](../results/kv/joint_finish/completion.json)

## Which inputs and waits favored history?

We varied worker 1's wait relative to worker 0 from −15 to +15 ms while holding the request, donors and cache state fixed. Across all eleven gaps, just **five natural arrivals from three repositories** ever changed action. There were four distinct incoming prompt hashes, with one prompt appearing twice under different worker states. Every action disagreement was priced. These are interventions: the traces do not imply that all incoming requests experience any one gap. [Complete gap grid](../results/kv/joint_finish/breakpoints.json)

| Natural example | Prior accepted | Metadata forecast | History forecast | H100 accepted | Effect of the choice |
|---|---:|---:|---:|---:|---|
| `NCAS-CMS/cfdm` | 10.0% | 27.7% | 16.5% | 9.7% | With equal waits, history chose fresh and saved 14.80 ms. Fresh won all eight timing repeats. In the original replay the donor worker had 134.22 ms more work waiting and both policies avoided it. |
| `Benardi/touvlo` | 19.0% | 28.5% | 22.7% | 29.3% | Reuse actually saved 12.10 ms of service. History predicted 2.67 ms and metadata predicted 8.43 ms. With a 4 ms longer donor queue, history abandoned a route that would still finish 8.10 ms earlier. |
| `Textualize/textual` | 24.8% | 25.9% | 23.6% | 24.0–24.2% | At a 4 ms wait disadvantage for worker 0, three appearances switched. Together history cost 1.04 ms. Individual savings crossed zero across the eight repeats. |

Percentages are fractions of the 4,096-token focal prompt. For the textual arrival with two usable donors the table shows the donor whose predicted saving could affect the choice. The other donor's verification was slower than fresh. With worker 1 ahead by 4 ms, aggregate history savings were +17.76 ms across the natural panel. Removing `cfdm` reversed the result to −1.04 ms. Using each donor's separately interleaved dense timing instead of the common per-request dense timing gave +18.38 ms for that intervention. Both time conventions gave +0.00 ms for history at the natural arrival waits. [Family attribution and accepted fractions](../results/kv/joint_finish/audit.json) · [Timing sensitivity](../results/kv/joint_finish/breakpoints.json)

## Hardware use and research decision

Four single-H100 Nano5 dev jobs used 146 allocated GPU-seconds in total. They measured 55 missing historical pairs and 15 target/donor service pairs. Each service pair ran eight balanced repetitions of four receiver implementations. All 15 verified routes and all 15 forced-fresh controls returned the same next token as optimized fresh. The two verifier implementations differed on 271 of 25,212 individual row flags. Next-token agreement does not establish continuation quality. No two-GPU run was submitted. [Receipts and checks](../results/kv/joint_finish/audit.json)

For the next independent test, select arrivals using information available before dispatch: a long eligible tool, a donor whose historical accepted fraction differs materially from the metadata estimate, and a wait gap near the two forecasts' break-even points. Keep the full arrival count and a random comparison sample. Then test whether the current request's preceding context resembles the prior's enough to tell a stable low-acceptance case like `cfdm` from a rebound like `touvlo`. Freeze the trust rule and sample selection before current-target GPU measurement. The result to beat is completion time against both metadata and always fresh across independent repositories. Today's natural waits supplied no worker changes, and one repository explained the conditional aggregate win. The live promotion criterion remains unmet.

The proposed context-trust test is complete. On 48 new repositories the gate reduced accepted-row forecast error. On the full eligible panel it reproduced all 1,363 original-wait routing decisions of unconditional history. [Independent context-trust experiment](KV_CONTEXT_TRUST.md)

## Reproduce the results locally

Run from the repository root with the existing project Python environment. These commands read saved hardware outputs and recompute the analysis.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_joint_finish_report price
"$py" -m analysis.kv_joint_finish_breakpoints
"$py" -m analysis.kv_joint_finish_audit
"$py" -m unittest discover -s tests
```

The primary collection and supplementary gap study have separate input manifests, action locks and one-time submission receipts. Source packets stay in private local working directories. [Engineering journal](KV_JOINT_FINISH_JOURNAL.md) · [Supplement protocol](../results/kv/joint_finish/wait-grid-protocol.md)
