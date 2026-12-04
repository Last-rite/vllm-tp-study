# When should a router trust the donor's previous verifier result?

**Similar preceding contexts predicted a more stable verifier result on new repositories. At the original modeled queue waits, using that similarity to decide when to trust history changed zero of 1,363 eligible routing decisions compared with always using history.** This study measured accepted rows and individual execution alternatives on H100. The queue waits come from the fixed two-worker trace replay. [Random comparison](../results/kv/context_trust/count-results.json) · [Complete original-wait comparison](../results/kv/context_trust/residual-results.json)

## The rule and the independent test

For each donor, take the final 512 tokens preceding the tool in the current and previous requests. Form the set of distinct ordered four-token sequences in each prefix. The similarity is the size of the intersection divided by the size of the union. The tool's own repeated tokens do not enter this calculation. With similarity at least 0.237443, use the history forecast. Below it, use metadata. Each worker still offers fresh execution, and the router selects the worker and execution mode with the earliest predicted finish. The two previously calibrated predictors and their common conversion from accepted rows to milliseconds were frozen. [Preregistered protocol](../results/kv/context_trust/protocol.md)

I selected the threshold on 995 old long-tool decision states from 41 repositories. A local cross-check chose the threshold afresh while withholding each repository, and kept one hash-selected state per incoming target. On these 264 development targets, the errors were 68.84 rows for metadata, 69.68 for uniform history and 57.87 for the gate. Shuffling the trust assignments within each repository raised the mean to 63.29 rows. This check motivated testing the rule on genuinely different families. [Development fit](../results/kv/context_trust/gate.json) · [Cross-validation and shuffled control](../results/kv/context_trust/development-cross-validation.json)

The new replay covered **162,444 arrivals** across 24 additional software-agent trace segments. It preserved the order of each eight-stream trace. We retained 4,096-token requests with a long eligible tool, no ordinary prefix alternative, and a completed local prior belonging to the actual donor generation. Origin, prior and current request had to belong to the same held-out repository. I excluded 577 training, reserve or previously evaluated repositories, checked source provenance and verified 2,420 prompt hashes across segments. This left **1,363 appearances from 81 repositories**. The primary accuracy sample drew 48 of those repositories by hash and one distinct donor state by hash within each. Its estimand gives each selected repository equal weight. [Sources](../results/kv/context_trust/sources.json) · [Split and chronology audit](../results/kv/context_trust/audit.json)

## What the H100 counts showed

| Forecast | Random panel, 48 repositories | Near a decision boundary, 4 repositories | Large prior/metadata discrepancy, 27 repositories |
|---|---:|---:|---:|
| Metadata alone | 71.12 | 318.15 | 183.37 |
| Always use the history forecast | 44.93 | 59.08 | 111.66 |
| Use history above the frozen similarity threshold | **39.37** | 59.08 | **93.13** |
| Directly reuse the previous accepted count | 68.27 | 4.50 | 152.11 |

Values are mean absolute errors in accepted rows. The two targeted panels are enriched and partly overlap with each other and the random sample. We froze their membership and predictions before measuring current counts. The four near-boundary cases all qualified for history, so they offer no comparison between conditional and uniform trust. [Count results and panel overlaps](../results/kv/context_trust/count-results.json)

On the random panel the gate improved on metadata by **31.75 rows** (paired repository-bootstrap 95% interval **15.29 to 50.15**). It improved on always-history by **5.56 rows** (interval **−4.91 to +19.49**). The latter estimate is too uncertain to establish an accuracy advantage over uniform history across repositories. The gate trusted 32 of 48 priors. In those 32 cases, the accepted count changed by **34.72 rows** on average in absolute value and the history predictor beat metadata by 47.63 rows. In the 16 lower-overlap cases, the accepted count changed by **135.38 rows** and history was worse than metadata by 16.69 rows. As an exploratory control, assigning trust independently of context at the same overall frequency would increase expected error by 14.29 rows (repository interval 4.85 to 24.74). These are associations on the sampled families. [Subgroups and uncertainty](../results/kv/context_trust/count-results.json)

## What changed for routing

| Comparison at the original modeled waits | Result |
|---|---|
| Gate against always-history | **Same worker and execution mode on all 1,363 appearances.** Additional saving from gating was exactly 0 ms on this reference path. |
| Gate against metadata | 1,286 pairwise comparisons identified, 77 unresolved under the primary cap. Of five identified action changes, one changed worker. Pricing all five gave **+24.46 ms total** for the gate. Uniform history chose the same five actions. |
| Gate against shortest-queue fresh | 13 known action changes in the primary panel, two physically priced for this comparison and eleven unpriced. A further 77 choices remained unresolved. The measured portion saved 23.50 ms. The full-trace saving is unknown. |

The five measured choices against metadata yielded +22.80 ms from two `wandera/1password-client` appearances, +3.39 ms from `andialbrecht/sqlparse`, and −1.73 ms net from two Azure authentication appearances. The total is cumulative across requests. The sole known worker change occurred at equal modeled waits, when fresh execution used the parity tie-break. With worker 1 artificially 4 ms behind worker 0, the measured gate-minus-metadata saving changed sign to −13.53 ms across the priced changes. Unresolved cases prevent treating either signed total as a whole-stream gain. [Per-arrival actions, pricing and alternate waits](../results/kv/context_trust/service-results.json)

The primary study capped acquisitions at 200 historical pairs. It resolved 1,350 of the 1,363 gate-versus-history comparisons. Some comparisons could be proved equal from the policy definition and bounds even without knowing which common action they took. A separately sealed descriptive follow-up measured all 13 remaining priors. Every action still agreed; no extra target timings were needed. This closes precisely the incremental gate question at the original waits. [Follow-up protocol](../results/kv/context_trust/residual-protocol.md) · [Resolved comparison](../results/kv/context_trust/residual-results.json)

## Costs and research decision

The primary jobs measured 200 historical pairs, 70 current pairs for the count endpoint, and nine physical donor alternatives for eight targets. They occupied one H100 at a time for **121 GPU-seconds**. The residual check used **15 more**, giving **136 allocated H100-seconds**. All nine verified routes and forced-fresh controls agreed with fresh on the next token. The two physical verifier implementations differed on 262 of 15,156 row flags. On the four pairs shared between the count and timing harnesses the largest difference in total accepted rows between the reference count and optimized receiver was three. Output comparison here covers a single next token. The cache reference path made 13,744 first-observation verification calls; the benefit and cost of acquiring history in production would have to be included in a deployment claim. [Hardware receipts and controls](../results/kv/context_trust/service-results.json) · [Cross-harness checks](../results/kv/context_trust/audit.json)

**The defensible result is that pre-tool context similarity identifies when the previous count transfers. A scheduling gain attributable to this gate remains unproven.** The next useful test is an input-only opportunity screen for low-similarity requests where history and metadata would choose different actions at the actual wait. The gate can add value over uniform history only if it rejects history where that choice matters. Retain a full traffic denominator, then physically price such decisions across independent repositories if they exist. The current workload supplies zero examples at its original waits. A live two-GPU comparison of these two policies on this panel would not answer the remaining question.

## Reproduce from saved measurements

Run these from the repository root with the existing project environment. They require no new Slurm jobs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_trust_results counts
"$py" -m analysis.kv_trust_results report
"$py" -m analysis.kv_trust_residual report
"$py" -m unittest discover -s tests
```

The audit and development cross-check can also be run locally with the private source packets. The journal records when each selection was frozen and which results prompted the residual check. [Engineering journal](KV_CONTEXT_TRUST_JOURNAL.md)

A subsequent study repeated the comparison on 48 new trace segments at three offered loads. It also measured the shared fresh decision directly on a prospective H100 panel. [Low-overlap routing and physical audit](KV_LOW_OVERLAP_OPPORTUNITY.md)
