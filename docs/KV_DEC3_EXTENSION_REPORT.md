# What verifier feedback changes in two-worker KV routing

Research extension, December 3, 08:00–11:00 Taipei. The timestamped [engineering journal](KV_DEC3_EXTENSION_JOURNAL.md) records when decisions were frozen and when outcomes became available. The earlier five-hour window has its own [sealed handoff](KV_OVERNIGHT_HANDOFF.md).

## What the finished two-H100 run establishes

The live pilot executed 384 full-model forwards on two H100s with different device UUIDs. On each of three paired arrival schedules, a count-based scheduler gave its tie to either signed metadata or the historical row-score model. History saved 0.29, 0.43 and 0.18 ms of mean service, respectively. Client p95 **increased** by 57.54, 107.69 and 39.97 ms. Different requests contributed to each arm’s tail. A FIFO replay using the actual chosen routes and the same independent per-family service time on both workers still reproduced penalties of 44.00, 107.56 and 38.03 ms. Request-size variation and placement order can dominate a few tenths of a millisecond of local compute. These are three schedules on 17 fixed articles. [Measured results](../results/kv/overnight_residency/live-pilot-0-summary.json) · [Timing decomposition](../results/kv/overnight_residency/live-tail-attribution.json)

## Which input differences actually reverse the preferred worker?

| Intervention | Measured effect at the strict threshold | What a router could exploit |
|---|---|---|
| Switch the subject *before* a shared passage, with 128 identical intervening tokens | The cheaper donor reversed in 23/24 families. History saved 21.29 rows against geometry when the topic continued and cost 25.42 when it switched. | Full-prefix lexical similarity matched the oracle on both conditions. Topic continuity can make history look strong against a baseline with limited input information. [Topic results](../results/kv/overnight_residency/topic-continuity-results.json) |
| Change only the final question in a single-passage request | On 45 independently measured articles the historical policy switched 18 times. The cheaper worker actually reversed five times, with no reversal of at least five rows on both sides. | Even a perfect question-aware chooser recovered only 0.089 rows per request over the best fixed worker for that article. Values on the reused rows were exactly invariant. [Question experiment](../results/kv/overnight_residency/question-hardware-results.json) |
| Ask about the other passage in a two-passage request | Across 24 pairs the queried passage needed 4.49 more repairs on average across the two workers. The cheaper worker reversed twice. | Absolute work responds to the question. The two workers often shift together. The oracle gain from changing the worker per question was 0.063 rows. [Two-passage attribution](../results/kv/overnight_residency/multi-qa-routing-adaptation.json) |
| Reorder a fixed bag of retrieval blocks with fresh excerpts over a 12-request stream | On 20 heldout families a learner using only feedback from its own previous choices saved 0.17 rows/request against order-aware metadata on persistent streams. The article interval was −0.34 to +0.72. | Historical correction changed 70/200 scored choices in that condition. Frequent changes alone did not identify the cheaper donor. [Order and feedback experiment](../results/kv/overnight_residency/retrieval-order-results.json) |

## Accuracy, placement and exposure use different denominators

On 48 real two-passage questions, strict historical routing produced mean token F1 of 0.6606, versus 0.6613 for dense inference, and reproduced 42 complete dense answer sequences. Its one-sided article-bootstrap lower difference was −0.986 percentage points, narrowly within the prespecified −1-point margin. It still incurred **8.42 additional repair rows per question** versus signed geometry. At the looser threshold history saved 0.46 rows but its lower bound was −5.15 F1 points. Two questions are clustered within each of 24 independent article pairs. [Quality and complete H100 receipts](../results/kv/overnight_residency/multi-qa-h100-results.json)

On 23 two-passage requests actually reachable in the 25%-load cache/queue simulation, context-only metadata averaged 464.91 repair rows and context plus prior failure averaged 466.26. One consequential override cost 31 rows. These were new sessions and 46 new support article titles. Forty-three of the 46 component IDs had appeared in earlier trace studies. The test estimates new text and combinations under known trace components. [Roster](../results/kv/overnight_residency/online-context-cohort.json) · [Results](../results/kv/overnight_residency/online-context-results.json)

At 70% load the fixed reference path contained **32 qualifying single-passage opportunities out of 34,987 arrivals**. All were physically labeled. History and full-context metadata made identical strict-threshold choices. A chooser with complete foreknowledge could save 56 more rows than full-context metadata over the entire original path, or **0.00160 rows per arrival** under this guard. At 25% load, 128 of 285 opportunities were hash sampled. One override saved 13 rows, an estimated 0.00083 rows per arrival. At 95% load there were four opportunities. These are counterfactual repair counts using public text substitutions in the released request geometries. [Coverage and sampling](../results/kv/overnight_residency/trace-census-cohort.json) · [Numerical comparison](../results/kv/overnight_residency/trace-census-results.json)

The two medium- and high-load policy replays each began with empty caches, published only completed observations and followed their own routes. Across every arrival, adding history produced the *same physical worker, resident origin and subsequent feedback* as full-context metadata in both regimes. Their paths differed from the original geometry reference, exposing 31 and five eligible requests, respectively. This establishes equality for these deterministic policies and two modeled load settings. [Complete path records](../results/kv/overnight_residency/path-main2-replay.json)

## How to interpret a better count prediction

For a worker pair, let the two donor count prediction errors be eA and eB. Their shared error is (eA+eB)/2, and the signed decision-gap error is eA−eB. An exact identity gives

~~~text
(|eA| + |eB|) / 2 = max( |(eA + eB)/2|, |eA − eB|/2 )
~~~

Removing a shared 20-row bias can substantially improve per-donor accuracy while leaving the selected worker unchanged. The per-request cost of a wrong placement equals the actual gap between workers. It is zero at a tie, even when a model's numerical predictions differ substantially. An end-to-end claim additionally depends on how often a consequential choice occurs and how it changes subsequent queues and cache contents.

## When a small override changes downstream cache contents

At 25% modeled load, both 34,987-arrival paths were fully reconstructed. The first worker disagreement occurred at ordinal 13,071. Over the full trace 4,604 worker assignments and 8,944 resident source/history records differed. History gained 15,584 ordinary prefix tokens while losing 36,193 total candidate rows. Only one of the 110 shared eligible requests with identical sources had a different placement, saving eight repair rows on it. Most effects occurred on subsequent requests whose cache state had changed. The modeled service schedule is fixed by request weight and observed arrival time. These findings establish a cache-state effect. Accepted rows and actual latency have separate endpoints. [Complete protected paths and target measurements](../results/kv/overnight_residency/on-policy-results.json)

When the two caches exposed *different* passages, 25 close-coverage cases at medium load provided a direct test of the common-error explanation. History reduced per-worker accepted-count MAE from 97.48 to 94.95, and signed worker-gap MAE rose from 44.22 to 45.42. All placements matched the full-context scheduler. Both beat raw available-row count by 12.24 accepted rows per opportunity. [Results for all imbalance groups](../results/kv/overnight_residency/asymmetric-cache-results.json)

## Real long software-agent tools on heldout repositories

A 12,288-trajectory screen produced 313,560 arrival events. For 4,096-token recent contexts, broad tool-output admission and 64K tokens per replica, prior feedback on two distinct eligible donors existed at 5,204 round-robin arrivals (1.66%) and 1,154 prefix-affinity arrivals (0.37%). The model comparison uses one representative per independent repository and tool-output hash, so it estimates the mean across eligible repositories. It does not weight repositories by production traffic.

| Strict router | Mean repair rows on 146 heldout repositories |
|---|---:|
| Best of both workers, in hindsight | 669.26 |
| Full-context metadata | 670.12 |
| Full-context metadata plus latest failed fraction | 674.88 |
| Signed geometry | 676.01 |
| Per-row L1 | 678.96 |
| Per-row MSE | 680.02 |
| Carry forward the last failed fraction | 681.36 |

Training used 79 separate repositories. The history augmentation cost 4.75 additional rows on average (95% repository interval 0.64–9.85). Even with at least 1,024 eligible rows, it cost 6.12 more than full-context metadata while saving 6.70 against signed geometry. The full-context comparator leaves little room for an accuracy-only router on these inputs. [Screen and analysis definitions](../results/kv/overnight_residency/long-agent-protocol.md) · [Hardware outcomes and subgroup comparisons](../results/kv/overnight_residency/long-agent-results.json)

A probability sample priced the light-load path change using actual H100 verifier scores on 378 new source–target pairs and 988 already measured pairs. Direct estimation gave −7.51 accepted rows per arrival (95% sampling interval −16.21 to +1.19). Subtracting frozen predictions learned on the 988 separate known pairs before sampling, then adding back their known population totals, gave −1.99 (−6.43 to +2.45). Both signs remain compatible with these first data. Full eager versus chunked eager differed on 27 of 8,928 strict row flags in a short-input concordance test. The two-long-input repeat at another chunk size changed two of 691 flags. [Sampling estimates and implementation controls](../results/kv/overnight_residency/whole-path-accepted-rows.json)

## A setting where history works, and what explains the gain

In 40 controlled article families, both origins had identical length, recent suffix overlap, word counts in every 512-token quarter and the original model's entire metadata vector. Their retrieval block order differed, and an initial marker prevented ordinary exact-prefix hits. For a fair worker-label comparison, a balanced tie has expected cost halfway between the two workers. At a 128-token bridge, the last verifier count saved **32.03 rows** (29.54–34.48) when the order persisted and cost **32.03** when it switched. At 512 bridge tokens the magnitudes were **34.93** (32.39–37.49). The break-even persistence is 50% against the balanced tie for these constructed mixtures. Per-position token agreement, 32-token-window cosine and bigram cosine each selected the cheaper origin on every strict case. History captured persistence, while order-sensitive features let the scheduler see changes at dispatch. These controlled effects do not estimate how frequently order persists in a natural trace. [Original and label-balanced comparisons](../results/kv/overnight_residency/coarse-order-results.json)

On the 146 natural long-tool repositories, using history only in the closest quarter of predicted costs changed average cost by +0.055 extra rows per request. The paired savings interval was −0.85 to +0.88. In the most separated quarter the strong scheduler had zero oracle regret and unconditional history cost 17.42 more. A different policy saved **CPU decision time** on the same heldout sample. Signed geometry could safely choose directly in 25/146 cases in this sample after its development-only threshold was frozen. The average native decision took 687 µs versus 834 µs with full-context comparisons. Its history-augmented cheap-exit counterpart selected no exits under the same calibration rule. All timing variants reproduced their respective Python decisions in 28,032 timed calls. [Cost-gap strata](../results/kv/overnight_residency/tool-input-settings-primary.json) · [Quality](../results/kv/overnight_residency/selective-primary-quality.json) · [CPU measurement](../results/kv/overnight_residency/selective-primary-native-timing.json)

## Target-paired verification resolves the light-load coverage difference

A larger evaluation sampled **4,096 of 8,563 affected target prompts**, with both worker comparisons sharing the same target forward. It measured 15,065 signed source–target–passage pairs. Across all 34,987 original arrivals, history yielded **1.14 fewer accepted rows per arrival** (95% finite-population sampling interval 0.76–1.52 fewer) using the frozen model-assisted estimator. The direct estimator gave 2.77 fewer (1.07–4.47 fewer). These results use the strict H100 verifier on the reconstructed RAG text. Dense controls matched on all 8,272 rows and long controls differed on 17 of 8,564. The result measures effective reusable coverage under the fixed simulation schedule. It establishes neither the size nor the direction of a live latency effect for this arrival stream. [Sampling design](../results/kv/overnight_residency/paired-path-census-design.json) · [Estimates and strata](../results/kv/overnight_residency/paired-path-effective-coverage.json)

![Cumulative differences in worker assignments, resident sources and cache coverage at light load](figures/kv-dec3-light-load-path.png)

![Mean repair regret on the long natural software-agent repository holdout](figures/kv-dec3-natural-donor-regret.png)

## Does more accurate prediction improve the worker choice?

On the 146 natural-tool repositories, a donor-level regression with full-context metadata averaged 55.95 rows of absolute count error. Adding the previous failed fraction reduced it to 42.19 rows, a paired improvement of 13.76 (4.54–22.69). Even its numerical error predicting the difference between workers improved, from 54.40 to 48.90. Yet routing by these predictions raised regret from 1.13 to 6.81 repair rows per request. A cost forecast may move closer to the actual gap while crossing zero in the wrong direction on an expensive request. Directly carrying forward the last fraction achieved 52.43 rows of count MAE and 12.10 rows of placement regret. [Absolute, shared and difference errors](../results/kv/overnight_residency/natural-count-primary.json)

On four complete original software-tool segments, the strong router and its history augmentation were run with separate evolving caches. The H100 evaluator measured every distinct recurring donor–target pair. Of 31,141 arrivals at eight-stream interleaving, only 11 exposed both complete histories under the equal-prefix, new-repository guard. Four worker assignments changed, with a total gain of 74 accepted rows, or **0.00238 per arrival**. The corresponding one-stream and 32-stream effects were −0.00902 and −0.00032. These are actual verifier masks and simulated cache state; the input trajectories supply no cross-session timestamps. [Full case accounting](../results/kv/overnight_residency/natural-tool-causal-paths.json)
