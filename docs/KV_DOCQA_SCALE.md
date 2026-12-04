# Four routing policies on short search and document-support requests

## Findings from 6,267 requests

On 4,219 support turns, the 512-token history rule reversed 82 marginal decisions to verify. It saved time on all 82 in the complete H100 timing run, averaging 3.80 ms per changed turn and 0.074 ms per incoming turn. Joint placement itself cost more than this saving. The full policy averaged 48.85 ms versus 48.64 ms for Dynamo with fixed eligible verification and 48.46 ms for Dynamo with worker-local mode selection. On 2,048 one-shot Bing queries, all four policies selected the same path. [Timing and coverage](../results/kv/docqa_scale/results.json)

The observed routing advantage has a simpler explanation than a calibrated estimate of the failure rate. Once the text-only decision was marginal, using ordinary prefill whenever *any* qualified previous observation existed reproduced every C action on this data. Adding the actual fraction did improve predictions on held-out guides. The routing measurements cannot distinguish it from this one-bit rule. [Presence-only ablation](../results/kv/docqa_scale/presence-ablation.json)

![Paired service changes and verifier prediction error on the support data.](figures/kv-docqa-scale.png)

Service error bars show finite-frame sampling uncertainty. Positive values mean faster prefill for the added policy component.

## Protocol before GPU measurements

Freeze two separate workload frames. Use every user turn in the released Doc2Dial test split with its designated full government guide and actual preceding utterances. The study models a document-open support application. Each new prompt ends with the guide and the model's native assistant cue. A guide is identified by dialogue metadata available before the answer. Omit turn annotations, reference spans and the current answer. Interleave eight sessions in deterministic hash order, one user turn per round. As a short production-query control, take 2,048 hash-selected unique MS MARCO v1.1 test query IDs with a nonempty first supplied passage. Preserve release order and use only that passage. Keep human-authored elicited conversations and actual Bing query text separate. Neither dataset supplies production arrival timestamps. [Doc2Dial release](https://doc2dial.github.io/data.html) · [MS MARCO](https://microsoft.github.io/msmarco/)

Compare A* (official Dynamo router with fixed eligible verification), A+ (same placement with worker-local text mode selection), B (joint text-based placement and mode) and C (B with the frozen verifier-history veto and donor tie-break). All four receive the same two idle worker snapshots, ordinary exact-prefix prefill, model, cache capacity and verifier. Reuse the coding-agent coefficients and margin. The primary configuration retains its 2,048-token donor span. Run a secondary short-span transfer with 512 tokens. Both spend 32,768 tokens per worker on donor slots and separately 32,768 on exact prefixes. Membership requires a complete span inside supplied evidence plus room for 32 anchor tokens. Keep all shorter requests in the denominator.

Construct the cache chronology using least-request placement with hash-broken ties, updating on completion before the next dispatch. Carry only earlier observations from the same resident worker, donor generation and span. Use actual H100 verifier observations for feedback. Commit the choice and sample manifest before timing policy service. This matched-state comparison measures immediate prefill service on a controlled replay, excluding future changes in queue lengths and cache contents induced by each policy.

For device timing stratify by dataset, span and the three adjacent-arm action-disagreement flags. Take at most 96 hash-selected requests per stratum with any disagreement and 80 per full-agreement stratum. Use identical timings for identical actions within a request. Swap logical worker/card assignments, alternate run order, discard warmup and retain two measured rounds per card. Weight stratum means by the number of requests they represent. Compute a finite-population sampling interval for each effect. An exhaustive stratum introduces zero sampling variance. Report both the number of GPU observations and the full decision denominator. The interval excludes hardware repeat variability and uncertainty about production traffic.

Test the history signal separately using naturally observed sequential verifications. On each eligible pair, predict the current failed-row fraction with (i) the preceding measured fraction for that resident donor and (ii) the running mean of earlier observed fractions for this workload and span, excluding the current observation. Report paired absolute errors, distinct guides and conversations, and disagreement coverage for C versus B. On the timing panel audit selected approximate paths against ordinary at the same prefix split and record next-token agreement. The budget for all new Slurm jobs combined is 20 SU.

## Before receiving verifier outcomes

Doc2Dial has 4,219 user turns, 661 conversations and 273 guides. Prompt lengths range from 232 to 4,063 tokens with a median of 1,012. At 2,048 tokens 202 snapshots have two historical donors. At 512 tokens 1,653 do. The short Bing control has 2,048 queries with distinct first-passage hashes, a median of 149 tokens and a maximum of 301. All 6,267 actual selections from the upstream CPU router are sealed. The support corpus has 4,199 unique token sequences across 4,219 arrivals; keep repeated arrivals.

Before viewing labels, add two diagnostics. First, time ordinary prefill on the same worker whenever a selected path verifies, and compare first-token choices across the four paths. Second, test whether history predicts rejected rows beyond the existing text and prefix features. Use five document-disjoint hash folds, chronological fifths of the Doc2Dial replay, and only strictly earlier training windows from other folds. Use the same standardized ridge model, fixed alpha 10 and clipped fraction prediction, adding just the prior failed fraction in the history model. Report only test rows where both models have at least 30 training observations. This secondary fit does not change any of the four routing policies. A document-first CPU layout control will quantify how often conventional prefix caching already covers the evidence.

## Prompt placement control

With the guide first, ordinary prefix caching covered the complete donor span in 244 of 277 geometrically eligible turns at 2,048 and 2,741 of 3,125 at 512. There were zero distinct-context interior donors in either case. With the conversation first, the full span was already prefix-covered on zero turns. A worker held an eligible interior donor on 262 of 277 eligible turns at 2,048 and 2,736 of 2,991 at 512. The slight difference between the eligible denominators at 512 comes from the 32-token end-anchor requirement and token boundaries after reordering. Each layout used the same dialogues, session interleaving, worker assignments and token capacities. Timing below concerns the conversation-first layout. [Layout counts](../results/kv/docqa_scale/layout.json)

The test uses Qwen3-8B in BF16 and the actual NVIDIA Dynamo 1.6.0 CPU selection binary with two registered logical workers. GPU verification and ordinary prefill run in the shared project worker. No remote model service is needed. The depth of these runs is the incoming prefill, with a separate check of the first generated token. Router overhead, decoding to a completed answer, p95 client latency and policy-dependent cache evolution are outside the timing endpoint.

## Timing allocation locked before service

Historical measurement used 304 seconds on two H100s (8.44 SU). The initial maximum sample would require 1,932 distinct timed actions per card before warmups and repetitions. To fit the remaining 11.56 SU, retain every B-versus-C disagreement and cap each other decision stratum at 40 requests using the original hash ranking. This fixes the final sampling weights before any focal timing. The 512-token run has 82 history disagreements. The 2,048-token run has none. Keep same-split ordinary timing, physical-card swaps and all predeclared timing repetitions. [Final sampled requests](../results/kv/docqa_scale/execution.json)

## Answer check, specified before focal timings

If the two timing phases leave enough credit for a two-minute dual-H100 allocation, run a paired answer check on a hash sample of the 82 history disagreements. Choose 48 requests for a three-minute reservation or 24 for a two-minute one, from the same fixed sample order. Use the same physical card for B and C within each request, greedy decoding, and a 64-token limit. Record exact token agreement, EOS completion, and token-overlap F1 against the actual next agent utterance where one exists. Fit no model and send no reference answer to the device. This diagnostic checks observable output changes. A human support task can have multiple correct replies.

## What a historical observation predicted before timing

In the chronological held-out-guide test, 512-token donors supplied 1,666 predictions on 179 guides. Text and prefix features alone missed by 25.39 rows on average. Adding the same resident donor's preceding failed fraction lowered that to 12.76 rows. Carrying the preceding fraction forward without text missed by 24.62 rows. At 2,048, there were 145 predictions across 13 guides, with errors of 90.80, 67.76 and 169.37 rows respectively. These fits predict rejected rows; none controlled routing. The service transfer retains the old coding-agent cost coefficients. All 82 decisions changed by the deployed history policy were verification vetoes, covering 34 guides. The fixed router had no positive text ties on either span setting. Report history routing effects over all requests as well as over the vetoes, with descriptive prompt-length ranges below 512, 512–1,023, 1,024–2,047 and 2,048 or more tokens. [Frozen decisions](../results/kv/docqa_scale/decisions.json) · [Held-out-guide predictions](../results/kv/docqa_scale/prediction.json)

## Reproduction

Run these commands from the repository root. The local experiment environment includes the checkpoint tokenizer, pinned upstream Dynamo wheel, and original dataset files. The first two lines below identify the inputs by SHA-256. The Nano5 stages use the existing offline model/environment and a fresh Slurm job directory. Download the data only on the local machine. The released Doc2Dial archive is available from the authors' site and the MS MARCO v1.1 test parquet is pinned to Microsoft revision `a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a`. [Doc2Dial archive](https://doc2dial.github.io/file/doc2dial_v1.0.1.zip) · [MS MARCO test file](https://huggingface.co/datasets/microsoft/ms_marco/blob/a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a/v1.1/test-00000-of-00001.parquet)

```text
94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23  doc2dial.zip
28721adaa7767035faa26c647052db537ecc0675ccd85c6d3a559a157bb14f82  msmarco.parquet
```

To recheck the evidence locally, use the saved selection draws, per-job receipts and controlled measurements. Only the prediction recheck requires privately staged tokenized prompts, which the preparation command can regenerate. The report, plot and audit read the committed evidence.

```bash
export PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_docqa_inputs prepare
"$py" -m analysis.kv_docqa_inputs layout
"$py" -m analysis.kv_docqa_prediction
"$py" -m analysis.kv_docqa_report
"$py" -m analysis.kv_docqa_plot
"$py" -m analysis.kv_docqa_audit
"$py" -m analysis.kv_docqa_mechanism
"$py" -m analysis.kv_docqa_replication
```

To trace a dispatch, find its source, dialogue, turn and index in `frame.json`. Each worker has an origin index and a previous verification index for each candidate span length. Follow the previous index into `past-raw.json` to find the actual number of rejected rows. The pre-dispatch assertion enforces origin < previous < current on that worker. Look up the four selected actions for the same (index, span) in `decisions.json`. Codes 0 and 2 select ordinary prefill on workers 0 and 1. Codes 1 and 3 select verified reuse on workers 0 and 1. The timing sample deliberately overrepresents disagreements. Population means must use the stratum counts in `execution.json`. [Dispatch code](../analysis/kv_docqa_policy.py) · [Device receiver](../harness/kv_docqa_device.py) · [Weighted analysis](../analysis/kv_docqa_report.py)

## Four-arm results

The CPU recorded all 50,136 arm decisions (6,267 arrivals × two span sizes × four arms). The H100s collected all 2,726 eligible neutral verifier observations. Of these, 2,466 were used as past observations on later snapshots. All 172 sampled forced-fresh prior controls passed. The complete focal service panel contains 402 request/span pairs (399 different arrivals), with two measured rounds on its completed card. Identical selected actions share their timing. All 82 history disagreements are measured exhaustively. Dispatch and cache warmup time are excluded. [Frame and leakage audit](../results/kv/docqa_scale/audit.json) · [Complete-card service evidence](../results/kv/docqa_scale/service-raw.json)

| Workload and span | Arrivals | GPU-timed pairs | A* fixed eligible verification | A+ local mode | B joint worker and mode | C joint plus history |
|---|---:|---:|---:|---:|---:|---:|
| Doc2Dial, 2,048 | 4,219 | 80 | 42.981 ms | 42.981 ms | 43.023 ms | 43.023 ms |
| Doc2Dial, 512 | 4,219 | 242 | 48.640 ms | 48.457 ms | 48.923 ms | 48.849 ms |
| MS MARCO, 2,048 | 2,048 | 40 | 23.425 ms | 23.425 ms | 23.425 ms | 23.425 ms |
| MS MARCO, 512 | 2,048 | 40 | 23.375 ms | 23.375 ms | 23.375 ms | 23.375 ms |

Each row uses its own sample and inclusion weights. At 512, joint selection B changed A+'s action on 1,189 turns and cost an estimated 0.466 ms per arrival (95% finite-frame sampling interval 0.321–0.612 ms cost). Adding history to B recovered 0.074 ms. C still cost 0.210 ms more than A* on average (0.065–0.355 ms cost). For 2,048, B changed 133 actions compared with A+, adding 0.042 ms on average; C changed zero. The Bing pilot has identical logical actions for both window sizes, and the two rows use different timing samples.

**Where history helped.** Its 82 vetoes affected 54 conversations and 34 guides. On 47 turns only execution mode changed. On 35 the move to ordinary prefill also changed the worker. Eighty vetoes occurred among the 1,736 turns with 512–1,023 prompt tokens. This group saved 3.83 ms per changed turn and 0.177 ms per arrival. The remaining two occurred among 1,731 turns with 1,024–2,047 tokens. They saved 2.38 ms per changed turn and 0.003 ms averaged over that length group. The other length groups had zero changes. The 95% bootstrap interval for savings over all 4,219 turns, resampling guides, was 0.036–0.124 ms per turn. It conditions on this rendering, chronology and hardware measurement.

**What made a veto fire.** Among 120 marginal decisions, all 82 with an available qualified history were vetoed and all 38 without one were retained. The median previous rejected fraction on the 82 vetoes was 97.56%. The neutral replay independently measured the current verifier path on 35 of them and found a 98.83% median rejection. A post-hoc availability-only policy reproduced C on 4,219/4,219 support turns at both window sizes, and on every Bing request. This is an exact comparison of dispatch actions. There is no measured incremental routing benefit from the numerical value over presence alone in this workload. [Signal audit](../results/kv/docqa_scale/mechanism.json) · [Simpler-policy replay](../results/kv/docqa_scale/presence-ablation.json)

**Quality.** B and C chose the same greedy first output token on 78 of their 82 changed routes. Across sampled verified paths, 321/337 at 512 and 58/80 at 2,048 agreed with ordinary prefill on the same worker's prefix split. These are route counts from a disagreement-enriched panel. The study provides no completed-answer quality or task-success rate.

## Cross-card check and allocation

The two-card timing job reached its six-minute limit. One card wrote a complete panel and the other, which was also checking forced-fresh equivalence, had no saved complete panel. The table uses the complete card, so the planned full worker/card crossover is incomplete. The 95% finite-frame intervals describe sampling error and exclude run-to-run or card variability. The 0.074 ms history contrast has no timing-panel sampling error on this particular frame because all disagreements were measured. Its guide bootstrap above describes across-guide variation.

A separate reservation repeated 20 cases on a different physical H100. It used a fresh hash to select 12 history disagreements and four placement disagreements at each span size, independently of timing. All 12 historical vetoes saved time on both cards. Their mean saving was 3.91 ms on the original card and 4.07 ms on the second card. The four 512-token placement changes cost 3.26 and 3.28 ms respectively. The four 2,048-token placement changes had means within 0.41 ms of zero and differed in sign across cards. All 32 forced-fresh cache and logit controls in the replication passed. The second job reached its wall limit after writing a complete result. The collector verified all 20 IDs, every selected action, both timed rounds, the input checksums and the distinct device UUID. [Independent device check and Slurm receipts](../results/kv/docqa_scale/replication.json)

| Job | GPUs | Slurm state | Elapsed | SU from Slurm elapsed |
|---|---:|---|---:|---:|
| 516092, historical verification | 2 | Completed | 304 s | 8.44 |
| 516102, primary timing | 2 | Timeout, one full card recovered | 360 s | 10.00 |
| 516106, independent device check | 1 | Timeout, full result recovered | 64 s | 0.89 |
| **Total** | | | | **19.33 / 20.00** |

The replication requested 60 seconds. Accounting recorded 64 seconds, so its measured cost exceeded the 0.84-SU reservation estimate by approximately 0.05 SU. The remaining 0.67 SU cannot cover a one-minute H100 allocation at the course rate. The optional answer-decode reservation required at least two minutes on two GPUs and was skipped.

For the paper, this workload supports a narrow claim about skipping low-value verification on marginal short requests. A presence-only rule deserves a baseline row in a new study. Keep worker placement fixed while comparing the text gate, the presence-only gate and numerical feedback. Select new guides or real sessions before measuring latency, and record how often weak and strong historical failure rates both occur among marginal decisions. That contrast would tell us whether the numerical value improves routing beyond a single flag.

The receiver now checkpoints each card after every 16 completed cases for future runs. The archived input checksums identify the receiver used for each reported allocation.

## Why the support turns and coding-agent rereads produced different routing results

The OpenHands study selected one real file-reread turn per issue. A repeated tool result could appear inside a long history, with later conversation or tool output following the matching text. Doc2Dial includes every user turn. Its prompt consists of the conversation through the new question, the full designated guide, and the assistant cue. In a continuing dialogue, ordinary prefix caching can reuse the opening conversation, while the repeated guide is a separate candidate for interior reuse. Matching the guide's tokens identifies a candidate. The verifier then measures which token positions can reuse their cached model state in the current context.

| Frame | Median prompt tokens | Eligible interior donor on either worker | Of those, donor already on Dynamo's choice | Median rows accepted on an observed B verification |
|---|---:|---:|---:|---:|
| OpenHands rereads, 2,048-token span | 8,138 | 25/36 (69.4%) | 24/25 | 1,983/2,048, all 25 selections |
| Doc2Dial, same 2,048-token span | 1,012 | 262/4,219 (6.2%) | 259/262 | 785/2,048, 134 observed selections |
| Doc2Dial, 512-token span | 1,012 | 2,736/4,219 (64.9%) | 2,689/2,736 | 46/512, 1,281 observed selections |

For Doc2Dial, the last column uses only turns where the neutral GPU replay happened to verify the worker and span B selected. It is descriptive of this subset. Across all 2,479 neutral 512-token verifications, the median was 35 accepted rows. Both workloads often had a donor on Dynamo's worker already. The difference is how much a change of worker could buy. On the coding frame, one switch acquired 1,995 usable rows in exchange for 32 fewer exact-prefix tokens and supplied 75% of the total gain. At 512 on Doc2Dial, B switched workers on 1,189 turns and gave up a strictly longer prefix 997 times. The median prefix given up across all switches was 32 tokens. Shortening the span provided many more text matches, but typically few accepted rows.

To quantify the trade, let O be measured ordinary prefill time on the worker a policy chose, T its measured service time, and G = O − T the verification saving on that worker. The saving of policy Y over X equals (O_X − O_Y) + (G_Y − G_X). The means below use the original sampling weights over all 4,219 support turns. Positive numbers are milliseconds saved per arrival.

| Contrast on Doc2Dial, 512 | Change due to worker choice with ordinary prefill | Change in verification saving on chosen worker | Net |
|---|---:|---:|---:|
| B over A+, changing placement while retaining the text estimator | −0.438 | −0.028 | −0.466 |
| C over B, adding history | +0.007 | +0.067 | +0.074 |
| C over A*, full policy against fixed eligible verification on Dynamo's worker | −0.431 | +0.221 | −0.210 |

The ordinary control measures the consequence of the worker choice at its actual prefix split. It does not estimate a fixed price per lost prefix token. The history rule helped on support by skipping low-value verification, but its decision changed only 82 times. In the coding frame, the rule never changed an action and the measured gain came entirely from placement. These results concern immediate prefill service under matched idle cache states. The coding cohort was selected for rereads and its issue-bootstrap interval included zero. Prompt length, layout, domain, and selection differ between the studies, so this comparison cannot establish which one caused the difference in verifier acceptance.

To reproduce the counts and timing decomposition from the repository root, run `python -m analysis.kv_docqa_pattern`. It reads only the existing decision records, verifier results, and population-weighted timing summaries. [Analysis](../analysis/kv_docqa_pattern.py) · [OpenHands issue-level results](KV_FOUR_ARM_SCALE.md)
