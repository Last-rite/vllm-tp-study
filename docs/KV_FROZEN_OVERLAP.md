# Does more context overlap make verifier history more useful?

## Findings on the 16 unseen articles

On new questions, the frozen router with historical L1 saved **5.69 active layer-five rows per request** over the metadata-only router with a fresh context, **2.94** with half the context copied, and **2.50** with the full context copied. The full-minus-fresh change was **−3.19 rows**, with a paired 95% article-bootstrap interval from **−7.25 to +0.25**. The observed benefit was largest with fresh context. The sign of the full-versus-fresh difference remains uncertain.

| Context copied before the shared passage, new questions | Prompts | Gap between the two workers | Metadata cost | Metadata + L1 cost | Rows saved by L1 (95% interval) |
|---|---:|---:|---:|---:|---:|
| 0/40 tokens | 16 | 12.56 | 134.63 | 128.94 | +5.69 (+0.38 to +12.38) |
| 20/40 tokens nearest the passage | 32 | 9.31 | 131.47 | 128.53 | +2.94 (−0.25 to +6.91) |
| 40/40 tokens | 32 | 10.28 | 130.50 | 128.00 | +2.50 (0.00 to +5.63) |

The second primary comparison asked whether overlap creates a larger opportunity to save work by choosing the right worker. The average gap at full overlap was **2.28 rows smaller** than at zero (paired interval **−4.91 to +0.09**). In the secondary half-versus-fresh comparison the gap fell by 3.25 (−5.34 to −1.41) and L1 savings fell by 2.75 (−6.19 to −0.06). All three levels were measured on the same articles, with both workers independently scored on every target.

### Why the L1 advantage changed

From fresh to fully copied context, metadata's cost fell by 4.13 rows and the L1 router's cost fell by 0.94. Relative to the cheaper measured worker for each request, metadata's excess cost fell from 10.00 to 5.03 rows, and the L1 router's fell from 4.31 to 2.53. More overlap coincided with better decisions by **both** routers on these new questions. Metadata improved more, leaving less additional work for L1 to save.

Relative to a uniformly random choice of worker, the L1 router captured 31%, 34%, and 51% of the possible improvement at 0, 20, and 40 tokens. Those fractions have wide intervals. At zero overlap it saved 1.97 rows over random, while metadata cost 3.72 more than random. The +5.69 gain is specifically relative to the fitted metadata baseline. Two articles, *Affirmative action in the United States* and *Estonia*, accounted for 70 of the 91 net rows saved in that condition. Across the 16 articles, six improved, one worsened and nine tied.

### Repeated questions

| Context and question origin | Prompts | Gap between workers | Rows saved by L1 over metadata (95% interval) |
|---|---:|---:|---:|
| Fresh context, earlier question from either worker | 32 | 12.09 | +3.91 (−0.41 to +10.34) |
| Half context, question from same worker | 32 | 10.31 | +4.34 (+0.56 to +9.94) |
| Half context, question from opposite worker | 32 | 9.66 | +1.13 (−0.25 to +3.69) |
| Full context, question from opposite worker | 32 | 9.91 | +1.78 (−1.47 to +5.28) |
| Full context, same-worker question, exact prior prompt | 32 | 10.69 | +1.19 (0.00 to +3.56) |

The same-worker advantage observed at half overlap motivates replication. The exact-replay gain came entirely from one article; fifteen tied. Each worker's cached donor comes from an earlier passage request. Replaying the worker's verifier prompt checks that the verifier measurement reproduces, and can still leave active rows relative to that donor. All 32 replay controls reproduced the historical worker's scores exactly.

### Research implication

The working hypothesis is that historical drift can rescue costly metadata decisions even with a fresh leading context. This run also identifies concentration risk. Replicate the three new-question conditions with these frozen routers on more unseen articles. Predeclare both random and metadata baselines and report per-article gains and the result with each individual article left out. This can distinguish a repeatable gain from a handful of unusually expensive decisions before moving to GPU latency measurements.

## Study design and journal

1. Pinned the two new-only 16-article fits from the preceding question-owner experiment at commit c75941c. The earlier 20/40 experiment found a repeat-training effect of only +0.125 active rows per repeat and an incremental L1 gain of +1.172 under new-only training. The new study tests whether context overlap changes the available worker cost gap or the amount the frozen L1 router saves over its metadata-only counterpart.
2. Drew articles 65–80 from the pinned SQuAD ordering. Checked the 80 articles for duplicate context spans, passages and question IDs and confirmed the earlier training and evaluation families. Recorded the holdout identities, prompt-manifest digest and fit digest in the split before scoring.
3. Pinned the primary contrast to new questions at 40 versus 0 copied context tokens. The 20-token condition, previous questions from either worker and 32 complete replays serve as secondary analyses. Zero overlap means a fresh leading context; the passage stays cached. Each article supplies 15 distinct prompts. The three fresh prompts have no context owner and are evaluated once each.
4. Launch the unchanged Qwen3-8B CPU probe to prepare two donor caches and historical measurements per article. After preparation the pipeline freezes 480 worker choices, independently replays them, and measures both donors on each unique target. For each of the 32 full historical replays it also checks the corresponding worker's scores against the recorded historical scores.
5. Committed the frozen choices at `ba9ffa7`. Completed the 240 targets, recomputed all 480 active-row counts from the raw arrays and independently reproduced all eight condition means. All 40 KV tests passed. No cluster allocation was used.

## Reproduction

Use the local assets and Python environment described in the preceding question-owner experiment. From the repository root, run one stage at a time. Intermediate score files are checkpointed by article. The report contains the raw worker costs, per-article means, bootstrap intervals, captured fractions and paired contrasts.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
W=../kv-frozen-overlap-work
"$PY" -m analysis.kv_frozen_overlap_inputs
"$PY" -m analysis.kv_e1_probe prepare ../kv-e1-inputs "$W/episodes.jsonl" "$W/paired"
"$PY" -m analysis.kv_frozen_overlap freeze
"$PY" -m analysis.kv_frozen_overlap audit
"$PY" -m analysis.kv_frozen_overlap reveal
"$PY" -m analysis.kv_frozen_overlap_report
```
