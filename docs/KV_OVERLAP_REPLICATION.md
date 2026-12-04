# Independent replication of frozen routing on new questions

## Result

The large fresh-context gain did not replicate. Adding historical L1 to the metadata router saved **0.69 active layer-five rows per new request** on the 32 new articles, versus **5.69** on the original 16. Against uniform random routing, the same L1 router **cost 0.73 extra rows** on the replication; it saved 1.97 in the original cohort. Both replication intervals include zero. The two cohorts are reported separately.

| Copied tokens before passage | Prompts in replication | Original L1 savings over metadata | Replication L1 savings over metadata (95% interval) | Original L1 savings over random | Replication L1 savings over random (95% interval) |
|---|---:|---:|---:|---:|---:|
| 0/40 | 32 | +5.69 | +0.69 (−0.44 to +1.91) | +1.97 | −0.73 (−2.38 to +0.75) |
| 20/40 | 64 | +2.94 | +0.28 (−1.03 to +1.63) | +1.59 | −0.09 (−1.09 to +0.86) |
| 40/40 | 64 | +2.50 | +0.28 (0.00 to +0.66) | +2.61 | +0.69 (−0.27 to +1.69) |

Each value is a mean per request, weighting articles equally. Positive savings mean the L1 router left fewer rows active. The shared passage is cached on both workers even at 0/40. Random uses the exact average of the two measured worker costs.

### What changed on fresh context?

| Fresh-context measure | Original 16 articles | Independent 32 articles |
|---|---:|---:|
| Average absolute cost gap between workers | 12.56 | 6.59 |
| Average metadata cost | 134.63 | 127.69 |
| Average L1 router cost | 128.94 | 127.00 |
| Average random cost | 130.91 | 126.27 |
| Requests where L1 changed the worker | 7/16 | 12/32 |
| Changed choices with fewer / equal / more active rows | 6 / 0 / 1 | 6 / 1 / 5 |
| Total rows saved by favorable switches / added by unfavorable switches | 101 / 10 | 38 / 16 |

The second cohort had smaller worker cost differences, and L1's switches helped almost as often as they hurt. Together those observations account for the smaller mean. They leave open which pre-dispatch signal could reliably distinguish the useful switches.

Removing any one article left the fresh-context mean savings over metadata between **+0.35 and +0.97**. The two largest gains, *Transistor* (+11) and *Spanish language in the United States* (+9), contributed 20 of 22 net rows. Removing both as a descriptive check leaves +0.07 rows per request. Against random, removing any single article left the L1 router between **0.27 and 0.94 rows more expensive**. These deletion ranges describe the observed sample; the bootstrap intervals in the first table describe uncertainty across articles.

### Does overlap explain the benefit?

The full-minus-fresh change in L1 savings over metadata was −0.41 rows (paired 95% interval −1.64 to +0.72). The worker gap fell by 1.28 rows (−3.92 to +1.00). At full overlap the two routers chose different workers on only 4 of 64 prompts, producing three wins and one cost tie. This experiment gives little support for a strong dependence on overlap or for a consistent improvement over random.

### Next research decision

Treat L1 as a candidate for selective routing. Before spending GPU time, use the saved choices to study the cases where L1 changed the worker. Check whether the difference between the workers' historical drift or the metadata router's confidence, both available at dispatch, distinguishes the favorable switches from the costly ones. Any rule chosen using these results needs evaluation on untouched articles. These experiments measure layer-five row counts. Serving latency and answer quality remain open.

## Experimental record

1. Fixed the primary comparisons before scoring. On new questions with a fresh leading context, how much does adding historical L1 save over metadata? Does the resulting router also beat a uniformly random worker choice? The previous 16-article estimates were +5.69 and +1.97 active layer-five rows per request. Two articles accounted for 70 of the 91 net rows saved over metadata.
2. Selected the next 32 eligible articles in the pinned SQuAD draw (81–112). All passed the cross-cohort checks for source spans, shared passages and question IDs. Verified that the preceding 16 episodes reproduce their archived digest. Use the original frozen fits, threshold and CPU probe. Average both context owners within each article before comparing overlaps.
3. Pinned five new-question prompts per article, one fresh, two at 20/40 and two at 40/40 tokens copied nearest the passage. Each worker caches the same passage. The uniform random baseline averages the two measured worker costs. The leave-one-out analysis removes one evaluation article at a time and recomputes the mean with the fitted routers fixed.
4. Reproduced the preceding discovery report and its 480 archived choices with the shared evaluation code. All 41 KV tests passed. Locked the replication's 320 choices at commit `2b4384a` before any target scores were measured.
5. Completed five targets per article on the local CPU, measuring both workers for each. Independently reconstructed all 320 costs from the raw score arrays, checked the two baseline comparisons at every overlap and reproduced all 192 single-article deletions. Per-request costs and article-level results are in `results/kv/overlap_replication/report.json`.

## Reproduction

From the checkout root with the local inputs from the frozen-overlap study, run the following stages in order. The freeze stage requires fresh experiment output. The audit and report stages can be replayed separately. Scores resume per article.

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
W=../kv-overlap-replication-work
"$PY" -m analysis.kv_overlap_replication_inputs
"$PY" -m analysis.kv_e1_probe prepare ../kv-e1-inputs "$W/episodes.jsonl" "$W/paired"
"$PY" -m analysis.kv_frozen_overlap freeze --replication
"$PY" -m analysis.kv_frozen_overlap audit --replication
"$PY" -m analysis.kv_frozen_overlap reveal --replication
"$PY" -m analysis.kv_overlap_replication_report
```
