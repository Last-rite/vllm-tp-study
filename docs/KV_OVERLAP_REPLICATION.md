# Independent replication of frozen routing on new questions

## Experimental record

1. Fixed the primary comparisons before scoring. On new questions with a fresh leading context, how much does adding historical L1 save over metadata? Does the resulting router also beat a uniformly random worker choice? The previous 16-article estimates were +5.69 and +1.97 active layer-five rows per request. Two articles accounted for 70 of the 91 net rows saved over metadata.
2. Selected the next 32 eligible articles in the pinned SQuAD draw (81–112). All passed the cross-cohort checks for source spans, shared passages and question IDs. Verified that the preceding 16 episodes reproduce their archived digest. Use the original frozen fits, threshold and CPU probe. Average both context owners within each article before comparing overlaps.
3. Pinned five new-question prompts per article, one fresh, two at 20/40 and two at 40/40 tokens copied nearest the passage. Each worker caches the same passage. The uniform random baseline averages the two measured worker costs. The leave-one-out analysis removes one evaluation article at a time and recomputes the mean with the fitted routers fixed.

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
