# Should the router trust historical drift more when two questions look alike?

On 240 SQuAD test requests, explicitly allowing question similarity to change the weight of a donor’s historical failed-row fraction **cost 0.071 extra active rows per request**. The 95% article-bootstrap interval for savings was **−0.308 to +0.146**. The interaction changed 17 placements, winning four, tying eight and losing five. Comparing the latest historical fraction directly to the current fraction gave nearly identical errors for low- and high-similarity questions. The lexical feature did not earn a place in the routing policy on this evidence. [Frozen protocol](../results/kv/question_transfer/protocol.md) · [Full results](../results/kv/question_transfer/summary.json)

## What the question changes

Each SQuAD request asks about a shared passage. A donor’s historical verifier observation concerns a previous question. The current question is visible before dispatch, so we can compare its words to those in the previous question without running the target verifier. We decoded only the archive’s contiguous question spans, removed the role header when present and compared case-folded word sets with IDF-weighted Jaccard similarity. A word's weight increases when it appears in fewer training questions. All 1,920 question IDs used for the weights came from training. Five of 3,360 question spans were long enough for the archive's 32-token limit to cut off the header. For those spans we used the available suffix. [Feature extraction](../analysis/kv_question_transfer.py)

The historical failure fraction is the share of a donor's eligible rows where attention-weighted L1 value drift on its last completed verification exceeded the locked threshold. Question similarity and this fraction are distinct inputs. The base router predicts the difference between the current failed-row counts on the two donors. All arms keep the original metadata gate. On close decisions, the additive model includes both question similarity and the historical fraction. The interaction model adds one learned coefficient for this per-donor term:

```text
question similarity × (past failed fraction − training mean failed fraction)
```

Taking the A-minus-B difference makes the new term change sign when the two donors are exchanged. A positive or negative interaction coefficient lets the training data determine how similarity affects the weight on historical failures. This tests lexical resemblance. Semantic paraphrases can share very few words. The test archive contained zero incoming questions with a word set identical to either donor’s previous question.

## Routing results

All arms used the same 640 training requests from 64 articles; validation and test each contained 240 requests from 24 other articles. Training, validation and test articles were disjoint. The archived evaluation splits were previously analyzed in this project. The following differences are in active rows saved per request. Positive values favor the added feature. Intervals resample articles, keeping all of each article's requests together.

| Feature added and comparator | Validation | Test | Test 95% interval |
|---|---:|---:|---:|
| Historical fraction added to metadata | +0.204 | +0.133 | −0.067 to +0.396 |
| Question similarity added to metadata | +0.071 | +0.029 | −0.008 to +0.092 |
| Similarity added to metadata + historical fraction | −0.021 | −0.017 | −0.0625 to +0.0125 |
| **Similarity × historical fraction added to the additive model** | **+0.033** | **−0.071** | **−0.308 to +0.146** |
| Similarity × raw L1 added to similarity + raw L1 + metadata | +0.050 | −0.067 | −0.213 to +0.033 |

Among the 240 test requests, 127 met the metadata-close condition. Across the full test roster, the additive model averaged 69.596 recomputed matched rows and the interaction model averaged 69.667. These are verifier costs on the two measured placements. On the separate, already timed sample of one request per test article, both policies chose the same donor for all 24 requests. Their replayed time difference was therefore exactly zero. This timing subset cannot tell us how expensive the 17 changed placements on the larger roster would have been. [Locked fits and choices](../results/kv/question_transfer/lock.json)

## Was history itself more reliable on similar questions?

For each donor, compare its past failed fraction with its realized current failed fraction. For example, 0.13 absolute error means the old and new fractions differed by 13 percentage points. We froze similarity bands at the training terciles (0.0444 and 0.1264) and gave articles equal weight within each band.

| Test question similarity | Donor comparisons | Mean absolute error |
|---|---:|---:|
| Low | 162 | 13.11 percentage points |
| Middle | 156 | 14.24 percentage points |
| High | 162 | 13.04 percentage points |

Restricting to the 23 articles represented in both low and high bands, the paired low-minus-high difference was +0.012 percentage points (95% interval −3.09 to +3.22). The data do not justify a rule that history becomes more trustworthy merely because the questions share more words. Earlier experiments that deliberately replayed the *same question* concern a different input distribution. [Exact-question experiment](KV_QUESTION_OWNER.md)

## Journal and replay

The comparisons and endpoint were fixed in `1dd2564`. The freeze reads training target costs, historical observations for all splits and visible incoming questions. The metadata, weighted-history and raw-L1 controls reproduced all archived placements. Commit `e86b278` locked all 480 validation and test placements per arm before this experiment read the held-out target costs. Existing H100 data sufficed for this analysis. No SQuAD GPU replay was submitted.

From the repository root with the pinned Hengliao evidence checkout and tokenizer used in the earlier studies:

```bash
export OPENBLAS_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_question_transfer audit
"$py" -m analysis.kv_question_transfer evaluate
```

The audit reproduces every fitted coefficient and placement. The primary test contrast is −0.0708333 rows per request. [Service-time and row-prediction experiment](KV_SERVICE_CALIBRATION.md)
