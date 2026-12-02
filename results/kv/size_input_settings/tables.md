# Input-setting results

Positive savings mean fewer active rows with metadata + L1 than with exact metadata alone. All fits use the same 16 evaluation articles. Intervals use paired resampling by article.

## Fresh, fully recurring and extended contexts

| Context | Question | Gain, train 8 | Gain, train 16 | Gain, train 32 [95% interval] | Metadata rows, train 32 | L1 rows, train 32 | Metadata headroom, train 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Fresh | new | -0.31 | +1.00 | -0.12 [-1.50, +1.50] | 123.31 | 123.44 | 0.81 |
| Fresh | repeat | -1.12 | 0.00 | 0.00 [0.00, 0.00] | 126.81 | 126.81 | 1.31 |
| Fully recurring | new | +1.69 | +0.94 | +1.00 [-0.62, +2.94] | 124.19 | 123.19 | 2.25 |
| Fully recurring | repeat | +2.88 | 0.00 | 0.00 [0.00, 0.00] | 128.94 | 128.94 | 3.88 |
| Extended fresh | new | -0.19 | +1.12 | +1.00 [-0.19, +2.50] | 248.75 | 247.75 | 2.62 |
| Extended fresh | repeat | -0.62 | 0.00 | 0.00 [0.00, 0.00] | 253.31 | 253.31 | 2.19 |

## What improved when training grew from 8 to 32 articles?

Each entry compares the two training sizes on exactly the same test inputs. Positive values mean fewer active rows at size 32. The last column measures how much adding L1 gained or lost as training grew.

| Context | Question | Metadata improvement | Metadata + L1 improvement | Change in incremental L1 gain [95% interval] |
|---|---|---:|---:|---:|
| Fresh | new | +1.12 | +1.31 | +0.19 [-1.12, +1.44] |
| Fresh | repeat | 0.00 | +1.12 | +1.12 [-1.12, +3.25] |
| Fully recurring | new | +1.81 | +1.12 | -0.69 [-3.38, +1.75] |
| Fully recurring | repeat | 0.00 | -2.88 | -2.88 [-5.50, -0.62] |
| Extended fresh | new | +0.44 | +1.62 | +1.19 [-0.12, +3.25] |
| Extended fresh | repeat | 0.00 | +0.62 | +0.62 [-2.25, +3.56] |
| Five-dose mixture | new | +0.75 | +0.80 | +0.05 [-1.38, +1.34] |
| Five-dose mixture | repeat | 0.00 | -0.65 | -0.65 [-2.92, +1.29] |

## Extent and position of overlap

Near copies the last tokens before the fixed delimiter. Far copies the first tokens of the 40-token context. At zero and 40 copied tokens the two placements produce one identical prompt. Gains at each fit size average the two placements equally.

| Question | Copied tokens | Train 8 | Train 16 | Train 32 [95% interval] | Near, train 32 | Far, train 32 | Near minus far, train 32 [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| new | 0 | -0.31 | +1.00 | -0.12 [-1.50, +1.50] | -0.12 | -0.12 | 0.00 [0.00, 0.00] |
| new | 10 | -0.09 | +0.59 | +0.56 [-0.62, +1.94] | +0.62 | +0.50 | +0.12 [-1.62, +1.69] |
| new | 20 | +0.78 | +1.59 | +0.91 [+0.34, +1.53] | +2.00 | -0.19 | +2.19 [-0.56, +6.38] |
| new | 30 | +0.56 | +0.84 | +0.53 [-0.31, +1.47] | +1.88 | -0.81 | +2.69 [+0.38, +5.81] |
| new | 40 | +1.69 | +0.94 | +1.00 [-0.62, +2.94] | +1.00 | +1.00 | 0.00 [0.00, 0.00] |
| repeat | 0 | -1.12 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| repeat | 10 | +0.47 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| repeat | 20 | +0.56 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| repeat | 30 | +0.47 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| repeat | 40 | +2.88 | 0.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |

## Paired changes in L1 savings

| Comparison | Train 8 | Train 16 | Train 32 [95% interval] |
|---|---:|---:|---:|
| Full minus fresh, new question | +2.00 | -0.06 | +1.12 [-1.19, +3.38] |
| Full minus fresh, repeated question | +4.00 | 0.00 | 0.00 [0.00, 0.00] |
| Extended minus fresh, new question | +0.12 | +0.12 | +1.12 [-0.88, +3.75] |
| Extended minus fresh, repeated question | +0.50 | 0.00 | 0.00 [0.00, 0.00] |
| Repeated minus new question, equal dose mixture | +0.12 | -0.99 | -0.58 [-1.49, +0.29] |
| Repeated minus new question, fresh context | -0.81 | -1.00 | +0.12 [-1.50, +1.50] |
| Repeated minus new question, full recurrence | +1.19 | -0.94 | -1.00 [-2.94, +0.62] |
| Repeated minus new question, extended context | -0.44 | -1.12 | -1.00 [-2.50, +0.19] |
| Full-minus-fresh change for repeated question minus that for new question | +2.00 | +0.06 | -1.12 [-3.38, +1.19] |

## What changed when only the question changed?

A gate flip is one donor row switching between reusable and active. A strict reversal means A was cheaper under one question and B cheaper under the other. The best-donor comparison is within a question, so the total number of question tokens cancels.

| Copied tokens / condition | Changed donor rows | Gate flip rate | Strict reversals | To/from tied cost | Distinct prompt pairs |
|---|---:|---:|---:|---:|---:|
| 0 | 434 / 4420 | 9.8% | 1 | 3 | 16 |
| 10 | 832 / 8840 | 9.4% | 3 | 4 | 32 |
| 20 | 844 / 8840 | 9.5% | 1 | 4 | 32 |
| 30 | 834 / 8840 | 9.4% | 3 | 3 | 32 |
| 40 | 435 / 4420 | 9.8% | 2 | 1 | 16 |
| extended | 478 / 4420 | 10.8% | 3 | 1 | 16 |
