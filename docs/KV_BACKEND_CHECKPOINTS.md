# CPU to H100 reproducibility by completed measurement batch

Both machines independently executed the five-block verifier. Each row includes all completed tasks in a fixed interleaved ordering of panels and history strata. Prior and target errors compare integer repair counts for identical inputs. Decisions are compared on the same task and priced using the H100 verifier counts and existing 1,024-token timing curve. A positive transfer cost means CPU-based choices were slower under this curve. A different repair count can still yield the same routing decision.

| Taipei time | Completed A / B | Prior MAE (rows) | Target MAE (rows) | Largest target error (rows) | Carry disagreements | Fitted history disagreements | Carry transfer cost (ms/request) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 03:50 | 4 / 0 | 1.000 | 1.375 | 4 | 0 | 1 | +0.0000 |
| 04:15 | 4 / 4 | 1.167 | 1.375 | 4 | 0 | 1 | +0.0000 |
| 04:39 | 8 / 4 | 1.056 | 1.333 | 4 | 0 | 1 | +0.0000 |
| 05:15 | 8 / 8 | 1.083 | 1.281 | 4 | 0 | 1 | +0.0000 |
| 05:48 | 12 / 8 | 1.033 | 1.375 | 4 | 0 | 1 | +0.0000 |
| 06:23 | 12 / 12 | 0.972 | 1.229 | 4 | 0 | 1 | +0.0000 |
| 07:08 | 16 / 12 | 1.000 | 1.143 | 4 | 0 | 1 | +0.0000 |
| 09:15 | 20 / 16 | 1.111 | 1.111 | 4 | 0 | 1 | +0.0000 |
| 09:50 | 20 / 20 | 1.067 | 1.075 | 4 | 0 | 1 | +0.0000 |
| 10:09 | 24 / 20 | 1.045 | 1.114 | 4 | 0 | 1 | +0.0000 |
| 10:49 | 24 / 24 | 1.028 | 1.083 | 4 | 0 | 1 | +0.0000 |
