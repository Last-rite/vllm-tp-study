# Executor results index (data freeze, T15)

Raw runs are in `results/kv/executor/` (`runs_*.csv` plus `.meta.json` with git, host, versions and arguments);
job logs are in `results/logs/nano5_K*`. The summaries here are rebuilt from the raw CSVs by
`bash scripts/kv_reproduce_e3.sh` (standard-library Python, no GPU); it prints `ok` per file when the
committed JSON is reproduced byte for byte. Run notes and reasons are in `results/logs/NOTES.md`.

Model Qwen3-8B BF16, one H100 per replica, batch 1, N42 SQuAD test split (about 630-token prompts,
24 families), probe = block 4, reuse from block 5. Executor: `harness/kv_executor.py` (HF modules, SDPA,
packed active rows, donor K/V assembled once). Baseline: the same packed code with every row fresh.

## Results to quote

| Claim | Job | File | Numbers |
|---|---|---|---|
| Correctness, forced masks (T9) | 513075 | `runs_ref-target-01_*_513075.csv` | A [2,7], B [1,2,5,7] on blocks 5-35; BF16 dense repeats identical |
| Sparse = full-shape (T10) | 513154 (fp32), 513156 (BF16 real prompt) | `runs_ref-*` | fp32 max gap 4.0e-5; BF16 within the all-fresh noise floor |
| E3 paired timing, verifier in the clock (T12) | 514570 | `summary_test_514570.json` | 1.56 ms (5.7%) faster than all-fresh, 90% of runs; null MAD 0.034 ms |
| Donor gap and choice | 514570 | same | abs(A-B) 0.40 ms distinct vs 0.026 ms identical donors; split-half oracle +0.26 ms over random |
| Routing policies on our clock | 514570 + `n42_lock_test_decisions.json` | same, `policies` | history vs metadata -0.019 ms (95% family CI -0.048 to +0.003); oracle +0.082 ms (0.045 to 0.123) |
| Physical swap (T13) | 514831 | `summary_swap_514831.json` | within-GPU A-B GPU0 vs GPU1 r = 0.990; vs single-GPU K4 r = 0.995; GPU1-GPU0 all-fresh +0.03 ms |
| Service curve | 514813 | `curve_514813.json` | about 20.5 us per active row; slow on every prompt: 513-520, 544, 576, 672, 704 |
| Padding to a multiple of 8 (negative) | 514826 | `summary_pad8_514826.json` | +0.14 ms slower; gate +0.15 ms; dropped |

## Superseded or invalid (kept for the record, do not quote)

| Job | Why |
|---|---|
| 513053, 513059, 513071, 513091 (K0) | stock LMCache route: torchvision mismatch, a harness bug, then the 5-D vs 4-D KV layout; route stopped (T7) |
| 513187 (K4) | first executor: cold repeat 0 and per-block assembly; sparse slower than baseline |
| 513554 (K4) | verifier outside the clock (precomputed HF mask); 2.05 ms is a "verifier excluded" number |
| 513672 (K4) | per-row host sync in the gated assembly (harness bug); fixed in 95cfd99 |
| 514589 (K5), GPU 1 rows | CUDA events recorded on cuda:0's stream; GPU 1 times are host enqueue. GPU 0 rows valid |
| K5 ledger entry 15:34 | cancelled before start; no GPU time |

## Limits of these results

- Batch 1, one request at a time, about 630-token prompts; no queueing, batching or decode.
- Our own HF-module executor, not vLLM or a fused kernel; the baseline is the same code with all rows fresh,
  not an optimized serving engine or exact-prefix caching.
- Blocks 0-4 always run on every row and attention reads all N keys, which caps the saving at these lengths.
- Answer quality: only first-token agreement here (0.94-0.97 with reuse, 0.99 all-fresh). Quality claims
  belong to E2.
- tau: the team's rule sets tau to the median positive verifier score on a workload's training split, so each
  workload has its own value. These runs use 1.0918e-3, the rule applied to the E1 CPU pilot (40 SQuAD articles,
  shorter prompts). The same rule on N42 H100 training data gives 5.3525e-4 (N42 routing lock, Ian's paired executor).
  At 1.09e-3 about 75% of matched N42 rows pass; at 5.35e-4 about half should, which a linear rows model puts at
  roughly 0.2-0.3 ms saving instead of 1.56 ms (estimate). The policy join mixes the two: choices frozen under
  5.35e-4, times measured under 1.09e-3. A K4 rerun at 5.35e-4 makes E3 consistent with the N42 lock.
- Ian's `kv_packed_prefill.py` times the same requests about 10 ms slower (eager attention, per-layer assembly,
  different clock) and agrees on the faster donor in 18 of 24 shared requests (hengliao, KV_ANALYSIS_2026-12-03).
