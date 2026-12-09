# E3: client latency under load, labeled pilot (protocol)

Frozen before any E3 timing. Plan: [REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md), E3.
Code:
- [inputs](../analysis/rebuttal_e3_inputs.py)
- [jobs](../analysis/rebuttal_e3_jobs.py)
- [live runner](../harness/rebuttal_e3_live.py)

The course rules allow at most 2 GPUs and 6 minutes per job. This is therefore a **pilot**: paired
runs are shown and tail observations are counted. No p99 precision claim is made, and live
four- and eight-GPU tails are out of scope.

## System

- **Placement.** Two H100 replicas inside one Slurm job, with Qwen3-8B BF16 on each. There is no
  network listener.
- **Client and dispatcher.** The parent process is both the open-loop client and the dispatcher.
  It uses process queues and records intended release, actual send, dispatch, worker start and end,
  and receipt of the first token.
- **Workers.** Each worker runs one request at a time, FIFO, with the same batching limit (1) in
  every arm.
- **Executor.** The historical receiver modules (identical to the E1 stage) do the work:
  - ordinary prefill uses `forward`;
  - verified prefill uses `kv_scale_receiver.verified`;
  - the output length is the first token.
- **Exact-prefix cache.** None is kept. Question-first ContractNLI requests share at most one
  16-token block, so the prefix is 0 on both workers in every arm.
- **Donor bank.** Each worker has an LRU bank of 16 × 2,048-token span entries.
  - After an ordinary prefill of a span candidate, its span KV is stored.
  - A verified request refreshes the entry and becomes its `last` view.
  - Writes become visible to the dispatcher only when the worker reports them (completion-visible).
  - If an entry is evicted between dispatch and execution, the request runs ordinary prefill and is
    flagged.
- **Native placement.** Dynamo 1.6.0 SelectionService runs in process, with load tracked by
  reservations. Every arm calls `select` and then reserves its chosen worker, so Dynamo's load view
  is correct in every arm. No KV events are published, because there is no prefix cache.

## Arms

No arm sees the current request's verifier or service outcome. g_w is the frozen text model's
predicted verification saving for the donor on w, precomputed for every (origin, last, target)
triple. With prefix 0 on both workers, the ordinary gap is 0.

1. **local**: the Dynamo worker, verifying there if it holds a donor with g > 0.
2. **joint**: the submitted rule, `kv_joint_finish.choose(0, g, native)`, plus the frozen
   similarity tie rule.
3. **qjoint**: argmin over eligible actions of Q_w + O(n) − g_w·verify. Ties go to ordinary, then
   to the native worker.
4. **qord**: argmin over workers of Q_w + O(n), with ties to native, then local's mode rule on that
   worker.

Definitions used by arms 3 and 4:
- Q_w is the predicted outstanding work on w. It is reserved at dispatch and removed when the first
  token is received. For the running request, the time it has already run is subtracted.
- O(n) = a + b·n + c·n² with nonnegative coefficients (NNLS). It is fitted on serial ordinary
  calibration times from disjoint contracts.

Arms 3 and 4 receive identical queue estimates, so 3 vs 4 isolates donor visibility at matched queue
accounting. 2 vs 1 is the submitted policy, and 3 vs 2 is the queue extension.

## Traffic

- **Measured stream:** all 1,037 SCROLLS ContractNLI validation requests (61 contracts),
  question-first. The order is a seeded permutation and arrivals are Poisson. Within a seed, all
  arms get the same permutation and arrival offsets.
- **Calibration:** the 61 training contracts with the lowest
  `fingerprint("rebuttal-v1/e3-calibration", contract)`. These are disjoint from validation.
- **Every block starts from the same state:** empty donor banks and no Dynamo reservations, after
  one model load and warm requests (the calibration job warms separately).

## Jobs (each ≤ 6 minutes, 2 H100s, ask before every submit)

| Job | Content | Cap |
|---|---|---:|
| C | 90 + 90 serial ordinary requests (service model), then two Local saturation runs of 420 requests (capacity = completions / span) | 10 SU |
| M1–M4 | 90% of Local capacity, 1,037 requests per block, one seed per job, four arms in a 4 × 4 Latin-square order (complete four-order counterbalancing across M1–M4) | 4 × 10 SU |
| M5 | 50% and 75%, 300 requests per block, one seed, four arms each (Latin rows 1 and 3) | 10 SU |

If a block's estimated time does not fit the job budget, it is skipped and recorded as skipped. Its
outcome is never imputed.

## Endpoints

**Primary.** Client TTFT (receipt of the first token minus intended release) at 90%: p99 per
block, compared within seed. Contrasts are 2 vs 1, 3 vs 2 and 3 vs 4.

**Also reported:**
- p50, p95 and mean TTFT;
- queue wait (worker start − send) and service (end − start);
- router overhead (Dynamo select, decision);
- release lateness (send − intended);
- per-worker load and the occupancy share;
- verified fraction, evicted-before-run count and completed fraction (unfinished requests are kept
  and counted).

Intervals are run-paired across the four seeds. The number of observations above the 99th
percentile is stated, about 10 per block. The pilot cannot establish p99 differences smaller than
the between-seed spread.

## Deviations

1. **Calibration job 523498 (0.5 SU, 18 s): FAILED, CUDA OOM on the first ordinary prefill.**
   - Cause: the worker loop ran without `torch.inference_mode`, which the E1 receiver applies to
     `card_work`.
   - Fix: the loop now runs under `torch.inference_mode` and is otherwise unchanged. No timing was
     produced, so no design value changed.
   - Confirmed in that run: Dynamo loaded on nano5, and the workers ran on distinct GPUs.
2. **Calibration job 523506 (1.694 SU, 61 s): completed.**
   - Serial ordinary: medians of 72.4 and 75.3 ms. Local capacity: 24.0 and 23.9 rps, mean 23.95.
   - **Warm-up deviation.** The first request on each worker carried CUDA warm-up (about 220 ms
     extra). The first verified request did as well (171 and 150 ms, against about 75–79 ms at
     steady state).
     - The fit therefore drops the first serial request per worker: n = 178, RMSE 4.4 ms instead of
       24 ms.
     - The capacity runs keep these two requests, which understates capacity by about 2%. Nominal
       loads are therefore slightly conservative.
   - **Missing warm requests.** The runner did not perform the warm requests this protocol
     promised. The measurement jobs now run an untimed warm-up on one calibration contract before
     the first block, through the measured code path: two ordinary prefills of different lengths,
     one span origin, and three verified targets. The banks are then cleared.
   - **Verified service.** In this run it was only about 10–14 ms below O(n), against the
     frozen-predicted 14–20 ms (5 steady-state requests). In the capacity runs, all arrivals were at
     t = 0, so almost no donor was visible at decision time (verified share 1.2% and 0.2%).
3. **Extension, decided after M1–M5 and before any further timing.**
   - **What was added.** A second complete Latin square at 90% load: seeds 73106–73109, jobs M6–M9.
     Each job reuses M1–M4's design, runner, calibration and warm-up unchanged.
   - **Why.** To narrow the seed-paired intervals.
   - **How it is reported.** All eight 90% seeds are pooled. The four-seed result from M1–M4 is also
     reported as first observed, so the extension cannot hide it.
4. **Quality check, added after M1–M5 and before its own run** ([analysis](../analysis/rebuttal_e3_quality.py),
   [card](../harness/rebuttal_e3_quality.py)).
   - **Why.** The live runs compare only first tokens: about 83% agreement between verified and
     ordinary runs of the same request.
   - **What it measures.** ContractNLI A/B/C label accuracy for dense and verified execution, against
     the SCROLLS gold label, on every span-candidate request of the 32 contracts that have one:
     - in each contract, the origin is the request with the lowest
       `fingerprint("rebuttal-v1/e3-quality", id)`;
     - its 16 siblings are the targets (512 targets in total);
     - the executor, tau and span extraction are the same as in the live runs;
     - the label is read out with the frozen cue from `kv_contract_four_arm`.
   - **What it reports.** Paired accuracy (McNemar exact), plus label and first-token agreement with
     Clopper-Pearson intervals. It does not change any E3 timing result.
