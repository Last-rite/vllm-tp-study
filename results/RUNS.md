# Run index (nano5, H100)

Each nano5 job writes one log in `results/logs/` and, if it measured anything, a CSV and
a `.meta.json` in `results/raw/`. Logs from 2026-11-27 on are named
`nano5_<step>_<experiment>_<time>_<jobid>.log`, and the step, job id, git commit and log
path are also recorded in the `.meta.json`. The table below labels the earlier runs,
whose log names carry only the time, job id and mode.

**Use in the paper:** only rows marked ✅ in the last column. `smoke` runs and failed jobs
are kept for the record (they document the setup problems in SETUP.md) and are not used.

| job id | step | experiment | log | raw output | status | paper |
|---|---|---|---|---|---|---|
| 497678 | N0 | info | nano5_20261124-230343_497678_info.log | – | fail: no torch on compute node | |
| 497980 | N0 | info | nano5_20261125-004250_497980_info.log | – | ok (2×H100, NV18, driver 550.127.08) | setup |
| 498233 | N1 | bench tp1 smoke | nano5_20261125-025804_498233_bench.log | – | fail: no torch (PATH) | |
| 498255 | N1 | bench tp1 smoke | nano5_20261125-030841_498255_bench.log | – | fail: compute-node Python 3.6 | |
| 498680 | N1 | bench tp1 smoke | nano5_20261125-093759_498680_bench.log | – | fail: FlashInfer sampler JIT (nvcc 12.4) | |
| 498704 | N1 | bench tp1 smoke | nano5_20261125-100032_498704_bench.log | h100_Qwen3-8B_tp1_smoke_20261125-100032 | ok (before comm-path fix) | |
| 498712 | N2 | bench tp2 smoke | nano5_20261125-100530_498712_bench.log | – | fail: FlashInfer all-reduce JIT | |
| 498776 | N2 | bench tp2 smoke | nano5_20261125-104737_498776_bench.log | – | fail: FlashInfer all-reduce JIT | |
| 498785 | N2 | bench tp2 smoke | nano5_20261125-105101_498785_bench.log | – | fail: AR+RMSNorm fusion JIT | |
| 498846 | N2 | bench tp2 smoke | nano5_20261125-113737_498846_bench.log | h100_Qwen3-8B_tp2_smoke_20261125-113737 | ok (CUSTOM→PYNCCL) | |
| 498868 | N3 | allreduce p2 (run 1) | nano5_20261125-114801_498868_allreduce.log | allreduce_h100_p2_20261125-114803 | ok | ✅ |
| 498869 | N4 | bench tp1 main (run 1) | nano5_20261125-114810_498869_bench.log | h100_Qwen3-8B_tp1_main_20261125-114810 | ok, 18 rows | ✅ |
| 498871 | N5 | bench tp2 main (run 1) | nano5_20261125-114926_498871_bench.log | h100_Qwen3-8B_tp2_main_20261125-114926 | ok, 18 rows | ✅ |
| 502575 | N3 | allreduce p2 (run 2) | nano5_20261126-181026_502575_allreduce.log | allreduce_h100_p2_20261126-181029 | ok | ✅ |
| 502576 | N6 | bench tp1 main (run 2) | nano5_20261126-181056_502576_bench.log | h100_Qwen3-8B_tp1_main_20261126-181056 | ok, 18 rows | ✅ |
| 502579 | N7 | bench tp2 main (run 2) | nano5_20261126-181226_502579_bench.log | h100_Qwen3-8B_tp2_main_20261126-181226 | ok, 18 rows | ✅ |

Job 502576 is the second run of step N4 and job 502579 the second run of step N5, so
they are listed as N6 and N7 (the cross-job repeat runs). Steps N6 and N7 are done.

GPU time so far: 18.3 GPU-min of actual run time, summed from the log timestamps. The
worst-case ledger (`logs/su_ledger.csv`, which counts each job's time limit) gives 130
GPU-min. The budget is about 480 GPU-min.

## Later runs (11/26–11/30)

| step | what | status | paper |
|---|---|---|---|
| N8–N10, N9b | ablations (NCCL, no CUDA graphs) | ok | ✅ |
| N11, N12 | Nsight Systems profiles | ok; nsys 2023.4 lost many kernel names at TP=2 | custom all-reduce kernel only |
| N13, N14 | `--request-metrics` phase split | ok | setup text |
| N15–N18 (11/29) | host-memory (SHM) and network (IB) paths; first N15/N17 used NET instead of SHM → `results/raw/invalid/` | ok after fix | ✅ |
| N19–N21 | all-reduce timed inside a CUDA graph | ok | ✅ |
| N21 ×2 (11/30) | repeat of network graph microbenchmark | ok | ✅ (median of 3 runs) |
| N21 ×2, N8, N17, N18 (11/30 11:33) and control N5, N8 (11/30 11:59) | repeats | **degraded node**: GPU at 79 °C idle, SW thermal slowdown, load avg ≈ 16; up to 2–3× slower at B ≥ 16, also on the default path → `results/raw/degraded/` | excluded (B=1 matched within 1.5 %) |
| N18, N21 (11/30 16:44 – 12/01 01:40, several) | retries | ABORT by the node guard (load > 8, rule later dropped) or not scheduled | – |
| N21 ×2, N18 ×2 (12/01 01:44–01:56, hgpn02/hgpn03) | network path on nodes without throttling | ok; GPUs 27–42 °C, no slowdown reason. (The `WARNING` lines in these logs are vLLM's harmless OMP_NUM_THREADS notice.) | ✅ |

> Sections below marked "account u4781754" (11/29-12/01) use the step ids of `scripts/nano5/steps_u4781754.sh`, which differ from `steps.sh` for N13 and later.

## 2026-11-29 runs (account u4781754): context length and pipeline parallelism

Same environment as above (vLLM 0.32.0+cu129, torch 2.13.0+cu129, Qwen3-8B BF16), installed per SETUP N3
on a second account. Harness additions: `--pp`, `--max-num-seqs`, `--req-stats` (vLLM per-request
timestamps: `tpot_steady_s` = decode time per token of the requests whose prefill finished last, so it
excludes prefill noise), and per-row GPU state (`gpu_sm_mhz_w_c_throttle` = SM MHz / W / °C / NVML
throttle mask). From N16d on, every row records GPU state; job logs from N21 (2nd run) record it at start too.

**Hardware problems found:** one GPU on **hgpn01** thermal-throttles (86–90 °C, NVML reason 0x20,
SM clock down to 345 MHz; already 51–62 °C idle at job start). One GPU on **hgpn05** reports
"GPU requires reset". Runs that landed on them are marked invalid below.

| job id | step | experiment | raw output (h100_Qwen3-8B_…) | node | status | paper |
|---|---|---|---|---|---|---|
| 508015 | N13 | tp1 smoke (env check) | tp1_smoke_20261129-150858 | hgpn01 | ok; within 2.5% of N4/N6 | setup |
| 508017 | N14 | pp2 smoke, 1 batch | tp1pp2_pp2smoke_20261129-151058 | hgpn01 | ok (no GPU-state log): PP=2 ≈ TP=1 with one batch (bubble) | ✅ (bubble) |
| 508018 | N15 | tp1 ctx2k (no req-stats) | tp1_ctx2k_20261129-151234 | hgpn01 | ok | |
| 508021 | N16 | tp2 ctx2k (no req-stats) | tp2_ctx2k_20261129-151353 | hgpn01 | invalid: progressive slowdown, likely the hot GPU | |
| 508024 | N15 | tp1 ctx2k | tp1_ctx2k_20261129-151745 | hgpn01 | ok; req-stats adds no overhead | ✅ |
| 508025 | N16 | tp2 ctx2k | tp2_ctx2k_20261129-151845 | hgpn01 | invalid: progressive slowdown, likely the hot GPU | |
| 508044 | N16d | tp2 ctx2k B=32 ×6 | tp2_ctx2kdiag_20261129-152104 | hgpn01 | ok; both GPUs 1980 MHz, stable | ✅ |
| 508047 | N17 | tp1 ctx8k | tp1_ctx8k_20261129-152236 | hgpn01 | ok | ✅ |
| 508054 | N18 | tp2 ctx8k | tp2_ctx8k_20261129-152453 | hgpn18 | ok | ✅ |
| 508062 | N19 | tp1 ctx16k | tp1_ctx16k_20261129-152716 | hgpn01 | ok; B=32 SKIP (528k KV tokens > 393k) | ✅ |
| 508064 | N20 | tp2 ctx16k | tp2_ctx16k_20261129-152859 | hgpn01 | ok with caveat: one GPU at 1590 MHz (no throttle flag) | ✅ (caveat) |
| 508067 | N21 | pp2, 2 micro-batches | tp1pp2_pp2mb_20261129-153357 | hgpn01 | invalid: hot GPU | |
| 508070 | N22 | tp1 B=128 | tp1_b128_20261129-153544 | hgpn01 | invalid: hot GPU | |
| 508071 | N23 | tp2 B=128 | tp2_b128_20261129-153717 | hgpn01 | invalid: hot GPU | |
| 508073 | N21 | pp2, 2 micro-batches | tp1pp2_pp2mb_20261129-153923 | hgpn01 | invalid: hot GPU (SLURM_EXCLUDE env var was ignored) | |
| 508075 | N22 | tp1 B=128 | tp1_b128_20261129-154321 | hgpn01 | ok (healthy GPU, power-capped 0x4) | ✅ |
| 508076 | N23 | tp2 B=128 | tp2_b128_20261129-154412 | hgpn01 | invalid: hot GPU | |
| 508079 | N21 | pp2, 2 micro-batches | – | hgpn05 | failed: GPU requires reset | |
| 508081 | N23 | tp2 B=128 | – | hgpn05 | failed: GPU requires reset | |

| 508122 | N21 | pp2, max_num_seqs=32 | tp1pp2_pp2mb_20261129-162118 | hgpn21 | ok (exclude=hgpn01,hgpn05; one GPU at 1590 MHz, no throttle flag). NOTE: max_num_seqs caps *running* requests, so this is PP=2 with 32 concurrent requests, not two micro-batches in flight | ✅ (PP, 32 running) |
| 508125 | N23 | tp2 B=128 | tp2_b128_20261129-162318 | hgpn21 | ok (one GPU at 1590 MHz, no throttle flag) | ✅ |

| 508473 | N24 | KV transfer benchmark (KV-replication stage 1) | kvxfer_h100_20261129-213304 | hgpn19 | ok; p2p_access=True, correctness_ok=True; GPUs on different NUMA nodes | ✅ |
| 508572 | N16 | tp2 ctx2k (re-run, exclude=hgpn01,hgpn05) | tp2_ctx2k_20261129-213329 | hgpn19 | ok; both GPUs 1980 MHz; replaces the two degraded N16 runs | ✅ |

| 508712 | N20 | tp2 ctx16k (re-run, exclude=hgpn01,hgpn05) | tp2_ctx16k_20261129-233330 | hgpn21 | ok; landed on hgpn21 again (one GPU at 1590 MHz, no throttle flag). Within 1–3% of 508064 | ✅ (confirms 508064) |
| 508713 | N23 | tp2 B=128 (re-run, also exclude=hgpn21) | tp2_b128_20261129-233630 | hgpn19 | ok; both GPUs 1980 MHz. Steady decode 6.53 ms vs 6.68 ms in 508125 (−2.2%); replaces 508125 | ✅ |
| 508714 | N21 | pp2, max_num_seqs=32 (re-run, also exclude=hgpn21) | tp1pp2_pp2mb_20261129-233800 | hgpn19 | ok; both GPUs 1980 MHz. Steady decode (B=64/128) 7.50/7.54 ms vs 7.63/7.64 ms in 508122 (−1.5%); replaces 508122 | ✅ |

A GPU at 1590 MHz (no throttle flag; on hgpn21 and hgpn01) costs only 1–3% in decode, which is memory-bound.

GPU time on 2026-11-29: 68.2 GPU-min from `sacct` (all jobs since 11/27 04:00, when NCHC reported 172.8 GPU-min left), about 14 of it lost to the faulty GPUs. About 104.6 GPU-min left.

## 2026-12-01 overnight runs (account u4781754): proposals P1-P3 and model size

All on healthy GPUs (excluded hgpn01, hgpn05; all job-start states idle and 25-41 C; bench rows
1965-1980 MHz). Report: `reports/2026-12-01_overnight_results.tex`.

| job id | step | experiment | raw output | node | status |
|---|---|---|---|---|---|
| 510171 | N25 | P1 TP=2 prefix cache, pilot (6 D, Zipf 1.0, 512 req) | pcache_h100_p1tp2_20261201-023339 | hgpn03 | ok; pilot only (no zipf column), superseded by 510201 |
| 510177 | N26 | P1 two TP=1 copies, random + affinity routing | pcache_h100_p1dp_20261201-024957_r0/_r1 | hgpn17 | ok |
| 510179 | N27 | P2/P3 5-layer probe, Qwen3-8B, 2,000 HotpotQA requests | kvprobe_h100_qwen3-8b.npz/.json | hgpn03 | ok; 705,802 pairs |
| 510191 | N28 | P2/P3 answer quality, 90 requests | kvqual_h100_qwen3-8b_a | hgpn02 | ok |
| 510194 | N29 | P2/P3 answer quality, next 243 requests | kvqual_h100_qwen3-8b_b | hgpn17 | ok (stopped at time budget) |
| 510201 | N25 | P1 TP=2 prefix cache, full sweep | pcache_h100_p1tp2_20261201-025511 | hgpn02 | ok |
| 510205 | N32 | Qwen3-4B TP=1 main | h100_Qwen3-4B_tp1_main_20261201-025620 | hgpn17 | ok, 18 rows |
| 510206 | N34 | quality controls (gate vs random vs inverse vs all-layer reuse), 285 requests | kvqualctl_h100_qwen3-8b | hgpn02 | ok (time budget) |
| 510207 | N33 | Qwen3-4B TP=2 main | h100_Qwen3-4B_tp2_main_20261201-025820 | hgpn17 | ok, 18 rows |
| 510209 | N30 | Qwen3-1.7B TP=1 main | h100_Qwen3-1.7B_tp1_main_20261201-030020 | hgpn02 | ok, 18 rows |
| 510211 | N31 | Qwen3-1.7B TP=2 main | h100_Qwen3-1.7B_tp2_main_20261201-030150 | hgpn17 | ok, 18 rows |

Qwen3-1.7B/4B raw files are in `results/raw/modelsize/` (kept out of `analysis/model.py`, which pools every main CSV in results/raw as 8B).
KV capacity at gpu_memory_utilization 0.90: 1.7B 624,208 (TP=1) / 1,288,144 (TP=2); 4B 450,543 / 965,424;
8B 393,088 / 908,128 tokens.
Inputs not in results/: trace `data_ext/kvtrace_hotpot_2000.json` (also on nano5 in ~/vtp-store/data),
built from HotpotQA distractor dev (`data_ext/hotpot_dev_distractor.parquet`).
| 510218 | N36 | P1 two copies, Qwen3-1.7B | pcache_h100_p1dp_17b_20261201-030510_r0/_r1 | hgpn17 | ok |
| 510219 | N35 | P1 TP=2, Qwen3-1.7B | pcache_h100_p1tp2_17b_20261201-030625 | hgpn19 | ok |
| 510220 | N37 | P2/P3 probe, workload B (8 distractors, Zipf 0.8, 1,276-token prompts) | kvprobe_h100_qwen3-8b_b.npz/.json | hgpn17 | ok; 1,141,001 pairs |
| 510231 | N38 | P1 serving mode (Poisson arrivals), 8B TP=2 | pserve_h100_p1srv_tp2_20261201-031846 | hgpn17 | ok |
| 510253 | N39 | P1 serving mode, 8B two copies | pserve_h100_p1srv_dp_20261201-032148_r0/_r1 | hgpn02 | ok |
| 510254 | N40 | P1 serving mode, 1.7B TP=2 | pserve_h100_p1srv_tp2_17b_20261201-032209 | hgpn17 | ok |
| 510257 | N41 | P1 serving mode, 1.7B two copies | pserve_h100_p1srv_dp_17b_20261201-032414_r0/_r1 | hgpn17 | ok |

GPU time on 2026-12-01: 72.9 GPU-min (sacct, jobs 510171-510257). Since NCHC's 172.8 GPU-min on
11/27 04:00: 141.1 used, **31.7 left** (as of 03:33). Stopped launching jobs to keep a reserve.

## 2026-12-01 afternoon: the team's routing plan (labels, router, quality)

| job id | step | experiment | raw output | node | status |
|---|---|---|---|---|---|
| 510938 | N42 | SQuAD donor episodes, 5-layer labels (1,120 episodes) | kvroute_h100_qwen3-8b.npz/.json | hgpn02 | ok, 717,244 rows, 55 s |
| 510947 | N43 | 2WikiMultiHopQA quality at router thresholds | (none) | ? | killed after 109 s when the ssh session dropped; 73 requests recovered from the log |
| - | N43 | re-run (nohup on login node) | - | - | refused: "srun: error: Failed to create account ACD115218" (nano5 Slurm accounting down, sacct also failing, ~15:10) |

Analysis: `analysis/ragpulse_replay.py`, `analysis/kvroute_router.py`; report `reports/2026-12-01_routing_plan_results.tex`.
GPU time about 3 GPU-min (sacct unavailable to confirm); about 28-29 left of the 172.8.

## 2026-12-01 night: history test on real agent traces (account u4781754)

| job id | step | experiment | raw output | node | status |
|---|---|---|---|---|---|
| 511900 | N44 | SWE-agent donor episodes (420 episodes, 187 SWE-bench tasks; tool outputs recurring after different histories), 5-layer labels | kvroute_swe_h100_qwen3-8b.npz/.json | hgpn04 | ok, 277,484 rows, 94 s |

Episodes: `harness/kvroute_swe.py build` from `nebius/SWE-agent-trajectories` shard 0 (CC-BY-4.0); Ian-format export in
`results/kv/swe_h100/`; audit `analysis/kv_fit_audit.py --sets swe` -> `results/analysis/kv_fit_audit/audit_swe.json`.
GPU time about 2 GPU-min (job ran about 2 min on 1 GPU); about 26-27 GPU-min left of the 172.8.

## 2026-12-02: selective-reuse break-even (account u4781754)

| job id | step | experiment | raw output | status |
|---|---|---|---|---|
| 513392 | N45 | packed sparse executor (Last-rite's `harness/kv_executor.py`) on 40 long-passage SQuAD episodes, passage 256-4096 tokens, reuse fractions 0.25-1.0, warm-up excluded | kvbreakeven_h100_qwen3-8b.csv/.json | ok, 144 s on 1 H100 (about 3 GPU-min) |

## 2026-12-03: break-even rerun on the reworked executor (account u4781754)

| job id | step | experiment | raw output | status |
|---|---|---|---|---|
| 514377 | N46 | N45 rerun with Last-rite's executor at `b520286` (hoisted K/V assembly); adds the verifier inside the clock at τ 5.35e-4 and row-count sweeps (every active count 790-905 on a 1,145-token prompt, 370-450 on a 651-token prompt) | kvbreakeven2_h100_qwen3-8b.csv/.json | ok, program 154 s; Slurm teardown hung after the output was written, cancelled at 5:18 (about 5.3 GPU-min) |
| 514461 | N47 | long-passage quality: 64 chat-format SQuAD episodes (L 512-4096), reuse rules gate / gate_norm / top15 / rand15 / reuse_all, greedy answers (≤16 tokens) via the full-shape reference | kvqualitylen_h100_qwen3-8b_quality.csv | answers for 55 episodes saved; timing CSV lost to a writer bug (mixed columns), job FAILED at exit, 4:32 (about 4.5 GPU-min) |
| 514472 | N48 | N47's timing part on all 64 episodes (packed executor, mask given) + one-block GEMM cost table (n 256-4352) + pad-up test on real prompts | kvqualitylen_timing_h100_qwen3-8b_timing.csv/.json | ok, 2:59 (about 3 GPU-min) |
| 515429 | N49 | Selective reuse on TP=2: kv_executor sparse path split over 2 GPUs (harness/kv_tp2.py, NCCL), dense / reuse_all / reuse_half / in-path gate, then the same code on 1 GPU; 24 N46 episodes (L 512-4096) | kvtp2_h100_qwen3-8b.csv/.json | ok, 1:20 on 2 GPUs (about 3 GPU-min) |
