# Run notes

## 2026-12-02 K0 stock LMCache smoke (executor, kv/executor)
- K0 on hgpn01: slurmstepd could not chdir to the home directory; job.sh never ran. Later jobs use NODE_OPT=--exclude=hgpn01.
- jobs 513053 (hgpn06) and 513059 (hgpn18): import failed (torchvision::nms); venv-lmc versions were then checked equal to the team venv.
- job 513071 (hgpn18): harness bug, LLM(**asdict(EngineArgs)) rejected by vLLM 0.32; fixed in kv_executor.py.
- job 513091 (hgpn06, 18:09): the vLLM patch worked (model registered, blender created, connector module
  lmcache.inprocess.integration.vllm.lmcache_connector_v1, engine ready in 24 s); first save_kv_layer failed in LMCache torch fallback
  (mem_kernels.single_layer_kv_transfer expects a 5-D vLLM KV cache, vLLM 0.32 gives 4-D; IndexError size(4)).
  lmcache 0.5.9rc3 also lacks the compiled cuda_ops extension.
- Decision (T7): stock LMCache blending is incompatible with the pinned vLLM 0.32 KV layout.
  Per plan, stop this route; deliver masks and QA with the full-shape reference (harness/kv_executor.py ref).
  K0 logs are kept for the report; no K0 result is used in analysis.
- Budget: six K0/K1 submissions are in su_ledger.csv at the 6 GPU-minute cap each (36 GPU-min, ~30 SU worst case);
  each job ended within about a minute. The plan's cap for stock compatibility was 10 SU.

## 2026-12-02 K1 fixture forced masks (job 513075, hgpn18, git 7f972f4)
- Full-shape reference, Qwen3-8B BF16 on one H100: dense repeats bit-identical (tolerance 0), all-fresh error 0.
- A-03 fresh rows [2, 7], B-09 [1, 2, 5, 7] on blocks 5-35; visible keys match tests/fixtures/kv_expected/executor.json.
- Logit gaps vs dense (10.0 and 8.0) and answers are meaningless: the fixture uses synthetic token IDs.
- prefill_ms is not a timing result (eager full-shape path; first dense repeat includes warm-up).

## 2026-12-02 packed sparse executor check (local RTX 4060, Qwen3-0.6B, fixture)
- fp32: packed all-fresh vs dense 4.5e-5; sparse vs full-shape 5.1e-5 (A-03) and 1.2e-4 (B-09); rows entering blocks 5+ are 2 and 4.
- BF16: packed all-fresh vs dense 0.45; sparse vs full-shape 1.56 and 2.34. Same math, different kernels and shapes,
  amplified by the synthetic fixture. Correctness is therefore accepted in fp32 (K3); timing (E3) stays in BF16.

## 2026-12-02 K3 and K2 on H100 (git 839c240)
- K3 (job 513154, hgpn06, fp32, fixture): packed all-fresh vs dense 2.2e-5; sparse vs full-shape 4.0e-5 (A-03) and
  2.7e-5 (B-09); rows entering blocks 5-35 are 2 and 4. Accepts the packed sparse executor (T10).
- K2 (job 513156, hgpn04, BF16, builtin Mekong prompt, 95 tokens, 58 matched rows, tau 0.0010917953914031386 from
  Ian's E1 freeze): only 3 of 58 rows passed for each donor, so 92 rows stayed active; answer equals dense
  ("The Mekong River flows into the South China Sea."); sparse vs full-shape 0.625 under the 1.43 noise-based limit.
  The low pass rate reflects this short hand-written prompt, not the N42 workload (tau is near its 70% pass level there).

## 2026-12-02 K4 E3 first pass (job 513187, hgpn04, git 96cd276, N42 test split, 240 episodes, 4 repeats)
- Repeat 0 is cold: each new sequence length triggers kernel selection, so the first run of each variant took
  about 70 ms instead of 30 ms (592 rows above 60 ms, all in repeat 0). Analyse repeats 1-3 only, or rerun.
- Repeats 1-3: same-donor null median -0.016 ms (MAD 0.056 ms). Donor difference |A-B| median 0.39 ms for
  non-identical donors vs 0.07 ms for identical donors; time difference tracks the active-row difference
  (r = 0.61, about 18 us per row). Reuse removes 19% of upper-block rows (median).
- The first packed sparse executor was slower than its own all-fresh baseline (median +0.9 ms; 29.97 vs 28.85 ms):
  per-block K/V assembly and per-block gather/scatter of hidden states cost more than the rows saved.
  Not used for latency claims; superseded by the hoisted-assembly executor (next K4 run).

## 2026-12-02 K4 E3 rerun with warm-up (job 513554, hgpn19, git bfceb30, N42 test split, 240 episodes, 4 repeats)
- Summary: results/kv/e3/summary_test_513554.json (analysis/kv_e3_summary.py). All 3840 rows ok, none above 60 ms;
  medians are flat across positions and repeats, so warm-up and rotation removed the first-pass artefacts.
- Sparse vs packed all-fresh baseline: 25.9 / 25.6 ms (A / B) vs 27.7 ms; median saving 2.05 ms (7.5%), faster in
  96% of donor runs; about 21 us per removed upper-block row with a fixed cost near 0.6 ms (assembly 0.29 ms).
- Same-donor null: median -0.018 ms (MAD 0.044 ms). |A-B|: 0.41 ms median (p90 1.46 ms) for distinct donors vs
  0.027 ms for the 32 identical-donor episodes; A-B tracks the active-row gap (r = 0.64, about 21 us per row).
- Choosing the faster donor on one repeat group and evaluating on the other gains 0.25 ms on average over a random
  choice (family bootstrap 95% CI 0.21-0.30 ms, 24 families), about 1% of service time.
- Per-episode A-B replicates across jobs and nodes (hgpn04 vs hgpn19, r = 0.967): the difference follows the donor copy.
- First-token agreement with HF dense: 0.988 for the packed all-fresh path (BF16 kernel noise), 0.954 with reuse.
- Scope: batch 1, about 630-token prompts, one H100, HF-module executor (not vLLM); the baseline is the same packed
  code with every row fresh. Router CPU overhead and answer quality (E2) are measured by the other owners.

## 2026-12-03 Gap found in the plan audit: verifier and feedback were not inside the timed path
- Jobs 513187 and 513554 timed donors with masks precomputed by a separate HF-eager gate pass, so probe_ms covered
  blocks 0-4 only. The plan's paired timing asks for probe, assembly, sparse layers, feedback and total.
- kv_executor.py now runs the verifier inside the timed path (anchor attention and V deviation at block 4, s <= tau on
  the GPU, compact (s, e) copied to the host) and reports gate_ms and feedback_ms; runs also carry mask_sha1 and the
  number of rows where the in-path mask differs from the HF-eager gate mask. Rerun K4 before the 2.05 ms saving is
  quoted; 513554 remains the "verifier excluded" number.
- T13: e3 --devices cuda:0,cuda:1 (steps.sh K5) swaps the A/B GPU placement between repeat pairs.


## 2026-12-03 K4 with the verifier in the timed path (job 513672, hgpn02, git 51b10c0, test split, 240 episodes, 4 repeats)
- Summary: results/kv/e3/summary_test_513672.json. All 3840 rows ok.
- Sparse with in-path gate: 28.48 / 28.39 ms (A / B) vs packed all-fresh 27.84 ms; median -0.48 ms (slower), faster in
  only 32% of donor runs. Upper blocks save 2.0-2.3 ms as before (21.2 / 21.0 vs 23.2 ms), but gate_ms 0.65,
  feedback_ms 0.05 and assembly_ms 2.0 (was 0.29 in 513554) take it back.
- Cause of the assembly jump: after the GPU gate, the swap list was built with bool(keep[t]) per matched row, one
  host sync each (about 160 per request). This is a harness bug, not a cost of the method. Fixed in the next commit:
  every matched row gets donor K/V, the upper blocks overwrite the active rows, and host lists are built after timing.
  Rerun K4 before quoting any saving; 513672 stays as the record of the bug.
- Unaffected by the bug: null median -0.015 ms (MAD 0.047); |A-B| 0.44 ms distinct vs 0.026 ms identical donors;
  choose-then-evaluate gain 0.26 ms (CI 0.21-0.30); A-B replicates against 513554 (r = 0.954).
- In-path vs HF-eager gate masks: identical in 49% of runs, median 1 row and at most 4 rows differ (rows at the tau
  boundary; SDPA probe blocks vs HF eager in BF16). The in-path mask is the one the timing uses.
- First-token agreement with HF dense: 0.988 all-fresh, 0.942 / 0.958 with reuse (A / B).

## 2026-12-03 K4 after the assembly fix (job 514570, git 95cfd99, test split, 240 episodes, 4 repeats)
- Summary: results/kv/e3/summary_test_514570.json. All 3840 rows ok. This is the E3 number to quote.
- Verifier, feedback and assembly inside the clock: A 26.31 / B 26.07 ms vs packed all-fresh 27.64 ms; median saving
  1.56 ms (5.7%), faster in 90% of donor runs; family-weighted mean in the JSON. Components (A): probe 3.93, gate 0.52,
  feedback 0.05, assembly 0.18, upper 21.10, head 0.48 ms. About 21 us per removed row.
- Null median +0.009 ms (MAD 0.034); |A-B| 0.40 ms distinct vs 0.026 ms identical donors; choose-then-evaluate gain
  0.26 ms (CI 0.22-0.31); per-episode A-B vs 513554 r = 0.956.
- Shape effects: upper_ms is not linear in active rows. Counts 513-520 cost about 1.8 ms more than 512 and drop again
  at 521; 449-456 are about 1.2 ms high; around 640 odd counts cost about 0.8 ms more than even ones. Same kind of
  step as Ian's 831->832 (docs/KV_CAUSAL_TOOL_TIMING.md on kv/ian-fresh-time-routing). K6 measures the curve.

## 2026-12-03 K5 two-GPU swap (job 514589): GPU 1 timings invalid
- CUDA events were recorded with a bare Event.record(), i.e. on the current device's stream (cuda:0). Work on cuda:1
  was therefore timed by cuda:0's idle stream: host enqueue time plus syncs, not GPU time. Signs: GPU 1 "faster" by
  7 ms, head 0.14 vs 0.46 ms, gate 1.5 ms (the nonzero() sync waits for cuda:1), sparse never faster than all-fresh.
- GPU 0 rows are valid: within-GPU-0 saving 1.72 ms (92% faster); within-GPU-0 A-B vs K4 single GPU r = 0.979.
- Fixed in the next commit (events recorded on torch.cuda.current_stream(model device)); summary now compares A-B
  within each GPU. Rerun K5 before T13 is reported. Summary kept as results/kv/e3/summary_swap_514589.json.

## 2026-12-03 K6 service curve (job 514813, git f4fbf06, 4 test prompts N 702-787, every active count, 3 repeats)
- Raw: results/kv/executor/runs_curve_20261203-152806_514813.csv (3084 rows ok). Repeat spread median 0.05-0.11 ms.
- About 20.5 us per active row, plus shape steps that recur at the same active count on all four prompts:
  513-520 (+2.0 ms, back down at 521), 544 and 576 (+1.0 / +1.9 ms at that count only, down at the next), 450-456
  (+1.0 ms, prompt N 702), 672 and 704 (+0.8 / +1.1 ms). Multiples of 8 are not systematically faster.
- Transfer to K4 (514570) donor runs: upper_ms MAE 0.63 ms for a linear rows model vs 0.55 ms with the curve table;
  70 of 480 donor runs land on slow counts. Moving those to the cheapest count within +8 rows is estimated at
  0.7 ms each, 0.10 ms per request on average (estimate only, not measured).

## 2026-12-03 K7 padding to multiples of 8 (job 514826, git f4fbf06, test offset 0, 120 episodes)
- Summary: results/kv/e3/summary_pad8_514826.json. Padding added a median 3 rows and was slower: +0.14 ms median,
  faster in 19% of runs. upper_ms barely moved (A 21.15 -> 21.14, B 20.81 -> 20.89); gate_ms rose 0.50 -> 0.65 ms
  (count sync and top-k). First-token agreement A 0.942 -> 0.925, B 0.967 -> 0.958 (2 and 1 of 120 requests).
- Unpadded runs in the same job: saving 1.85 ms vs packed all-fresh (92% faster). Padding to a multiple is dropped;
  K6 shows the slow counts are specific values, which a fixed multiple can land on (544, 576).

## 2026-12-03 K5 two-GPU swap after the stream fix (job 514831, hgpn03, git 44da36e, 120 episodes)
- Summary: results/kv/e3/summary_swap_514831.json. Both GPUs now time alike: all-fresh GPU1-GPU0 median +0.03 ms;
  saving vs same-GPU all-fresh 1.85 ms (GPU 0) and 1.77 ms (GPU 1), about 92% faster on each.
- Within-GPU A-B on GPU 0 vs GPU 1: r = 0.990 (sign agreement 0.76; disagreements are near-zero gaps). Per-episode
  A-B vs single-GPU K4 514570: r = 0.995. The donor timing difference follows the donor, not the device. T13 closed.
- su_ledger.csv has two K5 submissions (15:34, 15:36) and one log (514831). The 15:34 submission was cancelled
  before it started: it used no GPU time and produced no output. Count 12 GPU-minutes for K5, not 24.

## 2026-12-03 T14: no submissions needed
- Teammate 2 confirmed there are no quality or calibration jobs for the executor owner to submit. No SU used.

## 2026-12-03 Data freeze for the executor workstream (T15)
- Index of results to quote and runs not to quote: results/kv/e3/README.md. All summaries rebuild byte for byte
  from the raw CSVs with `bash scripts/kv_reproduce_e3.sh` (no GPU). Earlier summaries gained only the
  family-weighted saving field; no number changed.
- Routing policies on this executor's clock: Ian's frozen N42 test choices (kv/ian-fresh-time-routing 10ab237,
  results/kv/nano5_history_gate/N42-lock.json, copied with its sha256 to results/kv/e3/n42_lock_test_decisions.json)
  joined to K4 514570: metadata 25.88 ms; history -0.019 ms vs metadata (family CI -0.048 to +0.003, 33 changed
  choices of 240); split-half oracle +0.082 ms (0.045 to 0.123). Same picture as Ian's fresh SWE cohort.
- Open: tau. The rule (median positive training score) gives a value per workload. E3 used 1.0918e-3, the E1 CPU
  pilot's value; the rule on N42 H100 training data gives 5.3525e-4 (N42 lock, Ian's paired executor). About 75% of
  matched rows pass at 1.09e-3. For E3 on N42 to follow the rule, rerun K4 (6 GPU-minutes) with
  KV_TAU=0.0005352537555154413 and report 1.09e-3 as a sensitivity point.
- Service curve table: results/kv/e3/curve_514813.json (analysis/kv_curve_summary.py).

## 2026-12-03 K4 at the N42 tau (job 514937, hgpn03, git 1f7a232, test split, 240 episodes, 4 repeats)
- Summary: results/kv/e3/summary_test_514937.json. All 3840 rows ok. Primary E3 setting from here on; 514570
  (tau 1.09e-3) stays as the sensitivity point.
- tau 5.3525e-4: 48% of matched rows reused (75% at 1.09e-3), active rows 87.5% of the prompt, 80 rows removed (median).
  A 27.31 / B 27.25 ms vs packed all-fresh 27.92 ms; median saving 0.56 ms (2.2%), faster in 71% of donor runs;
  family-weighted mean 0.82 ms. About 20 us per removed row and the same 0.5 ms gate as before. The README estimate
  of 0.2-0.3 ms was low: it assumed half of the passing rows, but 48% of all matched rows pass.
- Null median -0.014 ms (MAD 0.055); |A-B| 0.51 ms distinct vs 0.027 ms identical donors; A-B tracks the active-row
  gap (r = 0.86); choose-then-evaluate gain 0.32 ms over random (CI 0.27-0.37).
- Policies with choices and times under the same tau: history vs metadata +0.007 ms (family CI -0.001 to +0.018,
  33 changed choices); split-half oracle +0.034 ms over metadata (0.013 to 0.058).
- First-token agreement with dense: 0.954 / 0.946 (A / B), 0.988 all-fresh.
- Per-episode A-B vs 514570: r = 0.41, as expected when tau changes the masks.
- su_ledger.csv has two K4 submissions at this tau (16:46, 16:53) and one log (514937). The 16:46 submission never
  ran: nano5 logged the session out while it waited in the queue. Count 6 GPU-minutes for this K4, not 12.
