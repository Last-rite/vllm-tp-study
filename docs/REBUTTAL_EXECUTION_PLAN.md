# Rebuttal experiments on nano5: execution plan

Source plan: [REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md). Branch `rebuttal/experiments`,
started from `kv/executor` at 7330346. The executor rules in
[KV_EXECUTOR_CROSS_DOMAIN_HANDOFF.md](KV_EXECUTOR_CROSS_DOMAIN_HANDOFF.md) still apply:
- one job at a time, at most 2 GPUs and at most 6 minutes per job;
- remote work only through `analysis/kv_nano5_job.py`;
- seal before timing;
- no Claude trailers on commits;
- keep 30 SU in reserve;
- ask the person before every submit.

## Budget

- The wallet should hold about 125.5 SU (188.5 minus 63.025 spent). It has not been read back.
- After the 30 SU reserve, about 95 SU is spendable. That is 57 dual-H100 minutes, or at most nine
  6-minute jobs.
- The caps below total 80 SU and leave 15 SU for recovery.
- No GPU job is submitted until the wallet is confirmed.

| # | Experiment | CPU first | GPU jobs (cap) | SU cap | Status |
|---|---|---|---:|---:|---|
| E1 | Mean baseline (Local) prefill on the frozen 192-turn panel | Rebuild native prefix and donor states for the 192 turns; check that tied workers have identical matched tokens | 2 (both cards, balanced; bridge = the 2 IDs shared with the 53-turn panel) | 20 | **blocked: the panel and sampler are missing** |
| E2 | Frozen scheduler on independent sibling attempts (Nebius SWE-agent) | Download, dedupe, exclude the OpenHands and 1,499-session issue sets, render with Qwen, replay with the frozen Local/Guard/Joint, census | up to 3, only if held-out disagreements reach ≥15 issues; else publish the census | 30 | CPU started (download) |
| E3 | Client latency under load, 4 arms | Build the job-local ContractNLI open-loop client from `harness/kv_live_pilot.py`; fit a nonnegative service model on disjoint traffic | 2: capacity calibration of Local; one counterbalanced block at 50/75/90% | 20 | pilot only (see limits) |
| E4 | Span length and cache capacity sweeps | Re-extract tool-response starts for 512/1,024/2,048/4,096 with a 32-token tail; rescore all 41,148 turns under 32,768+32,768 vs 192,000+192,000 and both one-pool controls; check that the 2,048 predictions reproduce exactly | 1: the 4 changed Figure 1 cases and sampled untimed new disagreements | 10 | CPU next |
| E5 | Upstream Nebula | Document feasibility: topology, model support, runtime pins, CUDA 13 on nano5 | 0 | 0 | feasibility only |

## Limits stated up front

- **E3** asks for about 10,000 requests per arm and load. A 6-minute job holds roughly a few hundred
  requests per arm after model load and warmup. On nano5 E3 is a labeled pilot: paired runs are
  shown and tail observations are counted. It makes no p99 precision claim. Live four- and
  eight-GPU tails are out of scope.
- **E5**: the documented Nebula topology needs 3 GPUs (two TP1 prefill plus one decode). The course
  rule caps a job at 2 GPUs. Dense Qwen3-8B is not in Nebula's supported-model table, and its
  runtime pins CUDA 13.0.3. Without a common model and a fair topology, E5 stays a feasibility
  finding (a "missing comparison", not a loss), per the plan's decision table.
- **E2**: if the held-out Nebius release has few donors, the negative census is the result, and no
  enriched replay is presented as the same workload.

## Order

1. CPU, in parallel: E2 census, E4 sweep, E5 feasibility notes, and E1 state rebuild once the panel
   arrives.
2. GPU, after sealing each panel: E1, then E4, then E2 (if powered), then the E3 pilot. Ask before
   each submit.
3. Results go in `results/rebuttal/<exp>/` and in a summary document following the plan's
   "Rebuttal decisions after the runs" table.

## Inputs the plan references that are not in this repository

These are needed and are not on any branch or anywhere on the workstation:
`REBUTTAL_EVIDENCE.md`, `baseline_timing_panel.json` (the frozen 192-turn E1 panel),
`replay_evidence.py` (its sampler), `replica_sensitivity.json` and `cache_sensitivity.json`.
The plan's relative links point at a sibling directory of `vllm-tp-study`. E1 cannot be rebuilt
without the panel: redrawing it would not be the frozen panel.
