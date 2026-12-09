## Rebuttal experiments: missing inputs and three scope decisions

Branch: `rebuttal/experiments` (from `kv/executor` @ 7330346). Plan: `REBUTTAL_EXPERIMENT_PLAN.md`,
execution plan: `docs/REBUTTAL_EXECUTION_PLAN.md`.

### 1. Files the plan links to that are not in the repository (blocking E1)

The plan's relative links point at a directory next to `vllm-tp-study`. None of these files exist on
any branch of `Last-rite/vllm-tp-study` or on the workstation:

| File | Used by | Blocking? |
|---|---|---|
| `baseline_timing_panel.json` (the frozen 192-turn panel: 17 strata, 142 ordinary + 50 verified) | E1 | **Yes.** A redrawn panel would not be the frozen one |
| `replay_evidence.py` (the sampler for that panel) | E1 | **Yes**, for the inclusion probabilities and finite-population corrections |
| `REBUTTAL_EVIDENCE.md` | context, the "remaining reviewer questions" | No |
| `cache_sensitivity.json` (the "310 vs 309 eligible, 43 of 47 Figure 1 snapshots" result) | E4 cross-check | No. E4 recomputes it, but I would like to compare |
| `replica_sensitivity.json` | E3 context | No |

**Request:** please push these files (or tell me where they live). If the panel cannot be found,
should E1 use a new panel sealed under a documented design, labeled as a replacement for the
frozen one?

### 2. E3 (client latency under load): scope on nano5

The course rule allows at most 2 GPUs and at most 6 minutes per job. The plan targets about 10,000
requests per arm and load, across 4 arms, 3 loads and full four-order counterbalancing. One 6-minute
job fits a few hundred requests per arm after model load.

Also, no validated live ContractNLI runner exists yet. `harness/kv_live_pilot.py` is a closed
fixed-residency pilot, and its three paired p95 savings were negative on 2 of 3 seeds.

**Question:** do we accept E3 as a labeled pilot, consisting of
- a capacity calibration of Local, and
- one counterbalanced block at 50/75/90%, at about 20 SU,
reporting the paired runs and tail counts with no p99 precision claim? Or should E3 be dropped in
favor of E1, E2 and E4?

### 3. E5 (Nebula): recorded as not feasible on nano5

Pinned upstream `redai-studio/Nebula@0628e3f`:
- the distributed example needs **3 GPUs** (2 TP1 prefill + 1 decode);
- dense Qwen3-8B is in no supported-model row (HYPIC lists Qwen3.5 MoE, Ring Linear and KimiLinear;
  CacheBlend, A³ and EPIC list DeepSeek-V2, Mistral and Qwen3 MoE);
- the runtime pins CUDA 13.0.3 plus etcd and NATS.

Details are in `docs/REBUTTAL_E5_FEASIBILITY.md`.

**Question:** do we agree to report E5 as a missing comparison (feasibility finding only, 0 SU)? Or
is there access to a 3-GPU allocation outside the course rule?

### 4. E2 scale cap (FYI, already sealed)

The Nebius release, after excluding issues from the truncation study and from OpenHands, has
2,568 held-out issues and 1.49 M assistant turns. Rendering all of them is not tractable on the
workstation, so the sealed protocol (`docs/REBUTTAL_E2_PROTOCOL.md`):
- samples 600 issue × configuration pairs by salted hash, with known inclusion probability;
- keeps the first two attempts of each pair.

Say so if you prefer a different cap before the GPU stage is drawn.

### 5. Wallet

`kv_nano5_job` cannot read the wallet over the BatchMode ssh. The expected balance is about
125.5 SU (188.5 − 63.025). Please confirm it before the first rebuttal GPU job.
