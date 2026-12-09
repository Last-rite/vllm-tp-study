# E2: frozen scheduler on independent sibling attempts (Nebius SWE-agent), protocol

Frozen after the metadata census (`results/rebuttal/e2/census.json`, which has no rendering and no
decisions) and before any prompt is rendered or replayed. Plan:
[REBUTTAL_EXPERIMENT_PLAN.md](../REBUTTAL_EXPERIMENT_PLAN.md), E2. Code:
[rebuttal_e2_nebius.py](../analysis/rebuttal_e2_nebius.py).

## Source and admission (from the census)

- Release: nebius/SWE-agent-trajectories, 12 shards with SHA-256 recorded. It has 80,036
  trajectories over 3,591 issues and no byte-identical duplicate logs. Configurations: llama-70b
  74,792, llama-8b 4,053, llama-405b 1,191.
- Issues excluded (382): 282 from the earlier 1,499-session truncation study and 107 from the
  OpenHands release. Zero issues overlap mini-SWE-agent.
- Development: 641 issues (lowest 20% SHA-256 rank of `rebuttal-v1/nebius-swe-agent/<issue>`).
  Held out: 2,568 issues and 3,011 issue × configuration pairs; 3,004 of those pairs have 2 or more
  recorded attempts.

## Deployment scenarios (CPU, held-out only)

The release records many attempts per issue, up to 91. As in the OpenHands protocol, nothing is
manufactured:

1. **First attempt**: per issue × configuration, the first trajectory in source order (shard,
   row).
2. **Two attempts (primary)**: the first two trajectories in source order, interleaved by the
   unchanged `simulate` clock exactly as in the OpenHands two-attempt scenario.

A single-attempt pair keeps its one trajectory in both scenarios, so cold and single-attempt traffic
stay in every average.

**Scale cap, decided now from the census.** Rendering all 1.49 M held-out turns is not tractable on
this workstation. The census therefore uses the lowest 600 held-out issue × configuration pairs by
`fingerprint("rebuttal-v1/e2-census", issue, config)`. Every turn of the selected trajectories is
rendered. Inclusion probability for a pair is 600 / 3,011. The issue is the cluster.

## Rendering and replay (unchanged from the mini-SWE adapter)

- Roles: `system` (text from `system_prompt`) → system, `user` → user, `ai` → assistant.
- Qwen3 template, thinking off, no tool schemas (SWE-agent issues text commands).
- One request per assistant message: the recorded conversation before it.
- Limit 12,288 (the submitted replication limit). Span 2,048 with a 2,080-token window at the start
  of the newest observation; a 512 count is reported for discovery only.
- `kv_openhands_fresh_cpu.replay` unchanged:
  - groups of four issue × configuration pairs in fingerprint order, least-requests clock;
  - 32,768 exact-prefix tokens and 16 × 2,048 interior entries per worker;
  - same-issue donors;
  - Dynamo 1.6.0 native placement;
  - frozen scorers (no refit).
- Arms: **Local** = A+, **Joint** = B, **Guard** = G (F with the 2,048-token prefix-loss veto). C is
  reported as unresolved wherever it would need a label from this source.

## Reported (CPU)

- Issues, attempts, arrivals, admitted turns, donor-eligible turns, remote-only donors (B ≠ A+ with
  a donor on the other worker only).
- Disagreements Joint ≠ Local, Joint ≠ Guard and Guard ≠ Local per 1,000 admitted, with issue counts.
- Both scenarios.

## GPU stage (decided before any timing)

Proceed only if the two-attempt scenario has at least 30 Joint ≠ Local disagreements across at
least 15 issues. Otherwise the census is the result.

If it proceeds, the panel takes:
- up to 48 Joint ≠ Local arrivals across move/stay and prefix-loss classes, in proportion and at
  least one per non-empty class, lowest `fingerprint("rebuttal-v1/e2-panel", record, turn)` first,
  at most one per issue before any second;
- every Joint ≠ Guard arrival, up to 16;
- 8 agreement controls.

For each panel arrival, measure:
- native ordinary on each candidate worker;
- verified on each donor worker (both workers when there are two donors).

From these, recover the measured g_w and d_w beside the frozen predictions. Timing repetitions are
split: rounds 1–2 select the empirical best action and round 3 estimates its cost.

At most three 6-minute dual-H100 jobs (≤ 30 SU), sized from the calibration rate. If the panel does
not fit, every class shrinks uniformly in hash order.
