# mini-SWE-agent independent coding population: protocol (work item 4)

Frozen before the CPU screen's decisions were read and before any timing. Plan:
[KV_CROSS_DOMAIN_BENCHMARK.md](KV_CROSS_DOMAIN_BENCHMARK.md). Code: [kv_mini_swe.py](../analysis/kv_mini_swe.py).

## Population

- All 500 official mini-SWE-agent v1.0.0 / GPT-4.1 SWE-bench Verified trajectories (pinned manifest in
  `kv_cross_domain_frame.verified_mini`), 12 repositories, one recorded attempt per issue, kept as is:
  no siblings are manufactured. No issue overlaps the OpenHands roster.
- Requests: the recorded conversation before each assistant message with the original shell
  observations, Qwen3 template, thinking off, no tool schemas. Recorded future observations are used
  only as teacher-forced history.
- Limits 12,288 and 24,576, each replayed separately (more admitted turns change cache states).
- Span 2,048 with a 2,080-token window at the start of the newest observation, the main coding rule;
  512-token candidates are counted as a labeled discovery statistic only.

## Replay and arms

`kv_openhands_fresh_cpu.replay` unchanged on these views: neutral request-count clock (groups of four
issues in instance-id order, least-requests placement), 32,768 exact-prefix tokens and 16 x 2,048
interior entries per worker, same-issue donors only, Dynamo 1.6.0 native placement, frozen A*/A+/B/C
scorers, fallback F. G (F with a 2,048-token prefix-loss veto) and D0 (native ordinary) are derived as
in the OpenHands protocol. History labels are OpenHands ones, so C is reported as unresolved wherever
it would need a mini-SWE verifier observation.

## Split and panel

- Development: lowest 20% of SHA-256 ranks of `cross-domain-v1/mini-swe-agent/<issue>`; the GPU panel
  uses only the other 80%.
- Panel per limit: up to 32 changed arrivals (A+ != B) across classes (row common/new, mode
  transition) in proportion to class size, at least one per non-empty class, lowest
  `fingerprint("cross-domain-v1/mini-swe-panel", record, turn)` first with at most one per issue
  before any second; every B != F and B != G arrival up to 8; 12 agreement controls. All
  disagreements if they fit. Inclusion probability = taken / class size.
- Budget: 14 dual-H100 minutes (at most three 6-minute jobs), sized from the measured receiver rate.
  If the panel does not fit, every class shrinks by the same factor in hash order.

## Reported

Eligible and donor fractions at both limits beside one-attempt OpenHands; disagreements per 1,000
requests; prefill saved per admitted request with issue-cluster resampling and sampling weights;
tool-action format (one bash block) and first-token agreement with ordinary prefill. A task-success
claim is not made.
