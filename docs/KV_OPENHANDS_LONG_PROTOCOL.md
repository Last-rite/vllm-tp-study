# Long OpenHands coding loops: protocol (work item 2)

Frozen before any work-item-2 device timing. Plan: [KV_CROSS_DOMAIN_BENCHMARK.md](KV_CROSS_DOMAIN_BENCHMARK.md).
Code: [kv_openhands_long.py](../analysis/kv_openhands_long.py). The 24,576-token calibration
(job 516876, [results](../results/kv/cross_domain_calibration)) measured device rates only, not policy outcomes.

## Population and limits

- Source: the pinned 6,055 SWE-Gym OpenHands trajectories (2,438 issues, 114,461 assistant calls),
  rendered with the recorded tool schemas, Qwen3 template, thinking off.
- **12,288 (replication).** The frozen fresh-cohort decisions in
  `results/kv/openhands_fresh_cpu/donor-decisions.json.gz`, rebuilt byte for byte on this workstation.
- **24,576 (extension).** The same pipeline with only the admission limit raised: same neutral
  request-count clock (groups of four issues, all recorded attempts interleaved, causality within
  each attempt preserved), 32,768 exact-prefix tokens and 16 x 2,048 interior entries per worker,
  2,048-token span, Dynamo 1.6.0 native placement, frozen A*/A+/B/C scorers, history labels and gate.
  Every native worker at 24,576 is a fresh Dynamo draw and is recorded.
- Before screening, every turn admitted at 12,288 must render to identical tokens and span start at 24,576.
- Rows: **common** turns (at most 12,288 tokens) and **newly admitted** turns (12,289-24,576),
  reported separately at each limit. The scorers were fitted at 12,288 or less; the new rows are an
  extrapolation of those fits and are labeled so.

## Split and exclusions

- Development: the lowest 20% of SHA-256 ranks of `cross-domain-v1/openhands/<issue>` over the 2,438
  issues (487 issues; the calibration panel came from these). Evaluation: the remaining issues.
- Issues used by earlier OpenHands panels (`kv_openhands_fresh_cpu.exclusion_sets`) and the 53 requests
  timed in `results/kv/openhands_final` are never sampled; they stay as background arrivals.
- Statistical unit: the issue. Cards, repetitions and orientations do not add independent units.

## Arms (identical exact-prefix path, cache budget, donor index, verifier, tau and checkpoint)

| Arm | Action |
|---|---|
| D0 | native worker, ordinary exact-prefix prefill |
| A* | native worker, verify whenever it holds an eligible donor |
| A+ | native worker, ordinary or verified chosen locally |
| B | joint worker and mode choice |
| C | B plus earlier verifier outcomes (reported as unresolved when a needed observation is missing) |
| F | move only if the other worker holds the sole donor (the existing `fallback`) |
| G | F, but veto the move when the exact-prefix tokens lost by moving are at least 2,048 |

G was devised after the earlier OpenHands outcome; it is frozen here, before this benchmark.

## Deployment scenarios

The GPU panel is drawn from the all-attempt clock above, which is the configuration being replicated.
The first-recorded-attempt and up-to-two-attempts scenarios of the plan are CPU coverage rows
(same limits, same arms), reported beside it and not timed.

## Panel (drawn from evaluation issues after the CPU screen, before any timing)

Classes per limit: changed arrivals (A+ != B) by row (common/new) and mode transition; B != F; B != G;
agreement controls (all arms equal). Within a class, order by
`fingerprint("cross-domain-v1/openhands-long", record, turn)`, first taking the lowest-hash arrival of
each issue, then the rest. Quotas per limit: up to 80 changed arrivals split across classes in
proportion to class size (at least one per non-empty class), every B != F and B != G arrival up to 20,
and 12 agreement controls. Use all disagreements if they fit.

Sizing: predicted card seconds per case = the calibration fit of wall seconds against length, scaled by
(5 repetitions x number of distinct timed actions + 3) / 12, plus the quality pass. Budget: six 6-minute
dual-H100 jobs (at most 60 SU), 230 s of cases per card per job. If the panel does not fit, every
class quota shrinks by the same factor, keeping the lowest-hash prefix. Inclusion probability = taken /
class size; service differences are weighted back to all eligible and admitted arrivals.

## Reported

Per limit and row: arrivals, admitted, donor-eligible, disagreements per 1,000 requests by arm pair,
issues and repositories; mean prefill saved per admitted request (B vs A+, B vs G, C vs B, each vs D0)
with issue-cluster resampling and sampling weights; absolute service on the timed arms; exact-prefix
tokens lost by moves; file rereads versus shell output; single-attempt issues; first-token and tool-call
agreement with ordinary prefill. Losses and insufficient-coverage rows stay in the main table.
