# tau-bench Retail cross-task catalog reuse: protocol (work item 3)

Frozen before any Retail device timing. Plan: [KV_CROSS_DOMAIN_BENCHMARK.md](KV_CROSS_DOMAIN_BENCHMARK.md).
Code: [inputs](../analysis/kv_retail_inputs.py) · [arms](../analysis/kv_retail_four_arm.py).

## Inputs

- First recorded GPT-4o trial of all 115 Retail tasks (sierra-research/tau-bench 59a200c, MIT), 1,598
  requests: the recorded conversation before each assistant message, with that message and the reward
  withheld, in the Qwen3 template with the 16 published tool schemas (parsed statically,
  [tool-schemas.json](../results/kv/retail/tool-schemas.json)). Lengths 5,000-17,894 tokens.
- 512-token span, 32-token tail: 187 candidate tool outputs. Release-order repeats reproduce the input
  screen (48 product-detail repeats in 38 tasks, 18 product-type-list repeats).
- Scope in every arm: catalog outputs (`get_product_details`, `list_all_product_types`) may be shared
  across tasks; customer and order outputs only within their own task.
- The four-trial sensitivity is separate and not part of this panel.

## Matched states and arms

Matched-state design of the ContractNLI study: a neutral replay in release order fixes each arrival's
two worker prefixes and donor availability (32,768 exact-prefix tokens, 16 interior entries per
worker); D0, A*, A+, B, C, F, G (definitions as in the OpenHands protocol, G's veto at 512 tokens)
are scored on that state with the frozen estimator, margin, gate and ranking (no refit). Native
placement: Dynamo 1.6.0 on the recorded prefixes.

Two neutral frames:

| Frame | Placement | Donor arrivals | A+ != B | B != F | B != G | C != B |
|---|---|---:|---:|---:|---:|---:|
| sticky | longest prefix (ContractNLI frame) | 84 (57 tasks) | 0 | 0 | 0 | 0 |
| balanced | count-balanced (less-used worker) | 85 (57 tasks) | 30 (25 tasks) | 8 | 12 | 0 |

Under sticky placement the shared policy and tool-schema head sends every request to worker 0 and the
other worker stays empty; no routing choice exists. The balanced frame was chosen **after** seeing
that collapse (CPU decisions only, before any timing) and is reported as such. Count-balanced
alternation is a modeled deployment that spreads one task's turns over both workers; it is not an
observed production schedule. C needs no earlier verifier observation in either frame, so C equals B
everywhere and no "past" GPU phase is run.

## Panel

All donor arrivals of both frames fit the work-item budget, so there is no sampling (inclusion
probability 1): balanced 85 arrivals, timed actions = the distinct values of D0, A+, B, F, G;
sticky 84 arrivals, D0 versus the common verified action. Every case runs on both cards in opposite
orders with alternating action order. Quality: first-token and tool-call agreement (tool name and
argument schema) of each verified action against ordinary prefill. Charge a lookup and dispatch on
every arrival, ordinary ones included.

## Reported

Per frame: mean prefill saved per admitted request (all 1,598 requests in the denominator) for
A+ vs D0, B vs A+, B vs G, B vs F; product-detail versus static-list opportunities and the result
with the static list removed; task-scope versus public-scope moves; exact-prefix tokens lost by moves;
task-cluster resampling over the 115 tasks. End-to-end retail success is not claimed (it requires
executing the environment from each policy's generated actions).
