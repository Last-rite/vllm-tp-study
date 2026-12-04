# Two experiments for the remaining GPU credit

The local accounting estimate after job 516437 is 13.9 SU. The teammate reports approximately 30 SU. Treat these as separate spending limits only after verifying they draw on independent available credit. Previous accounting charged 50 SU per H100-hour. Reserve time for recovery and count warmup, initialization and failed allocations against each ceiling. This is a proposed design. It has no new device measurements. [Latest accounting](KV_CONTRACT_CENSUS.md)

| Owner | Primary question | Maximum cumulative allocation | Reserve at estimated balance |
|---|---|---:|---:|
| Ian | Does the learned decision beat an availability-only rule on fresh OpenHands issues? | 7 dual-H100 minutes, 11.67 SU | About 2.2 SU |
| Teammate | Does the ContractNLI placement result survive real queues and worker-local caches? | 15 dual-H100 minutes, 25 SU | About 5 SU |

## Ian · OpenHands paired prefill and tool output

Use the frozen 12,288-token replay and the sealed Dynamo tie draws. A+ uses Dynamo placement with a local mode selector. The fallback moves to the other worker only when it has the sole eligible donor and verifies when its selected worker has a donor. B compares workers and modes using the frozen cost estimates. Ordinary prefill and the same verifier are available throughout. [CPU census](KV_OPENHANDS_FRESH_CPU.md)

1. From the sealed donor decision file, select **all 29 B-versus-fallback disagreements**. Include the 23 stays and six moves. The disagreement cohort spans 28 previously unmeasured issues and eight repositories. Add 24 of the 141 requests on which B and the fallback both moved to the sole donor. Take the lowest hashes of the UTF-8 string `openhands-final-shared-v1/{record}/{turn}` under SHA-256. Freeze request IDs, class sizes and both workers' state hashes before looking at timings. Audit that the three arms agree on all 40,978 remaining admitted turns outside the 170 disagreements.
2. Use the same native prompts, ordinary-prefix state, donor generation, and Qwen3-8B verifier on each paired request. Verify forced-fresh states; swap physical cards, warm paths, counterbalance action order and record repeated synchronized times. Execute identical actions once per repetition and share that measurement across their arms. Measure routing overhead separately on CPU over the admitted stream. Time service on all 53 prespecified requests. Generate the next tool call on the 29 primary requests with a common greedy budget and ordinary-prefill control. Check tool name, schema, arguments, agreement and cap failures; report incomplete calls in the denominator.
3. Report mean paired service savings for all 29 and separately for the 23 stays and six donor changes. For a per-admitted-request service difference versus fallback, sum the 29 paired differences and divide by 41,148. The secondary estimate versus A+ uses weight 141/24 for the sampled shared moves, weight one for the six other switches and zero difference on agreements. Include sampling uncertainty for the 24 drawn requests and show issue-level sensitivity. A new agent trajectory or task success would require executing tools, outside this experiment. If the combined timing and generation passes cannot fit after the CPU preflight, retain all 29 primary cases and their ordinary control and drop the secondary 24 **before** collecting device outcomes.

## Teammate · ContractNLI live crossover

The existing two-card census timed all placement changes on 1,037 validation requests. It measured 2.62 ms saved per request on matched idle snapshots, including 0.21 ms beyond the simple fallback. Live queuing, routing overhead and changes to future cache residency are still open. [ContractNLI results](KV_CONTRACT_CENSUS.md)

1. Compare exactly two arms, A+ and B, at the established 2,048-token span. Use identical input tokens, exact-prefix implementation, verifier code, model, cache capacity, first-token procedure and admission rules. Give both policies the same live queue information and freeze how that information enters each decision on development data. A+ should call the upstream selector with actual current state. Preserve each policy's own cache contents and queue evolution while each pass runs. Keep the model warm and reset both caches and queues before every pass. Verify on CPU that completed events create the correct worker-local entries, evictions remove them, ordinary prefill works on either worker and a policy can change the next request's visible cache state. The old live pilot's preloaded donors and fixed queue tie breaker require adaptation here.
2. Use all 1,037 validation requests in release order. Freeze a medium offered rate using discovery data, specify it in requests per second, and generate paired arrival schedules with fixed seeds. Requests arrive according to the schedule even while previous requests are pending. Use at least two paired schedules with opposite policy orders and reverse card assignment. Four paired schedules are preferable if a development-based runtime estimate fits the ceiling. Freeze the count before viewing validation results. The schedules are generated experimental loads; the prompts come from the released dataset.
3. The primary metric is client p95 time from scheduled arrival to the first returned token. Report per-schedule paired differences, mean client latency, router time, queue wait, GPU service, completed requests, timeouts, and cache-hit and worker-load changes. Log first-token or fixed-label output differences. Keep warmup and setup outside the client measurement and inside the SU accounting. Treat the prior 5% improvement as a target and publish losses or mixed directions. With only two arrival schedules, present a paired pilot and its individual results. If the live cache and queue checks fail or the two complete paired schedules exceed the time cap, stop before the validation allocation.

OpenHands isolates the incremental learned choice, while ContractNLI tests translation of a measured service effect into client-visible latency under a defined load. The existing QuALITY reversal belongs beside any positive result to show workload dependence. [QuALITY holdout](KV_QUALITY_VALIDATION.md)

## Teammate handoff · start on a workstation

The original experiment split is commit `3025f35`, the complete ContractNLI device census is `ec2a9a7`, and the OpenHands CPU coverage is `2e68001`. From a fresh directory, the following check needs Git and Python 3. It reads only committed evidence and uses zero SU.

```bash
git clone --single-branch --branch kv/ian-fresh-time-routing https://github.com/Last-rite/vllm-tp-study.git vllm-kv-live
cd vllm-kv-live
python3 - <<'PY'
import gzip
import json
from pathlib import Path

root = Path("results/kv")
def load(name):
    with gzip.open(root / "contract_validation" / name, "rt") as stream:
        return json.load(stream)

index = load("request-index.json.gz")
decisions = [row for row in load("decisions.json.gz") if row["n"] == 2048]
assert [row["i"] for row in decisions] == [row["i"] for row in index]
changed = sum(row["choices"]["A_plus"] != row["choices"]["B"] for row in decisions)
counts = (len(index), len({row["doc"] for row in index}), changed)
assert counts == (1037, 61, 234)
saved = json.loads((root / "contract_census/results.json").read_text())["effects"]["A_plus-B"]["saved_ms"]["mean"]
print(f"{counts[0]} requests | {counts[1]} contracts | {changed} idle-snapshot changes | {saved:.2f} ms saved/request")
PY
```

Expected output from Python is `1037 requests | 61 contracts | 234 idle-snapshot changes | 2.62 ms saved/request`. The live run will generate its own routing decisions.

**Implementation starting points.** The [request index](../results/kv/contract_validation/request-index.json.gz) supplies release order and document IDs. The [source loader](../analysis/kv_scrolls_input_screen.py) pins the SCROLLS archive revision and SHA-256. The [frame builder](../analysis/kv_contract_four_arm.py) renders the validation inputs with the local tokenizer. The [live pilot](../harness/kv_live_pilot.py) supplies two workers, local IPC and first-token timestamps. The [Dynamo adapter](../analysis/kv_four_arm_dynamo.py) shows how to publish worker KV events and reservations. The teammate's first deliverable is the live cache and queue adaptation plus the CPU checks in step 1. The archived prefill difference above is the reference for interpreting that run.

**Expected spending.** Ian's 53-request OpenHands panel is estimated at 7–9 SU. The teammate's two paired ContractNLI schedules are estimated at 9–13 SU, or 16–23 SU for four paired schedules. These are alternative designs at 12–16 offered requests per second, including an estimated one to two minutes for setup, resets and draining. Freeze the schedule count and offered rate before validation and retain the cumulative ceilings in the table. Return the source commit, frozen seeds/rate/orders, paired p95 and mean per schedule, request and timeout counts, output checks, and Slurm allocation receipt.
