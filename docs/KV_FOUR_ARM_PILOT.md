# Four-policy experiment journal

## Design freeze before new H100 measurements

The primary comparison is native Local-PIC with Dynamo (A), Dynamo with a worker-local text selector (A+), joint text-based placement and mode (B), and the same joint selector with completed donor feedback (C). All workers consume their longest resident exact prefix first. The pilot budget is 8 SU. Independent latency and quality confirmation will use fresh issues. Prior measured issues are engineering fixtures.

The pinned Nebula cache factory checks the architecture before allocating its cache. The dense Qwen3 checkpoint on Nano5 fails that check. Native A therefore has no measurement on this model. The development adaptation uses the official NVIDIA 1.6.0 selector with a fixed project verifier after placement, denoted A*. NVIDIA selects the destination in both A* and A+. The replacement is numerical as well as architectural. CacheBlend ranks key drift with a configured recomputation budget, whereas the project verifier tests rows against a threshold.

For qualification, select the two shortest previously studied requests in each of the shell and file-view cohorts from the historical confirmation roster, with the stable issue ID breaking ties. Use their original cumulative token sequences and both worker prefix lengths. Give the recorded donor to its recorded worker. Deliberately leave the other interior bank empty in this fixture. Both workers begin idle. This isolates placement and mode reachability and leaves request timing and naturally evolving occupancy for a separate experiment. Compare the ordinary and forced-fresh cached suffix at each worker boundary, measure all feasible actions on both physical cards and check the four diagnostic next-token predictions. Stop interpretation on any failed forced-fresh control. Snapshot service excludes queueing, prefix priming, donor materialization and client transport.

Freeze decisions before opening the new timings. Supply real per-worker prefix KV events to the pinned in-process NVIDIA selector, check that it observes the intended hit lengths, and obtain A* and A+ placement from its return value. Freeze ordinary service estimates from earlier development timing and reuse-gain estimates from the existing development fit. Read only the earlier donor observation for feedback. Repeated use of old cases makes this an integration pilot. No holdout, percentiles, cost-effectiveness or task-quality claim follows from four fixtures.

## After job 516069, before the action-quality follow-up

Every forced-fresh control passed. The one placement switch saved roughly 24 ms and changed one of four checked top predictions on each card. To distinguish token drift from a different action, use all four frozen requests and all three feasible worker/mode paths. Greedily generate at most 256 new tokens, stopping on the first parseable serialized tool call, EOS or the limit. Preserve ordered tool names and full parsed arguments, ignore opaque generated call IDs, and compare with both the ordinary-selected-worker generation and the real recorded action. Track unparsable/truncated output separately. These serialized transcripts delimit roles with bracketed labels. They were reconstructed from genuine messages and differ from a provider's native chat/tool template. Treat this measure as a fidelity diagnostic. Generated instructions are data and are never executed. Budget a single H100 for up to three minutes.

## Hardware diagnostic selection

Only one frozen fixture has an A+ versus B action change. Profile that fixture on one card with three resident paths, the Dynamo worker using ordinary prefill and the alternate worker using ordinary or verified prefill. Warm all three, then capture two rounds in reverse order. Include donor key realignment in verified service. Exclude cache priming and model loading from all three ranges. Use CUDA launch correlation within NVTX ranges for attribution. The timing comparison continues to use the earlier unprofiled two-card run. Both decisions and case selection precede profiler results.

## Ordinary-generation recovery control

The one faster path hit the cap before returning an action, and so did ordinary generation on the alternate worker. Three of four reference requests also lacked a complete action within 256 tokens. Before scheduling a policy comparison at scale, rebuild the four input prompts from the original OpenHands conversation prefix and tool definitions with the checkpoint's own chat template. Run ordinary uncached prefill from the complete prompt and greedy decoding with the same 256-token cap under the model's default template and its documented thinking-disabled template. This control varies prompt formatting and thinking mode, so its outputs qualify a future workload and supply no placement effect estimate. Freeze the gold action hash outside the device input. Treat action completion, recorded tool/arguments agreement, and task success as separate endpoints.

## What the measured paths tell us

The two replicas each used one physical H100 and the same Qwen3-8B BF16 weights. The official Dynamo 1.6.0 CPU wheel supplied the placement decision through its in-process selection service. Both prefix lengths came from upstream KV-event indexing with block size 16. A controlled reservation on either worker reversed the locality preference in the integration smoke test. The GPU receiver executed every feasible path on each physical card. Each service estimate is the median of six unprofiled runs per card, averaged over both assignments of logical workers to cards. Identical policy actions share the same observation. These timings exclude dispatch CPU overhead.

| Development fixture | Dynamo + fixed project verifier (A*) | Dynamo + local text choice (A+) | Joint text (B) | Joint text + feedback (C) |
|---|---:|---:|---:|---:|
| Pydantic 6043 | 64.50 ms | 64.50 ms | 64.50 ms | 64.50 ms |
| DVC 4785 | 79.17 ms | 79.17 ms | 79.17 ms | 79.17 ms |
| Pydantic 6283 | 108.21 ms | 108.21 ms | 84.15 ms | 84.15 ms |
| Pydantic 8316 | 72.95 ms | 72.95 ms | 72.95 ms | 72.95 ms |
| Mean | 81.21 ms | 81.21 ms | 75.19 ms | 75.19 ms |

The mean difference of 6.02 ms comes entirely from Pydantic 6283. Dynamo selected worker 1 with a 2,096-token resident prefix. B and C selected worker 0 with a 1,936-token resident prefix and a 2,048-token interior donor. The observed savings were 24.60 ms and 23.52 ms under the two card assignments. A+ and A* chose identical actions throughout. C and B also chose identical actions. The one-donor design cannot test the feedback tie-break between donors. The 16 forced-fresh cache and four-logit controls passed exactly relative to ordinary at the same split. These controls certify the ordinary implementation. The approximate paths have separate quality results. [Sealed decisions](../results/kv/four_arm/decisions.json) · [Request and card results](../results/kv/four_arm/results.json)

Ordinary generation on the Dynamo worker reproduced the recorded Pydantic 6283 editor command and its arguments in 81 new tokens. The alternate worker using verification generated explanatory prose and reached the 256-token limit. Even ordinary prefill on that alternate prefix generated an unfinished call with a repeating call ID. This last control matters because a change in prefix split can change greedy generation in BF16. The three other Dynamo-worker ordinary controls also hit the cap. These four old-format requests provide weak evidence about an agent's ability to continue its task. The bounded action difference on the switched request is observable. [Per-route action comparisons](../results/kv/four_arm/quality-results.json)

### GPU work on the switched request

The 4,251-token prompt left 2,155 ordinary suffix rows on worker 1 or 2,315 on worker 0. The project verifier accepted 796 of 2,048 interior rows. Upper transformer layers then processed 1,519 rows on worker 0. CUDA launch correlations attribute every captured GPU kernel to one of the three path ranges. The trace used two warmed repetitions per path. These times sum kernel durations and have different boundaries from the unprofiled service measurements.

| Profiled path | Mean summed kernel time | Upper-layer kernels | Kernel launches |
|---|---:|---:|---:|
| Dynamo worker, ordinary | 104.73 ms | 89.59 ms | 2,225 |
| Donor worker, ordinary | 110.20 ms | 94.40 ms | 2,225 |
| Donor worker, verified | 79.79 ms | 61.78 ms | 2,771 |

The longer prefix helps ordinary prefill by itself. Interior verification reverses the ordering on this request. The trace shows where the time came from even though verification submitted more kernels. The realignment range accounted for 2.05 ms. The capture provides kernel durations and launch counts. FLOP, tensor-pipe and DRAM counters need a separate Nsight Compute run. The downloaded report is in the local workspace at `../kv-four-arm-work/profile/placement.nsys-rep` relative to this repository. [Attribution and trace checksum](../results/kv/four_arm/profile-results.json)

### How often a placement difference is possible

The CPU screen replayed all 114,461 assistant arrivals in the pinned OpenHands dataset. Under the native 40,960-token bound, with space for the three diagnostic continuation tokens, 126 previously screened eligible arrivals remained across 76 issues and nine repositories. The earlier 65,536-token assumption counted 244. File views account for 102 of the 126, undo operations for 23, and shell commands for one. The reference cache states come from the previous request-count routing and synthetic interleaving. We loaded the real token prefixes from each eligible snapshot into the upstream Dynamo selector with both queues idle. No pair tied.

* Dynamo picked a worker lacking any eligible interior donor in 8 of the 126 snapshots (seven issues), while the other worker held one. Worker placement alone can expose that donor. Its latency benefit and quality remain unmeasured on this population.
* In 22 of 126, Dynamo picked a worker without an eligible completed donor history, while the other worker had one. These 22 include the eight above. A record's availability says nothing about whether its predictive value changes the action.
* Both workers had an eligible donor in 79 cases. Both had completed history under the stricter three-distinct-context test in 28 cases across 14 issues and five repositories. Twenty-six of those 28 were file views. That is a concrete cohort for a paired C-versus-B experiment. The 28 are arrivals sharing just 14 independent issue clusters.

The old selector used to construct these snapshots was SGLang-style request-count placement. The destination queried in this census came from NVIDIA's selector. A live Dynamo run would create its own cache contents and queues. An all-arrival improvement cannot be inferred from these conditioned snapshots. [Corrected context census](../results/kv/four_arm/context-census.json) · [Per-worker upstream selection and availability](../results/kv/four_arm/idle-placement-coverage.json)

### Primary-system feasibility

The unmodified Nebula cache factory rejects `Qwen3ForCausalLM` for its shipped PIC algorithms. The tested partition had driver 550.127.08 and reported CUDA driver API 12.4. Nebula pins CUDA 13.0.3, Python 3.12, paired SGLang/Dynamo forks and Rust 1.96.1. Singularity is installed on the compute node. That alone does not establish that a compatible deployment image or CUDA forward-compatibility stack is available. These are separate issues from running the upstream Dynamo CPU selector, which worked. The published comparison includes Mistral-7B with EPIC and DeepSeek-V2-Lite with CacheBlend. For an exact external-worker comparison, use a supported common model and runtime, qualify the ordinary full-action baseline, and specify an observable per-donor signal on that backend. CacheBlend's fixed top-k recomputation fraction, for example, measures its configured budget and cannot directly replace our threshold-based observed failed fraction. [Pinned cache factory](https://github.com/redai-studio/Nebula/blob/70c593254b5d648fb20de068330c0bc37ce6822a/python/nebula/integrations/sglang/cache/factory.py) · [Pinned algorithm support](https://github.com/redai-studio/Nebula/blob/70c593254b5d648fb20de068330c0bc37ce6822a/docs/algorithms.md) · [Published experiment, Section 9.1](https://arxiv.org/pdf/2611.09474)

### Reproducing the local analysis

From the repository root, use the existing time-study Python environment and the unpacked, hash-checked official Dynamo 1.6.0 x86-64 wheel. The report and coverage commands use local data. Collection and submission commands are separate to prevent a reproducibility check from purchasing another GPU allocation.

```bash
export PYTHONPATH="../kv-four-arm-work/runtime:."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_four_arm_dynamo
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_four_arm_report
../kv-e1-inputs/.pilot-env/bin/python -m analysis.kv_four_arm_coverage
nsys-ui ../kv-four-arm-work/profile/placement.nsys-rep
```

The placement sanity check prints the hot worker with idle GPUs and the other worker under the injected load, in both worker orders. The local result check enforces exact fresh controls and the frozen receipt chain. The coverage script asserts that every indexed hit length matches the replayed value.

## A working ordinary tool-call control

Job 516079 rebuilt all four histories from the pinned raw transcripts, kept only messages preceding the target assistant turn and rendered the original tool definitions with the model's own chat template. Neither the target answer nor the recorded tool arguments were in the GPU packet as a label. The two native variants shared weights, tokens before the template's generation suffix, a greedy decoder, uncached ordinary prefill and a 256-new-token limit. Disabling thinking adds four template tokens. Under the default template, all four generations hit the cap before producing a complete tool call. With thinking disabled, all four produced a parseable editor call in 43–128 tokens. One reproduced the exact recorded tool and arguments. The alternative actions were never executed, so their task success is unknown. This check establishes a usable ordinary reference for a bounded tool-serving experiment. It supplies no new timing, routing or verification result. [Frozen input hashes](../results/kv/four_arm/native-control-design.json) · [Action-level results](../results/kv/four_arm/native-control-results.json)

## Decision and allocation

The next mechanism comparison should use the same native tool template and explicit reasoning setting for every arm. Rebuild token IDs, prefix lengths, donor generations and train/test boundaries under that template before freezing any actions. File rereads with two eligible histories are the best supported population for a C-versus-B test. Keep all unchanged decisions in the denominator and check parsed action quality on every compared path. An independent random sample of complete sessions with measured client TTFT remains necessary for a serving claim. Running a large old-format benchmark would leave the observed tool-action discrepancy unresolved.

The original external-baseline claim requires a model and a supported native worker common to all four policies. A single-backend adaptation on Qwen can test the value of changing the scheduler behind the actual NVIDIA selector. It answers a narrower question. Neither this pilot nor its native-template recovery control yields a native Local-PIC or live-client speedup.

| Slurm job | Purpose | H100s | Elapsed seconds | SU estimate |
|---|---|---:|---:|---:|
| 516069 | Prefix controls and service crossover | 2 | 51 | 1.42 |
| 516076 | Per-path tool generation | 1 | 103 | 1.43 |
| 516078 | Matched Nsight Systems trace | 1 | 32 | 0.44 |
| 516079 | Ordinary native-template control | 1 | 59 | 0.82 |
| Total | | | | 4.11 |

Costs use the measured Slurm elapsed seconds and 50 SU per GPU-hour. All four jobs completed with exit status zero. The pilot ceiling was 8 SU.
