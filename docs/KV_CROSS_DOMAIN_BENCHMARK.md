# A three-hour benchmark for routing verified KV reuse

**Decision.** Give the 180-SU teammate two primary applications: software agents rereading files on long issues, and retail assistants retrieving shared product records. Use a second coding harness to test generalization. Use browser navigation, conversational search and the existing negative results to show the boundaries of the design. The 30-SU teammate owns the live ContractNLI validation crossover and its p95 result. Request their commit, rates, completion counts and Slurm receipt before using their runner. Count that experiment once. [Prior handoff](KV_FINAL_GPU_EXPERIMENT_SPLIT.md)

The question is whether an alternative worker has useful verified interior KV **after charging for the ordinary prefix lost by moving, verification, and routing overhead**. A long request creates more work. A long-lived session creates more chances to reread something. Neither by itself shows savings. The numerical verifier history has a separate burden of proof: it must change an action and that change must help beyond an otherwise identical policy.

## What we verified on CPU

Each potential request is the input visible before one assistant turn or one browser action. A 512-token candidate needs a 32-token tail in our protocol. Counts of standalone blocks are screening statistics. Residency on the other worker, prefix coverage, context-dependent verification and H100 cost are separate measurements. [Reproducible aggregate](../results/kv/cross_domain_frame/screen.json) · [Screening code and source checksums](../analysis/kv_cross_domain_frame.py)

| Workload | What the inputs actually contain | Role in the paper |
|---|---|---|
| **OpenHands / SWE-Gym** | The earlier cumulative replay found 295 two-donor history opportunities across 114,461 recorded calls. On 225 of them the donors originated in different recorded attempts on the same issue. In the separate 12,288-token fresh cohort, 41,148 of 92,114 turns fit, B differed from the availability rule on 29, and C always agreed with B. | Strongest reason to study **genuine sibling attempts and longer uncropped histories**. Prior H100 evidence is 91.16 ms saved per changed decision and 0.0642 ms per admitted turn over the fallback. Keep both denominators. [Cumulative replay](KV_OPENHANDS_LOOPS.md) · [H100 results](KV_OPENHANDS_FINAL.md) |
| **τ-bench Retail** | The first recorded GPT-4o trial alone has 1,598 assistant messages across 115 tasks. In release order, 48 product-detail outputs in 38 tasks repeat a 544-token leading block previously returned by the same tool in a different task. This spans 20 distinct blocks. Another 18 repeats come from one shared product-type list. Across all four trials there are 6,564 assistant messages. No retail tool response reaches 2,080 tokens. | Best independent non-coding test. Different customer requests consult the same public catalog. Begin with one trial per task, and report the ubiquitous list separately. The benchmark records simulated support interactions. [Original τ-bench and archives](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories) |
| **mini-SWE-agent / SWE-bench Verified** | All 500 official trajectories, 12 repositories, 9,772 assistant turns. There are 6,899 admissible prompts at 12,288 tokens and 8,647 at 24,576, an increase of 1,748. Only 114 preceding shell observations reach 2,080 tokens. No issue ID overlaps our archived OpenHands issue roster. | Independent single-attempt coding control. Separate long context from multiple attempts at the same issue. The source agent was GPT-4.1. Our timing uses the frozen Qwen model. Also audit overlap with earlier Nebius/SWE-agent development issues. [Pinned benchmark submission](https://github.com/SWE-bench/experiments/blob/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/20250726_mini-v1.0.0_gpt-4.1-2025-04-14/metadata.yaml) |
| **WebLINX** | In 2,126 validation actions across 100 human browser demonstrations, 53 consecutive-turn pairs contained a matching run of at least 544 tokens wholly beyond the common prefix. Only seven turns matched at the start of a supported field after a changed prefix against any earlier turn of that demo. At 2,080 both counts were zero. The published template places the current page first. Held-out in-distribution and unseen-website splits contain 2,308 and 4,856 actions respectively. | Examples of real recurrence that a fixed field-start index can miss. The wider substring diagnostic is an oracle for those pairs. Keep the native field order. The held-out splits were counted only. [WebLINX project and task](https://mcgill-nlp.github.io/weblinx/) |
| **TopiOCQA / ChatRAG-Bench** | 2,514 questions across 205 dialogues. Among 2,309 follow-ups, the first five released candidates share a passage with the preceding turn on 1,211. A passage changes rank on 1,030. **Zero** of those moved passages individually reach 544 tokens including their title. Median passage length is 138 tokens. | Conversational retrieval with real topic changes. Strong order-change control for the current single-passage index. The first-five convention is part of this screen. [Original benchmark](https://mcgill-nlp.github.io/topiocqa/) · [NVIDIA data release](https://huggingface.co/datasets/nvidia/ChatRAG-Bench/tree/22ece8bb870ddcf3f7aacfd5b6b0446d112a1e92) |
| **Existing comparisons** | ContractNLI saved 2.62 ms per matched arrival. QuALITY added 0.93 ms, and short IDE completion added 0.141 ms. The earlier live count-based history pilot increased client p95 on all three schedules. | Put these beside new results with their original estimands and uncertainty. RAGPulse can supply observed arrival and ID-reuse statistics. Its hashed input cannot establish answer quality or token-level speedups. CUAD is an optional within-legal-domain follow-up. [ContractNLI](KV_CONTRACT_CENSUS.md) · [QuALITY](KV_QUALITY_VALIDATION.md) · [IDE](KV_IDE_GPU_RESULTS.md) · [Live pilot](KV_DEC3_EXTENSION_REPORT.md) · [RAGPulse](KV_CONTEXT_OVERLAP.md) |

## Ranked GPU experiments

1. **Long OpenHands coding loops.** Replay the published multi-attempt issues with their real tool schemas, original turns and earlier completed observations. Freeze 12,288 as the replication limit and 24,576 as the extension. Report the workload at each limit, plus separate rows for common turns and newly admitted turns. Use the first recorded attempt per issue as one deployment scenario. A second scenario interleaves up to two actual attempts per issue. Label concurrency and think time as modeled. Preserve within-attempt causality and never manufacture siblings. Break out single-attempt issues, file rereads versus shell output, and the exact-prefix tokens lost by a move. The main statistical unit is an issue. Count previous exposure by issue and new exposure by length band separately. The 295 earlier opportunities are a discovery result from a different replay configuration.
2. **Cross-task retail catalog reuse.** Use the original first trial of every task, all assistant calls and all tool types. Reconstruct the published schemas and recorded conversation, with the arriving assistant action and reward withheld. Use 512 as the prespecified span. Allow cross-task sharing for public product details and the catalog list. Scope customer and order data to their own task in every arm. Charge a lookup and dispatch even on an ordinary request. Report all 115 tasks, product-detail versus static-list opportunities, the result after removing the single static-list contribution, and incremental benefit over the simple guard. Keep a four-trial sensitivity separate; repeat attempts introduce extra reuse. Offline scoring can check tool names and argument schema against ordinary prefill. End-to-end retail success requires executing the benchmark environment from each policy's generated actions.
3. **Independent coding population.** Replay all 500 mini-SWE-agent issues on CPU. On GPU use the predetermined held-out panel described below. Keep original shell observations and history. Use the same 2,048-token span as the main coding comparison. A 512-span discovery count is informative and should be labeled separately. Compare eligible fractions at both context limits and show one-attempt OpenHands alongside mini-SWE-agent. The official source records one attempt per issue. Preserve it. Report tool-action format and first-token agreement with ordinary prefill. Recorded future shell outputs belong only to teacher-forced trace replay.
4. **One serving or mechanism check.** If the 30-SU teammate has delivered a validated live runner, run a small matched A+ versus B crossover on retail at a development-calibrated medium rate. Its question is whether a non-coding application sees a client benefit. If that runner is unavailable, spend this slot on paired ordinary versus verified work breakdown on prespecified retail and coding cases. Report this as service attribution. Spend up to two additional dual-GPU minutes on an NVTX/Nsight Systems trace of lookup, dispatch, verification/repair, upper-layer prefill and first-token return, including a losing case. Profiling is outside headline timings.

WebLINX, TopiOCQA, and τ-bench Airline remain in the input-coverage table even if they receive no GPU allocation. Airline has 2,454 recorded assistant messages and only 37 tool results large enough for 512+32 across all four trials. Those controls test the distinction between observable repetition and a usable donor.

## What to hold fixed and what to measure

Use the original four policies in the CPU census. **A*** uses native Dynamo placement and verifies when its worker has an eligible donor. **A+** uses the same placement and selects ordinary or verified prefill locally. **B** compares workers and modes. **C** adds previous verifier outcomes to B. Give all four the same ordinary exact-prefix path, checkpoint, cache budget, tie protocol, donor index, verifier and quality settings. Include **D0**, native placement with ordinary exact-prefix prefill, to establish end-user value. D0 uses our executor; this measures upstream placement with a common backend. Describe Nebula as related distributed caching work. [Policy definitions](KV_FOUR_ARM_SCALE.md) · [Dynamo routing](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/routing-concepts) · [Nebula](https://arxiv.org/abs/2611.09474)

Include **F**, moving only if the other worker has the sole donor, and **G**, the same rule with a veto whenever the exact-prefix loss is at least the donor span. G was devised after the earlier OpenHands outcome. An exploratory application of G left only nine disagreements with B across 41,148 admitted requests. Freeze it before this benchmark. Report B versus A+ for joint routing, B versus G for learned scoring, and C versus B for numerical history. When C changes decisions, also compare to the earlier presence-only history rule. If C and B coincide, report the frequency and zero action difference on that replay. Only identical worker, mode, donor generation, prior state and numeric settings can share a matched timing. Live arms build their own queues and caches.

Use equal budgets per worker (the earlier primary configuration had 32,768 prefix tokens and 16 interior entries of 2,048 tokens). Freeze a byte budget across arms within each span treatment, record the resulting entry count and charge metadata and timing overhead. Give ordinary-only caching the option to use the same total bytes for ordinary prefixes as a capacity sensitivity. Use the same device mapping, Qwen3-8B BF16, first-token settings and fixed seeds for each paired comparison. GPU work concerns model serving; source prompts, shell commands and browser actions are data.

**Seal before opening timings.** Split discovery from evaluation by stable issue or task ID, including siblings, using the lowest 20% of SHA-256 ranks of `cross-domain-v1/<dataset>/<group>` for development. On the frozen 80% retain source order within groups and log the cross-group schedule. The full CPU input characteristics above are exploratory. Freeze the source hashes, manifest, arm definitions, queue schedule, sampling salt, resource limits and renderer hashes. Check exact token identity in the rendered prompt. The standalone product counts can decrease after template boundaries, enforcing residency and evictions. Verify the 24,576-token receiver on the longest test shape with ordinary and forced-fresh logits, memory high-water and both card orientations. A capacity failure limits the reported context range.

**Size the GPU panel from opportunity and time, before device outcomes.** For each primary workload target at least 30 distinct changed arrivals across 15 independent held-out groups for a conditional effect. Small strata remain reportable with their counts. Target up to 80 changed arrivals per primary workload, up to 32 for mini-SWE-agent, plus up to 12 agreement controls per workload. Use all disagreements if they fit. Otherwise sample within transition classes by lowest salted hash of the request ID, record inclusion probabilities and weight the service difference back to *all* eligible and admitted arrivals. Include moves to and away from donors and both workers' losing choices. The two cards, timing repetitions and four recorded trials of one task do not multiply the count of independent issues or tasks. For groups with weak opportunity, publish the complete CPU population and a small fixed control panel. Leave surplus credit available.

**Report the paper's estimates.** The primary matched estimate is mean prefill saved in milliseconds per admitted request, with saved time positive, including agreements. Show absolute service on the timed arms, policy disagreements per 1,000 requests, router CPU time, resident versus usable donors, accepted rows, ordinary prefix lost, and incremental savings over G. Pair physical GPU swaps and reverse action order. Use cluster resampling over issues/tasks with sampling weights and disclose the limited number of repositories. For live runs use scheduled arrival through first returned token, per-seed p50/p95, completions, timeouts, throughput and SLO goodput at the same offered rate. Keep all errors and late requests. A short two-order crossover supports a pilot. Tool-call agreement supports output fidelity; a task-success claim needs interactive execution. Do not pool matched service and live TTFT in one aggregate speedup. An open-loop server benchmark with fixed offered load is an established approach. [MLPerf Inference methodology](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

## Three-hour run window and 180-SU ceiling

At the team's observed rate of 50 SU per H100-hour, two H100s cost 1.667 SU/minute. **Three elapsed hours at two H100s continuously would cost 300 SU.** Verify the teammate's own allocation before the first job. The time blocks below are **upper bounds**; they include model loading, warmups, resets, forced-fresh checks, drains and failures. Use the calibration's wall seconds per selected request including repeats, GPU swaps, setup and decoding to fix the panel sizes. If the measured rate cannot complete a comparison, reduce its predeclared hash sample uniformly before examining outcomes.

| Allocation in priority order | Dual-H100 minutes | SU cap |
|---|---:|---:|
| Device, memory, correctness and rate calibration | 6 | 10.00 |
| Long OpenHands | 37 | 61.67 |
| Retail | 28 | 46.67 |
| Independent mini-SWE-agent | 14 | 23.33 |
| Retail live crossover or mechanism check | 9 | 15.00 |
| Nsight Systems, optional | 2 | 3.33 |
| **Planned** | **96** | **160.00** |
| Recovery reserve | 12 | 20.00 |
| **Absolute maximum** | **108** | **180.00** |

Stage and validate the adapters, input manifests and approved offline environment **before** the three-hour run window if possible. Within the window, allow 30 minutes for CPU checks and manifest verification, 96 planned allocated minutes, and 54 minutes for queue delays, summaries and reserve. Spending the full reserve leaves 42 of those 54 minutes. Queue waits can exceed the window. If the three hours include building the adapters from scratch, deliver the CPU report first and prioritize one fully paired application that passes preflight. The unmodified live pilot uses preloaded donors and needs the earlier teammate's adaptation. This handoff provides the runnable CPU screen. Cross-domain GPU adapters and the longer-context correctness check are implementation tasks.

## Workstation setup and expected output

A teammate can leave their existing branch untouched. For the review handoff, put the supplied `kv-cross-domain-plan.bundle` in the current directory and run:

```bash
git clone --branch kv/ian-fresh-time-routing https://github.com/Last-rite/vllm-tp-study.git kv-cross-domain
git -C kv-cross-domain fetch "$PWD/kv-cross-domain-plan.bundle" refs/heads/kv/ian-fresh-time-routing
git -C kv-cross-domain switch -c teammate/cross-domain FETCH_HEAD
cd kv-cross-domain
python3.11 -m venv ../kv-cross-domain-env
py="$PWD/../kv-cross-domain-env/bin/python"
"$py" -m pip install 'transformers==4.57.3' 'tokenizers==0.22.2' 'jinja2>=3.1,<4'
"$py" -m analysis.kv_cross_domain_frame fetch ../cross-domain-inputs
"$py" -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json"], local_dir="../cross-domain-tokenizer")'
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' "$py" -m analysis.kv_cross_domain_frame screen ../cross-domain-inputs ../cross-domain-tokenizer > ../cross-domain-screen.json
diff -u results/kv/cross_domain_frame/screen.json ../cross-domain-screen.json
```

A successful diff prints nothing. The public source fetch uses the workstation. Keep the original transcripts, credentials and model weights outside Git. For GPU work, stage the pinned model, token manifests and adapters to the teammate's own Nano5 project directory. Compare checkpoint hashes with [the prior H100 receipt](../results/kv/openhands_final/inputs.sha256). Use their approved offline CUDA environment, Slurm dev allocation and their own project account.

For the longer OpenHands experiment, the original three trajectory shards are separate from the four newly screened sources. This workstation command downloads each pinned shard and checks it against the source manifest used in the previous study.

```bash
"$py" - <<'PY'
import hashlib, json
from huggingface_hub import hf_hub_download
from pathlib import Path
manifest = json.loads(Path("results/kv/openhands_loops/full-source.json").read_text())
for name, expected in manifest["sources"].items():
    path = hf_hub_download("SWE-Gym/OpenHands-Sampled-Trajectories", "data/" + name,
                           revision=manifest["revision"], repo_type="dataset",
                           local_dir="../cross-domain-inputs/openhands")
    with open(path, "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
print("Three OpenHands shards verified.")
PY
```

The archived executor reference is available independently of the routing branch. On a workstation with CPU PyTorch installed in the selected Python environment, the following verifies the old numerical fixture.

```bash
git fetch origin refs/heads/kv/executor
refdir=$(mktemp -d)
git show 7f972f4e1e7d5b3bf8cecfb2ae7b9ab6a366aa6f:harness/kv_executor.py > "$refdir/kv_executor.py"
PYTHONPATH="$refdir" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' "$py" harness/kv_paired_run.py --cpu --fixture tests/fixtures/kv_handoff.json
```

Expected output includes `CPU FP32 fixture passed both donor masks, all-fresh, verifier gate, layer shapes and 4-token decode.` Use the [native upstream adapter](../analysis/kv_four_arm_dynamo.py), [OpenHands replay](../analysis/kv_openhands_fresh_cpu.py), [paired executor](../harness/kv_paired_run.py) and [previous live assignment](KV_FINAL_GPU_EXPERIMENT_SPLIT.md) as integration points. Return a commit, environment and source hashes, raw paired measurements with policy/state IDs, the sampling frame, counts at every exclusion, output checks, receipts, and separate service/latency/quality tables. Include losses and insufficient-coverage rows in the main paper table.
