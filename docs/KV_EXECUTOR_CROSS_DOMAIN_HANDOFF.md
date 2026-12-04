# Executor owner: cross-domain GPU work (handoff for a local coding agent)

Branch `kv/executor` (contains `kv/ian-fresh-time-routing` at 844c5ae, merge d5fa001). The plan is
[KV_CROSS_DOMAIN_BENCHMARK.md](KV_CROSS_DOMAIN_BENCHMARK.md); this file records where the executor
owner's share stands and the rules for continuing it on the workstation (WSL).

## Rules

- Commits: no `Co-Authored-By: Claude` or `Claude-Session` trailers. Do not rewrite pushed history.
- nano5: one job at a time, at most 2 GPUs, at most 6 minutes per job (course rule; Ian's 7-minute jobs
  are not the default here). Never run a model or an agent on the login node.
- Remote commands only through `analysis/kv_nano5_job.py`. It uses `ssh -o BatchMode=yes -o
  ProxyCommand=false`, so it works only over a ControlMaster connection that the person opened
  (`ssh -fN nano5`). The tool never logs in by itself.
- Seal before timing: freeze manifests, roster and arm definitions (commit their hashes) before any job
  that measures outcomes. Raw prompts, token IDs and model weights stay out of Git.
- Budget: wallet 188.5 SU at the start of this work (2026-12-04), 49 GB free in `$STORE`. Keep at least
  30 SU in reserve. `kv_nano5_job.py submit` refuses a job whose maximum charge would cross the reserve.

## Done (zero SU)

| Step | Result |
|---|---|
| Work 0, workstation preflight (`kv_cross_domain_preflight.sh`) | All PASS: pinned packages, CPU torch, ContractNLI evidence (1037 / 61 / 234 / 2.62 ms), source fetch, tokenizer, cross-domain screen byte-identical, three OpenHands shards, CPU FP32 fixture |
| Inputs on the workstation | `~/cross-domain-inputs` (471 MB), `~/cross-domain-tokenizer` (11 MB), env `~/kv-cross-domain-env`, worktree `~/kv-cross-domain` |

## Pending before any GPU job (all done 2026-12-04)

1. nano5 reference environment `$STORE/venv-ref`: torch 2.8.0+cu128, transformers 4.57.3,
   tokenizers 0.22.2 (Ian's receivers need the 4.57 API).
2. Model check: `sha256sum -c` of `$STORE/hf/models/Qwen3-8B` against the `model/` lines of
   `results/kv/openhands_final/inputs.sha256` (checkpoint b968826).
3. ControlMaster ssh and `python3 -m analysis.kv_nano5_job check`.
4. Rebuild check: regenerate the OpenHands final packet locally and match
   `1c45b576b8d2aa2000cdc4806af254988aaa93cfaa597bfd871d8ab3682f5a32  packet.json.gz` (commit b7c463a).
   Ian keeps tokenized inputs in his local experiment directory; his reply on the `runtime/` directory,
   the ordered command sequence and any other uncommitted inputs decides how this script is written.
   Pinned receiver sources for that job: `kv_executor.py` = 96b5b5e; `kv_full_prefix_precision.py` and
   `kv_matched_prefix_service.py` are older than the branch head (hashes in the same manifest).

## Work items (from the benchmark plan, executor owner's share)

| # | Work | Dual-H100 min | SU cap | Status |
|---|---|---:|---:|---|
| 1 | Device, memory, correctness and rate calibration: longest 24,576-token shape, ordinary and forced-fresh logits, memory high-water, both card orientations; wall seconds per request to size panels | 6 | 10.0 | done: job 516876, 2.694 SU |
| 2 | Long OpenHands loops (12,288 replication, 24,576 extension) | 37 | 61.7 | done: 8 jobs, 30.944 SU |
| 3 | tau-bench Retail cross-task catalog reuse | 28 | 46.7 | done: 8 jobs, 26.554 SU (balanced frame) |
| 4 | mini-SWE-agent independent coding population | 14 | 23.3 | done on CPU: zero 2,048 donors, no GPU panel, 0 SU |
| 5 | Retail live crossover or ordinary/verified breakdown | 9 | 15.0 | fallback breakdown done: job 516997, 2.833 SU |
| 6 | Nsight trace | 2 | 3.3 | dropped (keeps 30 SU reserve) |

With 6-minute jobs, a dual-H100 job is at most 10 SU; panel sizes in the plan assume Ian's 7-minute
cap and shrink proportionally (decide by the predeclared hash order, before outcomes).

Results, receipts and exclusions: [KV_CROSS_DOMAIN_RESULTS.md](KV_CROSS_DOMAIN_RESULTS.md). Total spent
63.025 SU in 18 jobs.

## Running a job

```bash
ssh -fN nano5                                   # person logs in once
python3 -m analysis.kv_nano5_job check          # env, model, queue, wallet, local ledger
mkdir -p ../kv-exec-work/<name> && $EDITOR ../kv-exec-work/<name>/spec.json
python3 -m analysis.kv_nano5_job stage   ../kv-exec-work/<name>
python3 -m analysis.kv_nano5_job submit  ../kv-exec-work/<name>
python3 -m analysis.kv_nano5_job status  ../kv-exec-work/<name>
python3 -m analysis.kv_nano5_job collect ../kv-exec-work/<name>
```

`spec.json` lists the files to ship (programs and private inputs), the entry command, the outputs to
bring back and the job size; see the module docstring. Every submit and collect appends to
`results/logs/remote_ledger.jsonl`; the receipt in the job directory records the Slurm accounting
line and the SU charged (elapsed seconds x GPUs x 50 / 3600).
