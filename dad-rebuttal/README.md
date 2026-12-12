# Teammate handoff for the Donor-Aware Dispatch rebuttal

**December 12 follow-up.** The [reply draft](followup/REVIEWER_REPLIES.md) answers DrPw and eGaQ. Each numerical finding has an [evidence record](followup/EVIDENCE.md). Teammates running additional measurements should use the [GPU handoff and frozen workloads](followup/GPU_HANDOFF.md). The [completed E1–E5 status](../docs/REBUTTAL_RESULTS.md) supersedes the original planning notes below.

## Original December 9 handoff

Start with **E1**. Its 192 decisions, source turn IDs, native prefix lengths, donor origins and sampling weights are frozen. The CPU evidence below is complete. The five proposed experiments still need their new measurements. The plan maps each experiment to specific reviewer questions, gives decision criteria for both possible outcomes and explains which conclusions each comparison supports. [Five-experiment plan](REBUTTAL_EXPERIMENT_PLAN.md) · [Evidence already available for the response](REBUTTAL_EVIDENCE.md)

## First command on your workstation

Use a new checkout so your existing branch and working files stay intact. Python 3.11 or newer is sufficient for the offline handoff check.

```bash
git clone --single-branch --branch kv/ian-fresh-time-routing https://github.com/Last-rite/vllm-tp-study.git dad-team
cd dad-team
python3 dad-rebuttal/check_handoff.py
```

Expected output:

```text
OK: 610 replay groups, 114461 source turns; E1 has 192 requests (142 ordinary, 50 verified), 17 strata, 41148 admissions.
```

## Reproduce the results we already have

From the clone root, on a CPU workstation:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r dad-rebuttal/requirements-cpu.txt
export PYTHONPATH="$PWD"
python dad-rebuttal/replay_evidence.py
python dad-rebuttal/replica_replay.py
python dad-rebuttal/paired_evidence.py
python dad-rebuttal/document_guard.py
python dad-rebuttal/check_handoff.py
```

The last command verifies that the regenerated results agree with the published files. The two-worker base case must give **310 donor-eligible arrivals, 196 with a donor on the other worker, 147 Joint moves and 144 Guard moves**. Four- and eight-worker results are CPU opportunity counts. The physical measurements behind the original service estimates used two H100s. The attempt-stratified figure is already included. To regenerate its appearance, run `python dad-rebuttal/plot_attempts.py` in a disposable clone because PDF creation timestamps can change its file hash. [Figure](attempts_and_savings.pdf) · [Replica results](replica_sensitivity.json)

`inputs/trace.jsonl.gz` stores the original neutral clock, attempt order, lengths, block-parent relationships and equality keys for eligible tool spans. It is sufficient to replay the published 2,048-token experiments without downloading transcripts. The document donor file records which worker held a donor on each request. The export script documents how both were derived from the study archive. E4 needs the full public transcripts to recover shorter and longer span boundaries. [Input exporter](export_replay_inputs.py) · [Original prompt renderer](../analysis/kv_scale_render.py)

## Prepare the E1 receiver inputs

Use the same CPU environment, from the clone root. This command downloads three pinned SWE-Gym parquet files (about 287 MiB total) and three tokenizer/config files to your workstation. It verifies their hashes, renders only the required requests and donor turns, and stages the receiver outside Git. For an offline rebuild, supply the populated assets directory and omit `--fetch`.

```bash
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false
python dad-rebuttal/prepare_e1.py --fetch --assets ../dad-public-assets --out ../dad-e1
(cd ../dad-e1 && sha256sum -c inputs.sha256)
```

Expect **192 requests, 50 verified**, and uncompressed packet SHA-256 `c16d90d28b6ce4eff7948f1ef752e666dc59561eaeb924986dc90ebb7f0c7e61`. The new `../dad-e1/packet.json.gz` contains the exact target tokens for all 192 samples and the native donor tokens for each of the 50 verify actions. The original 53-request GPU packet addresses a different question and cannot serve as E1's input. The 44 sampled ordinary decisions with an unlogged equal-prefix tie use the first maximal-prefix worker as the logical representative. Timing every sampled action on both physical cards balances this convention. A fixed hash of request ID interleaves strata in the timing order. [Frozen sample and weights](baseline_timing_panel.json) · [Source references and token hashes](inputs/baseline_states.json)

The staged receiver uses the historical code checksummed in the original allocation, including three module snapshots that differ from or are absent in the current harness. Prepare the identical Qwen3-8B weights as `model/` in the stage. Verify all model files against the original receipt before allocating GPUs. On the workstation, create the model hash list with:

```bash
awk '$2 ~ /^model\//' results/kv/openhands_final/inputs.sha256 > ../dad-e1/model.sha256
```

In the staged directory on the target system, run `sha256sum -c model.sha256`. When the protocol and budget are approved, the receiver command **inside the two-H100 Slurm job** is below. Use a clean output directory and the historical receiver's compatible PyTorch/Transformers GPU environment. The CPU preparation environment serves the workstation analysis. Keep the stage, generated tokens and weights outside Git. [Original model and receiver hashes](../results/kv/openhands_final/inputs.sha256)

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python kv_scale_receiver.py service
```

Bring `card-0.json` and `card-1.json` back to the workstation. From the clone root run:

```bash
python dad-rebuttal/summarize_e1.py ../dad-e1/card-0.json ../dad-e1/card-1.json
```

The summary checks all four repetitions per action and card, forced-fresh controls, identical accepted-row counts and the two distinct GPU IDs. It reports the stratum-weighted mean, percentage saved, approximate joint sampling interval and the two overlapping ordinary baseline timings (IDs `1531/3` and `1777/1`). Inspect these bridge differences and qualify representative verified cases on the previous stack before interpreting the ratio. The interval covers sampling of the two panels on the frozen trace. Stack drift, new workloads and live client latency require separate evidence. [Measurement contract](REBUTTAL_EXPERIMENT_PLAN.md#common-measurement-contract)

## Where the teammate picks up E2–E5

| Experiment | First deliverable | Condition for a reviewer-facing performance claim |
|---|---|---|
| E2. Frozen transfer | CPU census and overlap report for a versioned, independently sourced repeated-attempt workload. Lock the evaluation IDs, weights and models. | Publish all-admission results and coverage, alongside the prespecified ambiguous cases. [Submitted scoring code](../analysis/kv_scale_lock.py) |
| E3. Load and tail latency | A paired live dispatcher pilot with identical offered arrivals, queue-aware control, cache write visibility and client-side timestamps. | Prespecify sustainable loads, repeated runs and usable tail sample counts. The neutral CPU replay and prior live pilot supply controls. [Existing live protocol](../results/kv/overnight_residency/live-pilot-protocol.md) |
| E4. Donor length and capacity | Regenerate true tool boundaries from the pinned source shards, reproduce 2,048 exactly, then freeze the length and capacity panels. | Remeasure changed snapshots, include lost/new disagreements, and reweight over all admissions. Distinguish the four changed Figure 1 states from the full changed workload. [Capacity evidence](cache_sensitivity.json) |
| E5. Upstream Nebula | Qualify a shared model, effective resources, decode path and output quality on pinned upstream code. | Book the paired comparison after parity is demonstrated. A deployment failure supports a feasibility finding only. [Pinned upstream example](https://github.com/redai-studio/Nebula/blob/0628e3fcb5681131b84f35f14a6c10ce733ecdff/examples/README.md) |

Save each new run's source commit, frozen manifest, allocation and device IDs, raw timings, quality controls, exclusions and the analysis command. E2–E5 are experiments for the assignee to build and execute. Their input cohorts or matched deployments must pass the selection and compatibility checks in the [plan](REBUTTAL_EXPERIMENT_PLAN.md).
