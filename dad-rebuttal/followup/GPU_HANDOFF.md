# December 12 reviewer follow-up · GPU teammate guide

**Start with ContractNLI if the response deadline is close.** The original 50% and 75% schedules each have one seed. Both median TTFTs fell under Joint, but both p95s rose. Four new paired seeds test whether those directions repeat. **OpenHands answers a different, still-open question** about client latency when turns from sibling coding attempts compete for the same two H100s. The remaining sections give the inputs, commands, qualification gates and reporting units for both studies. The [reply to paste](REVIEWER_REPLIES.md) uses completed evidence. The [evidence index](EVIDENCE.md) links each claim to its measurement.

| Assignment | Frozen work | Maximum charge at 50 SU per H100-hour |
|---|---|---:|
| Owner 1 · ContractNLI | Four jobs, one paired seed per job. 300 requests × two arms × two loads per seed. | 10 SU per job, 40 SU total |
| Owner 2 · OpenHands qualification and natural cohort | One calibration job on two held-out groups, followed by four evaluation jobs. Each evaluation job runs one full group under both arms at both loads. | 10 + 40 SU |
| Owner 2 · OpenHands recurrent-content cohort | Four more evaluation groups sharing the preceding calibration. Use these to explain what happens when the input offers repeated content. | 40 SU additional |
| CPU analysis, input generation and job preparation | All can be completed on a workstation before booking. The new packages have passed CPU checks. H100 qualification of the new OpenHands runner is pending. | 0 SU |

These are worst-case charges for one 6-minute, two-H100 allocation each, 130 SU for both complete studies combined. Each owner should check their own wallet, project and site limits. One calibration receipt can serve both OpenHands cohorts. A failed qualification is a reason to inspect the receipt before another allocation. The historical team wallet in the repository predates these experiments.

## 1. Start from Git on a workstation

Use a Linux x86-64 workstation with Python 3.11 or 3.13, curl and a separate working directory. The reference workstation uses Python 3.13.9. For the optional GPU wheelhouse, use Python 3.11 matching the target. Git supplies all study-specific code, fitted parameters, clocks, historical receipts and expected input hashes. The licensed transcripts, binary runtime and checkpoint come from their pinned public releases. Allow about 17 GB for weights if you need your own copy.

```bash
git clone --depth 1 --single-branch --branch rebuttal/experiments https://github.com/Last-rite/vllm-tp-study.git dad-followup
cd dad-followup
git rev-parse HEAD
python3.11 -m venv .venv  # or python3.13 on the workstation
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dad-rebuttal/requirements-cpu.txt 'pyzmq==27.1.0' 'msgpack>=1,<2'
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
export ROOT="$PWD" F="$PWD/dad-rebuttal/followup"
export WORK="$(mktemp -d "$PWD/../dad-followup-work-XXXXXXXX")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$ROOT/dad-rebuttal:$WORK/tools/runtime"
python dad-rebuttal/check_handoff.py
python "$F/timing_checks.py"
python "$F/cache_distribution.py"
git diff --exit-code -- dad-rebuttal/followup/{timing_checks,cache_distribution}.json
```

Expected output from the first check includes **610 groups, 114,461 source turns, 192 frozen E1 requests and 41,148 admissions**. The final diff should be empty on the reference environment. The 192-request E1 panel and the older 53-request retime panel represent independent snapshots. Neither supplies a chronological client stream.

## 2. Regenerate and seal the inputs on the workstation

```bash
python "$F/assets.py" --out "$WORK/tools"
python "$F/prepare_moderate.py" --assets "$WORK/public" --fetch --out "$WORK/mod"
python "$F/prepare_openhands.py" --assets "$WORK/public" --fetch --out "$WORK/openhands"
PYTHONPATH="$PYTHONPATH:$WORK/openhands" python "$F/check_live.py" "$WORK/openhands"
python "$F/seal.py" --assets "$WORK/tools" --moderate "$WORK/mod" \
  --openhands "$WORK/openhands" --out "$WORK/bundle"
(cd "$WORK/bundle" && sha256sum -c --quiet bundle.sha256)
git rev-parse HEAD > "$WORK/source-commit.txt"
```

Use the default cohort sizes for this sealed study. The compiled extension is taken from the hash-verified Linux Dynamo 1.6.0 wheel. If you have that wheel already, supply `--wheel /path/to/the.whl` to `assets.py`. For offline input builds, prepare `public/data/train.raw-0000{0,1,2}-of-00003.parquet`, `public/tokenizer/{config.json,tokenizer.json,tokenizer_config.json}` and `public/contract_nli.zip`, then omit `--fetch`. The generators verify the input files. Both generators must write to new output directories. [OpenHands source and revisions](../prepare_e1.py) · [ContractNLI input revision and hash](../../analysis/kv_scrolls_input_screen.py) · [Reference checkpoint receipt](../../results/kv/openhands_final/inputs.sha256)

Expected checkpoints:

- ContractNLI produces seeds **73201–73204**. Each packet has the 1,037 validation requests, six disjoint training warm-up inputs, the original local/Joint scoring tables and four locked traffic blocks. Each arm sees identical request IDs and intended offsets within a load. The two loads and two arm orders are counterbalanced across jobs. Uncompressed packet hashes and schedule IDs are [frozen here](locks/moderate.json).
- OpenHands produces **113 calibration, 226 natural evaluation and 646 recurrent-cohort turns** across ten complete four-issue groups. The two calibration groups are disjoint from both test cohorts. The number of eligible source targets with earlier matching span text in another attempt and changed preceding context is **1/226** and **18/646** in the two evaluation cohorts. These are content opportunities. A usable donor must also be resident, complete and beyond the worker's usable prefix at dispatch. [Exact rosters, turn counts and hashes](locks/openhands.json)
- The workstation check exercises a tensor write, eviction and gather using the receiver's cache API. A tiny random-weight CPU Qwen3 runs the same worker qualification routine as the H100 job, including forced-fresh controls and a 2,048-row verification. It also compares **2,064** candidate actions against the archived scorer under different native workers, prefix lengths and donor configurations. The seal checks both packet families, the nine historical receiver modules, the native extension and the model receipt.

Run the two-worker OpenHands dispatcher once on CPU before requesting GPUs. It uses the real Dynamo selection service and IPC with stand-in workers. It produces no model timings. The program rejects a CPU calibration supplied to a GPU run. These commands also exercise the analysis path.

```bash
(
  cd "$WORK/openhands"
  python openhands_live.py --cpu-sim --out cpu-cal.json > cpu-cal.log 2>&1 &&
  python openhands_live.py --cpu-sim --cohort mechanism --index 0 \
    --calibration cpu-cal.json --out cpu-eval.json > cpu-eval.log 2>&1 &&
  python "$F/summarize_load.py" --cpu-fixture cpu-eval.json > cpu-summary.json
)
```

## 3. Stage once and run one job at a time

The commands below are for the owner using their own authenticated Nano5 account. Put the bundle under a **new** directory. The target needs two H100s on one node, a shared path to the pinned checkpoint, and an environment with PyTorch 2.8.0+cu128, Transformers 4.57.3, Tokenizers 0.22.2 and pyzmq. The launcher checks these versions and devices inside Slurm. It imports the bundled Dynamo extension. Training, internet downloads and a network-facing service are unnecessary on the cluster.

From the workstation, after the owner logs in:

```bash
REMOTE=$(ssh nano5 'mktemp -d "$HOME/dad-dec12-XXXXXXXX"')
scp -r "$WORK/bundle" "$WORK/source-commit.txt" "nano5:$REMOTE/"
printf 'Nano5 trial directory: %s\n' "$REMOTE"
```

If your reference environment and model already exist, reuse your own copies. If only the weights are missing, run `python "$F/assets.py" --out "$WORK/tools" --model` on the workstation, then `scp -r "$WORK/tools/model" "nano5:$REMOTE/"`. This uses Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218` and verifies each shard. If the reference environment is missing, use a compute-node-compatible Python 3.11 environment on shared storage. One offline setup path is to download Linux x86-64 Python 3.11 wheels on a matching workstation with the two commands below, transfer the wheel directory with the bundle, and install them in your own virtual environment using the site's approved environment-setup workflow.

```bash
python -m pip download --only-binary=:all: -d "$WORK/gpu-wheels" 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
python -m pip download --only-binary=:all: -d "$WORK/gpu-wheels" 'transformers==4.57.3' 'tokenizers==0.22.2' 'pyzmq==27.1.0' msgpack
scp -r "$WORK/gpu-wheels" "nano5:$REMOTE/"
```

In that new environment use `python -m pip install --no-index --find-links /absolute/path/to/gpu-wheels 'torch==2.8.0+cu128' 'transformers==4.57.3' 'tokenizers==0.22.2' 'pyzmq==27.1.0' msgpack`. The CPU-only torch wheel used on the workstation belongs to the workstation environment.

On Nano5, `cd` to the printed trial directory and run the following. Adjust the two reference paths and account for your own allocation. Choose **one** submission from the examples per allocation. Every job gets a new directory under `bundle/runs/<job-id>`, including failures.

```bash
cd bundle
export KV_PYTHON="$HOME/vtp-store/venv-ref/bin/python"
export KV_MODEL="$HOME/vtp-store/hf/models/Qwen3-8B"
export ACCOUNT=ACD115218
test -x "$KV_PYTHON" && test -r "$KV_MODEL/model.safetensors.index.json"
# If the model was uploaded next to bundle, use: export KV_MODEL="$(realpath ../model)"
submit_one() {
    sbatch --parsable -A "$ACCOUNT" -p dev -N1 -n1 -c4 --gpus-per-node=2 \
      -t 00:06:00 --output="$PWD/slurm-%j.log" --chdir="$PWD" ./run_gpu.sh "$@"
}
```

**ContractNLI owner.** Run the following first seed. After collecting it and checking all four blocks completed with 300/300 requests, use the same command for 73202, 73203 and 73204, serially. These reproduce the earlier offered rates of 11.975 and 17.963 requests/s under the archived Local capacity. A machine with materially different throughput needs its own calibration and a separately labeled experiment. [Original capacity results](../../results/rebuttal/e3/calibration.json) · [Original protocol](../../docs/REBUTTAL_E3_PROTOCOL.md)

```bash
JOB=$(submit_one contract 73201)
echo "$JOB"
squeue -j "$JOB"
# Once finished:
sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed,AllocTRES
ls "runs/$JOB/live-result.json"
```

**OpenHands owner.** Run calibration first. Both devices must have distinct UUIDs, pass the forced-fresh and paged-prefix checks and finish both calibration groups. Inspect the two `calibration_rates`. These measure Local completion capacity with zero intentional delay and turn dependencies enabled. If rates disagree materially, report both and qualify further before interpreting percent-load labels. Each measured group has the same target arrival ticks under both arms, scaled by the calibrated rate. Each turn additionally waits for its preceding admitted turn in the same sibling slot to return a first token.

```bash
CALJOB=$(submit_one calibrate)
echo "$CALJOB"
# After COMPLETED / 0:0:
CAL="$PWD/runs/$CALJOB/calibration.json"
test -s "$CAL"
JOB=$(submit_one openhands natural 0 "$CAL")
echo "$JOB"
```

Repeat the last command with natural indices 1, 2, 3 for a balanced series. For the separate mechanism study, use `submit_one openhands mechanism 0 "$CAL"`, then indices 1, 2, 3. If credits allow only a single evaluation job, label it as a one-group pilot. Do not pick the fastest group. A queue or wall-time failure can leave partial JSON. Preserve the log, job ID and partial result. A completed paired group is the analysis unit. Record all missing groups and any retries.

The launcher verifies the full model receipt on each job by default. After a successful hash check, owners reusing exactly the same immutable checkpoint may export `KV_VERIFY_MODEL=0` for subsequent measurement jobs. Calibration always checks the model. Keep a GPU accounting receipt for each attempt, including failed jobs.

## 4. Collect evidence and interpret it

From the workstation, with `REMOTE` still set:

```bash
mkdir -p "$WORK/receipts"
scp -r "nano5:$REMOTE/bundle/runs" "$WORK/receipts/"
scp "nano5:$REMOTE/bundle/slurm-*.log" "$WORK/receipts/"
# Run the line for the study you actually completed:
python "$F/summarize_load.py" "$WORK"/receipts/runs/*/live-result.json > "$WORK/contract-report.json"
python "$F/summarize_load.py" "$WORK"/receipts/runs/*/openhands.json > "$WORK/openhands-report.json"
```

Include the commit, input manifest, job IDs, accounting receipts, nodes or GPU UUIDs, hardware logs, raw result JSON, and generated summaries. Send teammates the token-free results and manifest. Keep source conversations, token packets, generated text, model weights and compiled binaries in the owner's workspace. The Git repository is sufficient to recreate the private inputs from public releases. Only completed jobs with two distinct GPUs and paired schedules qualify for a hardware result.

**ContractNLI.** Report each seed's Local and Joint median, p95, p99, mean, queue wait and service at each load. The follow-up primary endpoint is the paired p95 difference at each moderate load. Keep p99 descriptive with about three observations above that quantile per 300 requests. Positive `local_minus_joint` means Joint was faster. Report all four seed deltas and their mean. Keep the historical single seed separate. Compare queue and service terms when the median and tail move in different directions. The earlier 90% p99 remains the original study's primary endpoint.

**OpenHands.** Report each cohort separately and retain every admitted turn in its denominator. The primary pilot endpoint is mean TTFT from *dependency-ready intended arrival* to first-token receipt. The report also provides nominal-schedule-to-token latency, dependency delay, service, FIFO wait, release/decision overhead, dependency-ready, dispatched and completed requests/s, eligible and remote donors, moves, evicted-before-run count and first-token agreement. The worker busy fraction covers measured service on the two FIFO workers. It is distinct from device utilization. Show individual group results and direction; the four small groups cannot support a precise p99 or a population-wide latency claim. Look for an interaction between achieved queueing and realized donor decisions. A zero-opportunity group with noisy latency differences provides no evidence of a donor effect.

**What the pilot measures.** Local uses upstream Dynamo's prefix events and outstanding reservations, then the frozen native-worker mode selector. Joint has the same native choice and receiver, and considers both workers when at least one eligible donor exists. It prices lost prefix work and candidate verification savings. Every block starts with empty caches after device qualification. Each worker has a 32,768-token exact-prefix LRU and 16 donor slots. Completed ordinary outputs can create exact prefix pages; verified outputs refresh their donor history. Only exact pages enter the prefix index. The CPU table caches text features for legal origin/prior/target combinations. Selection can access an entry only through completion-visible worker state. This measures dispatch with precomputed text features. It excludes the cost of deriving those features online. Cache movement, gather, ordinary/verified execution and IPC waits are real in GPU mode. [Live dispatcher](openhands_live.py) · [Page store and numerical controls](openhands_worker.py)

**What still needs a separate measurement.** The client replays recorded prompts and waits for one token; it does not execute tools or simulate full completion and agent think time. The target rates are workload-specific. Report achieved rates and dependency throttling alongside them. First-token agreement is a screening check. A claim about tool correctness needs matched bounded-generation checks on changed states, with a declared selection rule, recorded tool action, ordinary output and verified output. Existing frozen-panel generation and the ContractNLI label regression are [in the evidence record](EVIDENCE.md). These claims should retain their original denominators.

**Nebula and independent traces.** Neither requires another two-H100 reservation for this handoff. The pinned upstream release's supported backends, shared-model gap and documented three-GPU topology are [recorded here](../../docs/REBUTTAL_E5_FEASIBILITY.md). The [completed CPU transfer-locality replay](nebula/README.md) compares upstream placements and planned donor bytes and includes the cache and queue assumptions. A performance follow-up would need measured transfer and compute-overlap costs. An independent 2,048-token guard study should first publish a completion-visible donor census and apply the [sealed minimum of 30 disagreements across 15 issues](../../docs/REBUTTAL_E2_PROTOCOL.md). Retail's 512-token result and the prior three-donor coding census can already be reported.
