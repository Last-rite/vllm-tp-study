#!/usr/bin/env bash
# Runs ON THE COMPUTE NODE (started by submit.sh through srun). Do not run on the login node.
#   job.sh info
#   job.sh allreduce <ngpus>
#   job.sh bench <tp> <tag> [extra bench_tp.py args...]
#   job.sh profile <tp> <tag> [extra bench_tp.py args...]
set -uo pipefail
cd "$(dirname "$0")/../.."
source env/nano5.env.sh
module load cuda/12.4 >/dev/null 2>&1 || true
export OMP_NUM_THREADS=2          # we only have 4 cores (-c4)
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1           # models are pre-downloaded; never download inside a job
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL="${MODEL:-$HF_HOME/models/Qwen3-8B}"
# Log name says which experiment it is:
#   nano5_<step>_<what>_<YYYYmmdd-HHMMSS>_<jobid>.log
#   e.g. nano5_N5_bench-tp2-main_20261126-181226_502579.log
export VTP_STEP="${VTP_STEP:-adhoc}"
# PLATFORM labels the interconnect variant (h100 = default NVLink path; h100_shm /
# h100_net = NCCL forced through host memory / network transport via NCCL_* env vars)
PLATFORM="${PLATFORM:-h100}"
case "$1" in
  bench|profile) WHAT="$1-tp${2:-?}-${3:-?}" ;;
  allreduce)     WHAT="allreduce-p${2:-?}$(case "$*" in *graph*) echo -graph;; esac)" ;;
  pcache)        WHAT="pcache-tp${2:-?}-${3:-?}" ;;
  pcachedp)      WHAT="pcachedp-${2:-?}" ;;
  pserve)        WHAT="pserve-tp${2:-?}-${3:-?}" ;;
  pservedp)      WHAT="pservedp-${2:-?}" ;;
  probe)         WHAT="probe-${2%.py}" ;;
  probe2)        WHAT="probe2-${2%.py}" ;;
  *)             WHAT="$1" ;;
esac
export VTP_GIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet -- . ':(exclude)results' 2>/dev/null || echo -dirty)"
LOG=results/logs/nano5_${VTP_STEP}_${WHAT}_$(date +%Y%m%d-%H%M%S)_${SLURM_JOB_ID:-nojob}.log
export VTP_LOG="$LOG"
mkdir -p results/logs
exec > >(tee -a "$LOG") 2>&1
echo "== step ${VTP_STEP}  experiment ${WHAT}  git ${VTP_GIT}"
echo "== job ${SLURM_JOB_ID:-?} on $(hostname) at $(date)  args: $*"
echo "== platform ${PLATFORM}  NCCL env: $(env | grep '^NCCL_' | tr '\n' ' ')"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv

# Always use the venv interpreter explicitly: never depend on what PATH resolves to
# on the compute node (module load / srun can change it).
echo "== node state at start:"; cat /proc/loadavg
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv 2>/dev/null
nvidia-smi topo -m 2>/dev/null | head -4
# Guard (skip with FORCE=1): stop within seconds, before loading the model, if one of
# OUR GPUs is already hot when idle (11/30: a GPU at 79 C idle throttled under load and
# made every run 2-3x slower). The node load average is only logged: the shared nodes run
# other users' jobs all the time, and load alone did not predict slow runs.
MAX_IDLE_TEMP="${MAX_IDLE_TEMP:-70}"
if [ "${FORCE:-0}" != 1 ]; then
  HOT=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | awk -v t="$MAX_IDLE_TEMP" '$1>t' | wc -l)
  if [ "$HOT" -gt 0 ]; then
    echo "== ABORT: $HOT allocated GPU(s) above ${MAX_IDLE_TEMP} C while idle. Retry later or elsewhere (NODE_OPT=--exclude=$(hostname -s)); FORCE=1 to run anyway."
    exit 4
  fi
fi
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  echo "FATAL: $PY not found. VENV=$VENV (STORE=$STORE). Is the venv created?"; exit 3
fi
export PATH="$VENV/bin:$PATH"; hash -r
# Metadata check only: does not import torch and does not touch the GPU.
"$PY" -c "import sys; from importlib.metadata import version as v; print('python', sys.executable); print('torch', v('torch'), 'vllm', v('vllm'))" \
  || { echo "FATAL: torch/vllm not installed in $VENV"; exit 3; }
LIMIT=330   # hard stop at 5.5 min, before Slurm kills us at 6 min

rc=0
case "$1" in
  info)
    nvidia-smi; nvidia-smi topo -m
    "$PY" -c "import torch,vllm;print('torch',torch.__version__,'cuda',torch.version.cuda,'vllm',vllm.__version__);print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
    rc=$?
    command -v nsys && nsys --version || ls -d "${CUDA_HOME:-/nonexistent}"/nsight-systems*/ 2>/dev/null || echo "nsys not found"
    ;;
  allreduce)
    n=$2; shift 2
    timeout $LIMIT "$PY" harness/allreduce_bench.py --ngpus "$n" --platform "$PLATFORM" "$@"
    rc=$?
    ;;
  kvxfer)
    nvidia-smi topo -m
    timeout 150 "$PY" harness/kv_transfer_bench.py --platform h100
    rc=$?
    ;;
  pcache)       # Proposal 1, one engine (TP=2 shared cache):  job.sh pcache <tp> <tag> [args]
    tp=$2; tag=$3; shift 3
    timeout $LIMIT "$PY" harness/prefix_cache_bench.py --model "$MODEL" --tp "$tp" \
        --platform h100 --tag "$tag" "$@"
    rc=$?
    ;;
  pcachedp)     # Proposal 1, two TP=1 copies, one per GPU, run concurrently: job.sh pcachedp <tag> [args]
    tag=$2; shift 2
    CUDA_VISIBLE_DEVICES=0 timeout $LIMIT "$PY" harness/prefix_cache_bench.py --model "$MODEL" --tp 1 \
        --platform h100 --tag "$tag" --nreplicas 2 --replica 0 "$@" > "$LOG.r0" 2>&1 &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 timeout $LIMIT "$PY" harness/prefix_cache_bench.py --model "$MODEL" --tp 1 \
        --platform h100 --tag "$tag" --nreplicas 2 --replica 1 "$@" > "$LOG.r1" 2>&1 &
    p1=$!
    wait $p0; r0=$?; wait $p1; r1=$?
    grep -h "pcache" "$LOG.r0" "$LOG.r1"
    rc=$(( r0 > r1 ? r0 : r1 ))
    ;;
  pserve)       # Proposal 1, serving mode (Poisson arrivals), one engine: job.sh pserve <tp> <tag> [args]
    tp=$2; tag=$3; shift 3
    timeout $LIMIT "$PY" harness/prefix_cache_serve.py --model "$MODEL" --tp "$tp" \
        --platform h100 --tag "$tag" "$@"
    rc=$?
    ;;
  pservedp)     # Proposal 1, serving mode, two TP=1 copies: job.sh pservedp <tag> [args]
    tag=$2; shift 2
    CUDA_VISIBLE_DEVICES=0 timeout $LIMIT "$PY" harness/prefix_cache_serve.py --model "$MODEL" --tp 1 \
        --platform h100 --tag "$tag" --nreplicas 2 --replica 0 "$@" > "$LOG.r0" 2>&1 &
    p0=$!
    CUDA_VISIBLE_DEVICES=1 timeout $LIMIT "$PY" harness/prefix_cache_serve.py --model "$MODEL" --tp 1 \
        --platform h100 --tag "$tag" --nreplicas 2 --replica 1 "$@" > "$LOG.r1" 2>&1 &
    p1=$!
    wait $p0; r0=$?; wait $p1; r1=$?
    grep -h "pserve\|Error\|Traceback" "$LOG.r0" "$LOG.r1"
    rc=$(( r0 > r1 ? r0 : r1 ))
    ;;
  probe)        # Proposals 2/3, HF transformers:  job.sh probe <script> [args]
    script=$2; shift 2
    timeout $LIMIT "$PY" "harness/$script" "$@"
    rc=$?
    ;;
  probe2)       # HF transformers on both GPUs (torch.distributed, one process per GPU):  job.sh probe2 <script> [args]
    script=$2; shift 2
    timeout $LIMIT "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "harness/$script" "$@"
    rc=$?
    ;;
  bench)
    tp=$2; tag=$3; shift 3
    timeout $LIMIT "$PY" harness/bench_tp.py --config "${VTP_CONFIG:-configs/sweep_main.json}" \
        --model "$MODEL" --tp "$tp" --platform "$PLATFORM" --tag "$tag" "$@"
    rc=$?
    ;;
  profile)
    tp=$2; tag=$3; shift 3
    NSYS=$(command -v nsys || ls "${CUDA_HOME}"/nsight-systems*/bin/nsys 2>/dev/null | head -1)
    [ -z "$NSYS" ] && { echo "nsys not found"; exit 1; }
    mkdir -p results/nsys
    REP="results/nsys/h100_tp${tp}_${tag}_${SLURM_JOB_ID:-x}"
    # --wait=primary: stop when bench_tp.py exits. Without it nsys keeps waiting for
    # vLLM's re-parented EngineCore/worker processes until `timeout` kills it (rc 124).
    timeout 270 "$NSYS" profile -o "$REP" \
        --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --trace-fork-before-exec=true --cuda-graph-trace=node --force-overwrite=true \
        --wait=primary \
        "$PY" harness/bench_tp.py --config configs/sweep_profile.json \
        --model "$MODEL" --tp "$tp" --platform "$PLATFORM" --tag "$tag" "$@"
    rc=$?
    # export the kernel summary inside the job (no processing on the login node)
    timeout 50 "$NSYS" stats --report cuda_gpu_kern_sum --format csv --force-export=true \
        --output "$REP" "$REP.nsys-rep" || echo "nsys stats failed; run it later on the laptop"
    ;;
  *) echo "unknown mode $1"; exit 2;;
esac
echo "== node state at end:"; cat /proc/loadavg
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv 2>/dev/null
THR=$(nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null | grep -c -v '0x0000000000000000\|0x0000000000000001\|0x0000000000000004')
[ "$THR" -gt 0 ] && echo "== WARNING: $THR GPU(s) report an active slowdown reason at the end (see table above; 0x20/0x40 = thermal). Check this run before using it."
echo "== exit code $rc at $(date)"
exit $rc
