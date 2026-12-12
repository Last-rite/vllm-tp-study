#!/usr/bin/env bash
# Run from a human-submitted two-H100 Slurm job with cwd set to the sealed bundle.
set -euo pipefail
: "${SLURM_JOB_ID:?launch through sbatch}"
: "${KV_PYTHON:?set the absolute path of the reference environment python}"
: "${KV_MODEL:?set the absolute path of the Qwen3-8B checkpoint directory}"
root=$PWD
case "${1:-}" in
  contract) [[ $# == 2 && "$2" =~ ^7320[1-4]$ ]] ;;
  calibrate) [[ $# == 1 ]] ;;
  openhands) [[ $# == 4 && ("$2" == natural || "$2" == mechanism) && "$3" =~ ^[0-9]+$ && -r "$4" ]] ;;
  *) echo 'usage: run_gpu.sh contract SEED | calibrate | openhands natural|mechanism INDEX CALIBRATION_JSON' >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RUST_LOG=error
export PYTHONPATH="$root/runtime"
sha256sum -c --quiet bundle.sha256
"$KV_PYTHON" -c 'import torch, transformers, tokenizers, zmq; from dynamo._core import SelectionService; assert (torch.__version__, transformers.__version__, tokenizers.__version__) == ("2.8.0+cu128","4.57.3","0.22.2"); assert torch.cuda.device_count()==2 and all("H100" in torch.cuda.get_device_name(i) for i in range(2)); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), flush=True)'
job="$root/runs/$SLURM_JOB_ID"
mkdir -p "$root/runs"
mkdir "$job"
ln -s "$KV_MODEL" "$job/model"
# The team may use a previously verified immutable checkpoint for subsequent jobs.
if [[ "$1" == calibrate || "${KV_VERIFY_MODEL:-1}" == 1 ]]; then
    (cd "$job" && sha256sum -c "$root/model.sha256")
fi
if [[ "$1" == openhands ]]; then cal=$(realpath "$4"); fi
cd "$job"
nvidia-smi --query-gpu=uuid,name,driver_version --format=csv > hardware.csv
case "$1" in
  contract)
    ln -s "$root/mod/seed-$2.json.gz" packet.json.gz
    "$KV_PYTHON" "$root/mod/rebuttal_e3_live.py"
    ;;
  calibrate)
    "$KV_PYTHON" "$root/openhands/openhands_live.py" --stage "$root/openhands" --out calibration.json
    ;;
  openhands)
    "$KV_PYTHON" "$root/openhands/openhands_live.py" --stage "$root/openhands" \
      --cohort "$2" --index "$3" --calibration "$cal" --out openhands.json
    ;;
esac
