#!/usr/bin/env bash
#SBATCH --job-name=kv-live-routing
#SBATCH --account=ACD115218
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=2
#SBATCH --time=00:06:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
sha256sum -c checksums
nvidia-smi --query-gpu=name,uuid,memory.total,clocks.sm --format=csv,noheader
timeout 315 ../reference-env/bin/python -u kv_live_pilot.py
