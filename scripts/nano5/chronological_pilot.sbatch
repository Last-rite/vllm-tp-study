#!/usr/bin/env bash
#SBATCH --job-name=kv-history40
#SBATCH --account=ACD115218
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:06:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
sha256sum -c pilot-checksums
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
py="$HOME/hw4_trial_fR6T3SiK/.venv/bin/python"
timeout 315 "$py" kv_chronological_pilot.py "$PWD"
