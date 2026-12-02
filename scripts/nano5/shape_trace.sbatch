#!/usr/bin/env bash
#SBATCH --job-name=kv-shape-nsys
#SBATCH --account=ACD115218
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
sha256sum -c checksums
nvidia-smi --query-gpu=name,driver_version,clocks.sm --format=csv,noheader
nsys --version
../reference-env/bin/python -u kv_shape_trace.py ordinary
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output=shapes ../reference-env/bin/python -u kv_shape_trace.py trace
sha256sum ordinary.json trace.json shapes.nsys-rep > outputs.sha256
