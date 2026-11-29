#!/usr/bin/env bash
# Regenerate every model result, figure and table of the paper from results/raw.
#   bash analysis/run_all.sh            (needs pandas, matplotlib; e.g. source env/local.env.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null || PY=python3
"$PY" analysis/model.py                                        > results/model_eager.txt
"$PY" analysis/model.py --ar-mode matched                      > results/model_matched.txt
"$PY" analysis/model.py --ar-mode matched --delta-from h100_nccl > results/model_matched_delta.txt
"$PY" analysis/init_breakdown.py                               > /dev/null
"$PY" analysis/make_figures.py --paper paper
echo "done: results/model_*.csv|json, figures/, paper/figures/"
