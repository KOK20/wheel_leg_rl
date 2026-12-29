#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" != --from-banks ]];then
    mkdir summit_runs
    python -u summit_bank.py "${EDGE_WORKERS:-16}" > summit_runs/edge.log & pid=$!
    python -u summit_motion.py "${MOTION_WORKERS:-12}" > summit_runs/motion.log
    wait "$pid"
fi
grep -q 'action pass fractions' summit_runs/edge.log
grep -q '^success' summit_runs/motion.log
test ! -e summit_runs/latest.pt
python -u train_summit.py > summit_runs/train.log
python audit_summit.py