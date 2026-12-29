#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${ARENA_OUT:-runs/arena_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
python -u train_arena.py --out "$out" "$@" | tee "$out/learning.txt"
python -u arena_benchmark.py --dev ppo/turn.npz "$out"/actor_*.npz --jobs "${ARENA_JOBS:-8}" --csv "$out/dev.csv"
echo "Retained candidates and training-map results in $out. Released weights unchanged."