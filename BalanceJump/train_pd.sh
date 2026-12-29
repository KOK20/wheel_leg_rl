#!/usr/bin/env bash
# Optional CPU retraining in an activated Linux environment.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=4000
run="${1:-runs/pd_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$run"
python pd_starts.py --jobs 24
python train_pd.py --data pd_flat_start.npy --out "$run/jump" --task 3 \
    --iters 360 --threads 19 --envs 96 --seed 7264 --noise .44 --lr .00055 --save 20
python train_pd.py --data pd_hits.npy --out "$run/roll" --task 5 --length 53 \
    --rim 8 --threads 26 --envs 112 --seed 519 --noise .56 --lr .0008 --iters 480 --save 30
echo "Review $run/jump/actor_60.npz and $run/roll/actor_90.npz before replacing any deployed weights."
