#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" != --jumps-only ]];then
    mkdir stable_runs
    python -u train_stable_turn.py --source ppo/arena_turn.npz --seed 88432 --envs 120 --steps 40 --iters 500 --threads 15 --lr .00014 --noise .35 --gamma .988 --lam .952 --out stable_runs/turn > stable_runs/turn.log 2>&1 & p0=$!
fi
jump(){
    python -u train_stable_jump.py --source reward_final/landing/actor_300.npz --variant "$1" --seed "$2" --lr "$3" --noise "$4" --out stable_runs/"$5" --iters 500 --threads 15 --save 50 > stable_runs/"$5".log 2>&1
}
jump 1 88900 .00018 .48 damp & p1=$!
jump 2 89500 .00023 .50 settle & p2=$!
jump 3 90200 .00022 .47 brake & p3=$!
rc=0
if [[ -n "${p0:-}" ]];then wait "$p0" || rc=1; fi
for pid in "$p1" "$p2" "$p3";do wait "$pid" || rc=1;done
echo "training exit $rc"
exit "$rc"
