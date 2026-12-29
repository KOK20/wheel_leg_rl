#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run() {
    local branch="$1" kind="$2" src="$3" seed="$4" rate="$5" noise="$6"
    shift 6
    python -u train_pass_"$kind".py --source "$src" --seed "$seed" --lr "$rate" --noise "$noise" --out pass_runs/"$branch" --envs 120 --steps 40 --iters 500 --threads 15 --save 50 "$@" > pass_runs/"$branch".log 2>&1
}
pids=()
if [[ "${1:-}" != --motion ]];then
    mkdir pass_runs
    run line edge reward_final/early/actor_400.npz 113024 .00016 .38 --edge 8 --lock 0 & pids+=($!)
    run yaw edge reward_final/early/actor_400.npz 116024 .00012 .37 --edge 8 --lock 1 & pids+=($!)
fi
if [[ "${1:-}" != --edges ]];then
    run stop jump stable_runs/settle/actor_450.npz 119024 .00014 .37 --variant 2 & pids+=($!)
    run arc turn stable_runs/turn/actor_300.npz 122024 .00013 .33 --gamma .989 --lam .953 & pids+=($!)
fi
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1; done
echo "training exit $rc"
exit "$rc"
