#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=reward_final
mkdir "$out"
run() {
    python -u train_reward.py --source "continuation_runs/$1" --edge "$2" --seed "$3" --lr "$4" --noise "$5" --out "$out/$6" --iters 500 --threads 15 --save 50 > "$out/$6.log" 2>&1
}
run hook/actor_100.npz 6 81204 .00018 .42 support & p1=$!
run hook/actor_100.npz 7 81827 .00038 .61 center & p2=$!
run hook/actor_100.npz 8 82547 .00036 .55 early & p3=$!
run touchdown/actor_150.npz 0 82841 .00009 .32 landing & p4=$!
status=0
for pid in "$p1" "$p2" "$p3" "$p4"; do wait "$pid" || status=1; done
echo "training exit $status"
exit "$status"

