#!/usr/bin/env bash
# Run once from the simulation folder on Linux with the training venv active.
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=continuation_runs
mkdir "$out"
run() {
    python -u train_2000.py --source "ppo/$1.npz" --edge "$2" --seed "$3" --lr "$4" --noise "$5" --out "$out/$1" --iters 500 --threads 16 --save 50 > "$out/$1.log" 2>&1
}
run hook 6 78231 .00022 .46 & p1=$!
run brace 5 78941 .00020 .40 & p2=$!
run split 2 79571 .00016 .39 & p3=$!
run touchdown 0 79971 .00013 .37 & p4=$!
status=0
for pid in "$p1" "$p2" "$p3" "$p4"; do wait "$pid" || status=1; done
echo "training exit $status"
exit "$status"
