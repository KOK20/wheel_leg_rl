#!/usr/bin/env bash
# Linux / CPU. Use the activated Python environment with PyTorch and MuJoCo.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=4000
out=$(mktemp -d "$PWD/turn_training.XXXXXX")
echo "Training directory $out"
train() {
    local key=$1
    shift
    python -u train_turn.py --out "$out/$key" "$@" | tee "$out/$key.log"
}
# Retain the original iteration counts because they set the exploration schedule.
train a --skip 10 --threads 23 --iters 750
train c --source "$out/a/actor_450.npz" --task 2 --skip 10 --noise .68 --threads 23 --seed 655 --iters 800
train d --source "$out/a/actor_450.npz" --task 2 --skip 10 --noise .55 --threads 23 --seed 173 --iters 760 --full 4
train e --source "$out/c/actor_250.npz" --task 3 --scale 3.6 --skip 10 --noise .49 --threads 23 --seed 807 --iters 950
train i --source "$out/e/actor_550.npz" --task 5 --scale 4.8 --noise .28 --threads 21 --seed 631 --iters 650 --lr .00038
train brake --source "$out/i/actor_200.npz" --task 6 --scale 5.6 --noise .43 --threads 22 --seed 728 --iters 570 --lr .00045
train g --source "$out/d/actor_200.npz" --task 4 --scale 2.6 --noise .45 --threads 22 --seed 127 --iters 950
train k --source "$out/g/actor_800.npz" --task 7 --scale 2.6 --noise .38 --threads 24 --seed 798 --iters 650 --lr .00045
train l --source "$out/k/actor_150.npz" --task 8 --scale 2.6 --noise .36 --threads 24 --seed 421 --iters 560 --lr .0004
# Validate a separate copy. Retraining never overwrites the packaged weights.
mkdir "$out/check"
cp -r ppo ./*.py gains.csv scene.xml "$out/check/"
cp "$out/l/actor_150.npz" "$out/check/ppo/turn.npz"
cp "$out/i/actor_200.npz" "$out/check/ppo/pivot.npz"
cp "$out/brake/actor_350.npz" "$out/check/ppo/brake.npz"
cd "$out/check"
python verify_turn.py --jobs 20 --random 184 --csv steering_results.csv
