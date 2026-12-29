#!/usr/bin/env bash
# Retrain the deployed reference specialists in an isolated Linux run directory.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "$PWD/terrain_training.XXXXXX")
echo "Training directory $out"
train() {
    local key=$1
    shift
    python -u train_terrain.py --out "$out/$key" "$@" | tee "$out/$key.log"
}
data=training/terrain/impacts.npz
train h --iters 500 --threads 26 --noise .48
train d --task 1 --seed 7523 --iters 400 --threads 24 --noise .68
train i --task 2 --data "$data" --seed 13577 --source "$out/h/actor_150.npz" --noise .48 --threads 32 --iters 400
train r --task 3 --data "$data" --seed 13749 --threads 26 --iters 400 --noise .74
mkdir "$out/check"
cp -r ppo ./*.py scene.xml gains.csv "$out/check/"
cp "$out/h/actor_150.npz" "$out/check/ppo/heading.npz"
cp "$out/d/actor_300.npz" "$out/check/ppo/descent.npz"
cp "$out/i/actor_400.npz" "$out/check/ppo/contact.npz"
cp "$out/r/actor_200.npz" "$out/check/ppo/roller.npz"
cd "$out/check"
python terrain_test.py --jobs 24 --seed 20261216 --count 20 --speed 1 .6 --csv reference.csv
python terrain_test.py --jobs 24 --seed 82000 --count 30 --speed 1 .6 --csv holdout.csv
python verify_pd.py --jobs 18 --full --csv basic.csv