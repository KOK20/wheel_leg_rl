#!/usr/bin/env bash
# Linux CPU training, isolated from the deployed release. Activate the venv first.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=4000
target=$(mktemp -d "$PWD/ppo_jump.XXXXXXXX")
cp -- *.npz *.py scene.xml jump.cpp "$target/"
cd "$target"
echo "Training in $target"
python jump_states.py
python train_jump.py --out runs/j1 --task 0 --seed 134 --iters 250 --threads 20 --noise 1.3 --lr .0014 --skip 8 --save 50 --envs 144 --steps 32 --minspeed 0
python train_jump.py --source runs/j1/actor_250.npz --out runs/j4 --task 3 --seed 857 --iters 80 --threads 20 --noise 0.78 --lr .00095 --skip 10 --save 40 --envs 128 --steps 32 --length 118 --minspeed 0
python train_jump.py --out runs/prep --task 4 --seed 726 --iters 160 --threads 12 --noise 1.04 --lr .00125 --skip 10 --save 40 --envs 96 --steps 24 --length 24 --minspeed 0
cp runs/prep/actor_160.npz crouch.npz
python preload.py crouch.npz
python train_jump.py --source runs/j4/actor_80.npz --data loaded.npy --out runs/j6 --task 6 --seed 199 --iters 60 --threads 18 --noise .75 --lr .00081 --skip 10 --save 30 --envs 112 --steps 36 --length 122 --minspeed 0
cp runs/j6/actor_60.npz launch.npz
python preload.py launch.npz --apex 66
python train_jump.py --source random --data apex.npy --out runs/j8 --task 8 --seed 821 --iters 480 --threads 18 --noise 1.0 --lr .0013 --skip 10 --save 40 --envs 112 --steps 32 --length 64 --minspeed 0
cp runs/j8/actor_480.npz landing.npz
python train_jump.py --source launch.npz --data loaded.npy --out runs/j9 --task 9 --seed 995 --iters 330 --threads 14 --noise .63 --lr .00074 --skip 10 --save 30 --envs 112 --steps 42 --length 56 --minspeed 0
python export_jump.py
python preload.py launch.npz --apex 73
python - <<'PY'
import numpy as np
for src,dst,cutoff in [('loaded','reverse_load',-.45),('apex','reverse',-.62)]:
    a=np.load(src+'.npy')
    np.save(dst+'.npy',a[a[:,2]<cutoff])
PY
python train_jump.py --source runs/j8/actor_480.npz --data reverse.npy --out runs/back2 --task 10 --seed 761 --iters 140 --threads 14 --noise .48 --lr .0007 --skip 10 --save 20 --envs 80 --steps 26 --length 52 --minspeed -1.51
python train_jump.py --source launch.npz --data reverse_load.npy --out runs/revpush --task 9 --seed 227 --iters 90 --threads 18 --noise .50 --lr .00060 --skip 10 --save 15 --envs 96 --steps 42 --length 56 --minspeed -1.51
cp runs/back2/actor_140.npz reverse_land.npz
cp runs/revpush/actor_90.npz reverse_push.npz
python jump_eval.py --actors new --speeds 0 .4 .8 1. 1.25 1.5 -.4 -.6 -.8 -.9 -.91 -1.0 -1.2 -1.4 -1.5 --n 12 --pairs --seed 63222 --csv repeated.csv --workers 15
python verify.py