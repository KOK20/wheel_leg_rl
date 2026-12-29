#!/usr/bin/env bash
# Run from a release or the server's level folder with the training venv active.
# A separate directory keeps deployed actors intact.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=4000
train=$(mktemp -d "$PWD/retrain.XXXXXXXX")
cp -- *.py *.npz scene.xml roll.cpp "$train/"
cd "$train"
echo "Working directory $train"
python collect.py --window 1 --workers 24 --count 270 --output early.npy
python collect.py --window 1 --edge-cases --workers 20 --count 260 --output edge.npy
python fit_gate.py --extra edge.npy --out gate2.npz
python learn.py --out runs/second --source medium.npz --seed 59 --noise 1.15 --iters 320 --skip 8
cp runs/second/actor_320.npz fold.npz
python stages.py fold.npz --n 5000 --length 57 --out supported.npy --workers 18
python learn.py --task 1 --source random --data supported.npy --length 95 --noise 1.2 --skip 8 --lr .0012 --seed 105 --iters 160 --out runs/stand
cp runs/stand/actor_160.npz tuck.npz
python stages.py tuck.npz --data supported.npy --n 4000 --length 32 --out tucked.npy --workers 20
python learn.py --task 3 --source random --data tucked.npy --length 85 --noise 1.7 --skip 8 --lr .0016 --seed 711 --iters 160 --out runs/up
cp runs/up/actor_160.npz up.npz
python learn.py --task 5 --data tucked.npy --source up.npz --out runs/levelup --length 75 --skip 10 --noise .82 --lr .00085 --iters 425 --save 25 --seed 340
cp runs/levelup/actor_425.npz lift.npz
python learn.py --task 2 --low 22 --high 34.9999 --source high.npz --length 68 --iters 640 --seed 352 --out runs/roll --noise .9 --threads 18
python learn.py --task 6 --low 25 --high 34.9999 --data early.npy --source runs/roll/actor_640.npz --out runs/low2 --length 60 --noise .74 --skip 10 --lr .00076 --iters 450 --save 30 --seed 314
cp runs/low2/actor_450.npz through.npz
python learn.py --task 6 --low 24 --high 34.999 --minspeed 1.08 --data early.npy --source runs/low2/actor_420.npz --out runs/low3 --length 55 --noise 1.31 --skip 10 --rim 9 --lr .0014 --iters 350 --save 25 --seed 122 --threads 19
cp runs/low3/actor_350.npz rolling.npz
python learn.py --task 7 --low 24 --high 34.999 --minspeed 1.18 --data early.npy --source random --out runs/fast --length 44 --noise 1.48 --skip 10 --rim 11 --lr .00145 --iters 360 --save 40 --seed 131 --threads 16
python learn.py --task 8 --low 24 --high 34.999 --minspeed 1.24 --data early.npy --source runs/fast/actor_360.npz --out runs/fast3 --length 49 --noise .83 --skip 10 --rim 8 --lr .00095 --iters 80 --save 40 --seed 456 --threads 20
cp runs/fast3/actor_80.npz fast.npz
python benchmark.py --csv report.csv --n 20 --seed 523843 --workers 20 --heights 25 27 30 32 34 35 36 38 40 45 50 55 60 --speeds .7 1.0 1.1 1.5
python verify.py