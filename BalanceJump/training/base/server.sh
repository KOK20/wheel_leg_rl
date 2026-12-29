#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=close GOMP_SPINCOUNT=4000
PY=python
case "${1:-}" in
  check)
    "$PY" verify.py --training
    "$PY" benchmark.py policy.npz --n 20 --seed 462974 --csv repeat.csv
    ;;
  mix)
    out="runs/mix_$(date +%Y%m%d_%H%M%S)"
    exec "$PY" -u train.py --out "$out" --base primary.npz --second secondary.npz \
      --focus 8 --begin .92 --end 1.23 --ramp 690 --iters 320 --seed 693 --gamma .981 \
      --lam .965 --noise .65 --lr .0015 --envs 160 --horizon 32 --batches 4 --epochs 3 \
      --threads 16 --report 10 --save 40 --substeps 6
    ;;
  train)
    # A unique directory prevents overwriting existing experiments.
    out="runs/curb_$(date +%Y%m%d_%H%M%S)"
    echo "Saving to $out"
    exec "$PY" -u train.py --out "$out" --base base.npz --resume seed.pt --finetune \
      --focus 4 --begin .73 --end 1.525 --adaptive --iters 3600 --seed 111 --anchor 48 \
      --gamma .975 --lam .96 --noise .87 --lr .00135 --envs 192 --horizon 36 --batches 4 \
      --epochs 3 --threads 23 --report 10 --save 50 --substeps 10
    ;;
  resume)
    "$PY" resume.py "$2" --iters "$3"
    ;;
  scratch)
    out="runs/fresh_$(date +%Y%m%d_%H%M%S)"
    echo "Saving to $out"
    shared=(--threads 24 --envs 256 --horizon 36 --batches 4 --epochs 3)
    "$PY" -u train.py --out "$out/drive" --iters 900 --ramp 870 --end 1.05 --seed 309 "${shared[@]}"
    "$PY" -u train.py --out "$out/jump" --resume "$out/drive/latest.pt" --finetune \
      --focus 1 --begin 1 --end 1 --iters 650 --seed 497 --noise 1.6 --lr .001 \
      --envs 144 --horizon 48 --batches 3 --epochs 4 --threads 20
    "$PY" -u train.py --out "$out/stairs" --base "$out/jump/policy.npz" \
      --focus 4 --begin .50 --end 1.525 --adaptive --iters 4000 --anchor 40 --lr .0012 \
      --gamma .975 --lam .96 --noise 1.05 --seed 547 --substeps 10 --threads 24 \
      --envs 192 --horizon 36 --batches 4 --epochs 3
    "$PY" benchmark.py "$out/stairs/policy.npz" --csv "$out/validation.csv"
    ;;
  *) echo "Usage: bash server.sh {check|train|mix|scratch|resume PATH TOTAL_ITERS}"; exit 2;;
esac
