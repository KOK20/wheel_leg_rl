#!/usr/bin/env bash
# Reproduce the deployed branches. All outputs are separate from deployed files.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${RESPONSE_OUT:-runs/response_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
run_training() {
    local name="$1"
    shift
    python -u train_recovery.py --out "$out/$name" "$@" | tee "$out/$name.log"
}
run_training land --iters 400
run_training impact --edge 1 --iters 650 --noise .81
run_training slab --source "$out/impact/actor_150.npz" --edge 2 --threads 18 --iters 500 --noise .68 --seed 54622
run_training brace --source "$out/impact/actor_150.npz" --edge 3 --threads 18 --iters 500 --noise .7 --seed 54317
python -u impact_bank.py "$out/slab/actor_100.npz" "$out/brace/actor_350.npz" "$out/brace/actor_250.npz" "$out/impact/actor_150.npz" --jobs "${RESPONSE_JOBS:-16}" --file "$out/impact_bank.npz"
python -u train_selector.py --file "$out/impact_bank.npz" --out "$out/select"
python - "$out" <<'PY'
from pathlib import Path
import numpy as np, sys
p=Path(sys.argv[1])
d=p/'candidate'
d.mkdir(exist_ok=True)
np.savez(d/'touchdown.npz',**dict(np.load(p/'land/actor_350.npz')),roll_gain=1.45)
for src,name in [('slab/actor_100','split'),('brace/actor_350','brace'),('brace/actor_250','hook'),('impact/actor_150','skew'),('select/select_80','select')]:
    (d/(name+'.npz')).write_bytes((p/(src+'.npz')).read_bytes())
print('Saved candidates',d,'Deployed files unchanged.')
PY
if [[ "${EXPERIMENTAL:-0}" == 1 ]]; then
    run_training phase --source "$out/land/actor_100.npz" --advanced 1 --iters 350 --noise .53 --seed 29741
    run_training strong --source "$out/brace/actor_250.npz" --edge 5 --iters 400 --noise .52 --seed 34289 --lr .00031 --threads 22
    run_training finish --source "$out/brace/actor_350.npz" --edge 6 --iters 350 --noise .62 --seed 9512 --lr .00035 --threads 26
fi