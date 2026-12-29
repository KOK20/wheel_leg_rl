#!/usr/bin/env bash
# Development runs can start concurrently with training.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p reward_study
wait_actor(){
    for ((i=0; i<600; i++)); do
        if test -s "reward_final/$1/actor_$2.npz"; then return; fi
        sleep 2
    done
    exit 1
}
test_edges(){
    for k in 50 100 150 200 300 400 500; do
        for b in center early support; do wait_actor "$b" "$k";done
        local modes="support$k.old center$k.old early$k.old"
        if test "$k" = 50; then modes="ppo_2000 $modes";fi
        python -u reward_eval.py --jobs 25 --out "reward_study/screen$k.csv" --tasks angle single --seeds 318431 --modes $modes
    done
    local models
    models=$(python select_reward.py --shortlist)
    python -u reward_eval.py --jobs 38 --out reward_study/impact_dev.csv --tasks angle single --seeds 318533 318633 --modes $models
}
test_landing(){
    local group=0
    for k in 150 350 500; do
        wait_actor landing "$k"
        group=$((group+1))
        if test "$k" = 150;then modes='ppo_2000 old.landing50 old.landing100 old.landing150'
        elif test "$k" = 350;then modes='old.landing200 old.landing250 old.landing300 old.landing350'
        else modes='old.landing400 old.landing450 old.landing500';fi
        python -u reward_eval.py --jobs 22 --out "reward_study/jump$group.csv" --tasks jump --seeds 318431 318533 318633 --modes $modes
    done
}
test_edges & p1=$!
test_landing & p2=$!
wait "$p1"
wait "$p2"
echo SCREENED
