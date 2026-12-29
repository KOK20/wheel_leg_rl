"""Collect identical impact states for two one-decision PPO actions, in MuJoCo."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import copy
import math
import numpy as np
import mujoco as mj
from controllers import DualRobot


def rollout(r, high):
    p = r.policy
    p.gate_threshold = -1e6 if high else 1e6
    peak, yaw = 0., 0.
    for _ in range(267):
        r.step()
        peak = max(peak, abs(r.pitch))
        yaw = max(yaw, abs(r.yaw))
        if r.d.xmat[1,8] < .50:
            break
    ok = (r.d.qpos[0] > r.edge+.10 and all(r.top) and abs(r.pitch)<.16 and
          abs(r.roll)<.11 and yaw<.36 and not r.d.warning.number.any())
    if not ok:
        return -3.
    # Prefer direct rolling where both actions work; penalize loss of balance first.
    return 2. - .4*peak - .25*yaw - .24*high


def impact(seed):
    rng=np.random.default_rng(seed)
    h = int(rng.integers(25,61) if seed%4==0 else rng.integers(28,40))
    gap = rng.uniform(.50,1.30)
    v = float(rng.choice([.6,1.,rng.uniform(.56,1.24),rng.uniform(.61,1.5)]))
    r=DualRobot(controller='ppo_pd')
    r.set_step(h,gap=gap)
    r.fast=True
    r.target_v=v
    while r.policy.mode!='DIRECT':
        r.step()
        if r.d.time>3.8:
            return None
    d,p=r.d,r.policy
    state = np.concatenate(([h,r.edge,v,p.speed],d.qpos,d.qvel,d.ctrl,
                            d.qacc_warmstart,d.sensordata,p.last))
    alt=copy.deepcopy(r)
    r.step()
    x=np.concatenate([a[:14] for a in p.history])
    if len(x)!=42:
        return None
    lo=rollout(copy.deepcopy(alt),False)
    hi=rollout(alt,True)
    return state,x,[lo,hi],p.score


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=32)
    parser.add_argument('--seed',type=int,default=172901)
    parser.add_argument('--count',type=int,default=3000)
    parser.add_argument('--out',default='impacts.npz')
    args=parser.parse_args()
    rows=[]
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,row in enumerate(pool.map(impact,range(args.seed,args.seed+args.count)),1):
            if row is not None:
                rows.append(row)
            if i%250==0:print(i,len(rows),flush=True)
    state,x,rewards,score=map(np.array,zip(*rows))
    np.savez_compressed(args.out,state=state,x=x,rewards=rewards,score=score)
    print('Impact snapshots',state.shape, 'success by action',(rewards>0).mean(axis=0))
