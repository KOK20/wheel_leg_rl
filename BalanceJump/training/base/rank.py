"""Offline PPO checkpoint triage, with a fixed validation split and the trained yaw head."""
import os,sys,argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
from multiprocessing import Pool
from evaluate import trial, Simulation

def score(job):
    weights,turn=job
    sim=Simulation(weights)
    with np.load(turn,allow_pickle=False) as f:
        sim.actor.w.update({key:f[key] for key in f if key.startswith('turn.')})
    rng=np.random.default_rng(4461)
    def sample(kind,v,h=0):
        return trial(sim,kind,v,h,rng,0)
    stop=sample('flat',0.)
    if stop['v_mae']>.095 or stop['fell']:return
    flat=[sample('flat',v) for v in (.6,-.6,1.,1.5,-1.5)]
    if not all(x['ok'] for x in flat):return
    if not all(sample(kind,v)['ok'] for kind,v in [('turn',1.),('switch',0.),('jump',0.),('jump',.8),('jump',-.6)]):return
    nums=[]
    for h in (25,30,32,35,40,45,50,60):
        nums.append(sum(sample('step',v,h)['ok'] for v in (.7,1.1,1.5)))
    err=np.mean([x['v_mae'] for x in flat])
    print(weights, 'zero=%.3f mae=%.3f'%(stop['v_mae'],err),*nums,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path,nargs='+')
    p.add_argument('--turn',default='policy.npz')
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    print('actor zero v_mae 25 30 32 35 40 45 50 60',flush=True)
    with Pool(a.workers) as pool:
        pool.map(score,[(f,a.turn) for f in a.weights])
