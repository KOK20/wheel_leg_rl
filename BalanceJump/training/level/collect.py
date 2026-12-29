"""Training snapshots, never read at inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from multiprocessing import Pool
from sim import Simulation
from level import Level
import argparse

def batch(job):
    seed,count,window,edge_cases=job
    rng=np.random.default_rng(seed)
    sim=Simulation('direct.npz')
    sim.actor=p=Level(expert=None)
    result=[]
    for _ in range(count):
        h=rng.choice([rng.uniform(22,34.95),rng.uniform(35,60),rng.uniform(33,37)])
        if edge_cases:
            h=rng.choice([rng.uniform(33.3,34.97),rng.uniform(34.3,35.5),35.,35.,34.])
        edge=rng.uniform(.16,1.08)
        v=rng.uniform(.53,1.55)
        sim.reset(h,edge,rng.uniform(-.014,.014),rng.uniform(-.125,.125))
        for i in range(455):
            sim.tick(v,0,False)
            if p.phase==window:
                d=sim.d
                result.append(np.r_[h,edge,v,d.qpos,d.qvel,d.ctrl,d.qacc_warmstart,d.sensordata,p.last,
                                    np.array(p.history)[:,:14].ravel()])
                break
    return np.array(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--count',type=int,default=120)
    parser.add_argument('--window',type=int,default=1)
    parser.add_argument('--output',default='early.npy')
    parser.add_argument('--edge-cases',action='store_true')
    a=parser.parse_args()
    with Pool(a.workers) as pool:
        start=9215 if a.edge_cases else 43510
        data=np.vstack(pool.map(batch,[(start+i,a.count,a.window,a.edge_cases) for i in range(a.workers)]))
    print(data.shape,'of',a.count*a.workers,flush=True)
    np.save(a.output,data)
