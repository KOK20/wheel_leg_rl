"""Warm up the drive policy on a flat floor and collect jump starts for PPO."""
import numpy as np
from multiprocessing import Pool
from sim import Simulation

def starts(seed):
    rng=np.random.default_rng(seed)
    sim=Simulation(jumper=None)
    rows=[]
    for j in range(52):
        v=rng.uniform(-1.5,1.5) if j%6 else 0.
        sim.reset(0,.55,rng.uniform(-.014,.014),rng.uniform(-.13,.13))
        for k in range(rng.integers(102,354)):
            sim.tick(v,0.,False)
        d=sim.d
        rows.append(np.r_[0,0,v,d.qpos,d.qvel,d.ctrl,d.qacc_warmstart,d.sensordata,sim.actor.last])
    return np.array(rows)
if __name__=='__main__':
    with Pool(20) as pool:
        rows=np.vstack(pool.map(starts,range(32002,32022)))
    print(rows.shape)
    np.save('flat_start.npy',rows)
