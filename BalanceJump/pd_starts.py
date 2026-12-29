"""Offline reset data for PD-in-the-loop PPO. The policy sees only 28 sensors."""
from multiprocessing import Pool
import argparse
import numpy as np
from controllers import DualRobot


def collect(seed):
    rng=np.random.default_rng(seed)
    r=DualRobot(controller='ppo_pd')
    rows=[]
    for i in range(32):
        step=i>=5
        h=int(rng.integers(25,35)) if step else 0
        v=(rng.uniform(1.,1.5) if i%2 else 1.5) if step else rng.uniform(-1.5,1.5)
        if i==0:v=r.drive_command(0)
        r.set_step(h,gap=rng.uniform(.29,1.25) if h else None)
        r.fast=True
        if step and i%3:
            r.target_v=r.drive_command(0)
            for _ in range(180):
                r.step()
        r.target_v=v
        for _ in range(410 if step else int(rng.integers(168,350))):
            r.step()
            if r.policy.mode=='DIRECT':break
        if step and r.policy.mode!='DIRECT':continue
        d=r.d
        rows.append(np.r_[h,r.edge,v,d.qpos,d.qvel,d.ctrl,d.qacc_warmstart,
                          d.sensordata,r.policy.last])
    return np.array(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=24)
    args=p.parse_args()
    with Pool(args.jobs) as pool:
        rows=np.vstack(pool.map(collect,range(18400,18448)))
    print(rows.shape)
    np.save('pd_starts.npy',rows[rows[:,0]==0])
    np.save('pd_hits.npy',rows[rows[:,0]>0])
