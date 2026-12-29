"""Sample initial states for the launch and landing policy using only the PPO crouch."""
from multiprocessing import Pool
import sys
import numpy as np
import mujoco as mj
from sim import Simulation
from jump import JumpActor

def run(job):
    rows,path,apex=job
    s=Simulation(jumper=None)
    s.actor.jump_actor=JumpActor(path,122,6.,'crouch.npz',24,14) if apex else JumpActor(path,length=24)
    d=s.d
    output=[]
    for row in rows:
        s.reset()
        d.qpos[:]=row[3:16]
        d.qvel[:]=row[16:28]
        d.ctrl[:]=row[28:34]
        mj.mj_forward(s.m,d)
        z=d.subtree_com[1,2]
        d.qacc_warmstart[:]=row[34:46]
        d.sensordata[:]=row[46:74]
        s.actor.last=row[74:101].astype(np.float32)
        s.actor.speed=row[2]
        for i in range(apex if apex else 24):
            s.tick(row[2],0,i==0)
        output.append(np.r_[0,z,row[2],d.qpos,d.qvel,d.ctrl,d.qacc_warmstart,d.sensordata,s.actor.last])
    return output
if __name__=='__main__':
    data=np.load('flat_start.npy')
    apex=int(sys.argv[sys.argv.index('--apex')+1]) if '--apex' in sys.argv else 0
    with Pool(12) as pool:
        out=np.vstack(pool.map(run,[(batch,sys.argv[1],apex) for batch in np.array_split(data,12)]))
    print(out.shape)
    np.save('apex.npy' if apex else 'loaded.npy',out)
