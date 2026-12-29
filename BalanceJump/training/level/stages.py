"""Roll out an impact policy from collected states and sample recovery starts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse
from multiprocessing import Pool
from sim import Simulation
from level import *
import mujoco as mj

def restore(s,row):
    d=s.d
    mj.mj_resetData(s.m,d)
    d.mocap_pos[0]=[row[1]+2,0,row[0]*.001-.04]
    d.qpos[:]=row[3:16]
    d.qvel[:]=row[16:28]
    d.ctrl[:]=row[28:34]
    mj.mj_forward(s.m,d)
    d.qacc_warmstart[:]=row[34:46]
    d.sensordata[:]=row[46:74]

def run(job):
    file, data, ticks = job
    s=Simulation(ROOT/'direct.npz')
    net=Policy(file)
    d=s.d
    result=[]; summary=[]
    for row in data:
        restore(s,row)
        v=row[2];last=row[74:101].astype('f')
        peak=0
        for k in range(ticks):
            a=encode(d.sensordata,v,0,0)
            mu=infer(net,a,last)
            d.ctrl[:]=np.tanh(np.r_[mu,mu].astype(float))*GEAR
            mj.mj_step(s.m,d,nstep=s.skip)
            peak=max(peak,abs(d.xmat[1,6]))
            last=a
            if s.fell():break
        dist=d.xpos[4,0]-row[1]
        height=d.xpos[4,2]-.03555-row[0]/1000
        ok=not s.fell() and dist>.008 and height>-.004 and abs(d.xmat[1,6])<.25
        summary.append([ok,float(s.fell()),peak,dist,height,d.qpos[7]])
        if not s.fell():
            result.append(np.r_[row[:3],d.qpos,d.qvel,d.ctrl,d.qacc_warmstart,d.sensordata,last])
    return np.array(summary),result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+')
    p.add_argument('--data',default='early.npy')
    p.add_argument('--out',default='')
    p.add_argument('--length',type=int,default=60)
    p.add_argument('--n',type=int,default=100)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--low',type=float,default=35.)
    args=p.parse_args()
    data=np.load(args.data,allow_pickle=False)
    data=data[data[:,0]>=args.low]
    data=data[np.random.default_rng(1843).permutation(len(data))[:args.n]]
    with Pool(args.workers) as pool:
        if args.out:
            res=pool.map(run,[(args.files[0],b,args.length) for b in np.array_split(data,args.workers)])
            np.save(args.out,np.array([row for _,rows in res for row in rows]))
            print('n=',len(data),np.vstack([b for b,_ in res]).mean(0))
        else:
            for name,(summary,_) in zip(args.files,pool.map(run,[(f,data,args.length) for f in args.files])):
                print(name,np.round(summary.mean(0),3),flush=True)
