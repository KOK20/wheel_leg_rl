"""Screen independent PPO checkpoints on common recovery states; no runtime access."""
from multiprocessing import Pool
import argparse
import numpy as np
from stages import restore
from level import Level, Policy, ROOT
from sim import Simulation

def test(job):
    file,batch,high,n=job
    s=Simulation()
    p=s.actor
    if high:
        p.stand=Policy(file)
        p.length=n
    else:
        p.roll=Policy(file)
        p.direct_time=n+1  # Start after the classifier tick when screening a fixed branch.
    result=[]
    for row in batch:
        s.reset()
        restore(s,row)
        v=row[2];h=row[0]*.001
        p.phase=90 if high else 2
        p.last=row[74:101].astype(np.float32)
        p.prev=p.last.copy()
        p.speed=v;p.high=high
        d=s.d;ma=0;mv=0;mean=0
        for j in range(n+115):
            s.tick(v,0,False)
            angle=abs(d.xmat[1,6])
            ma=max(ma,angle)
            mean+=angle
            mv=max(mv,abs(d.qvel[8]*.03555))
            if s.fell():break
        ok=not s.fell() and d.xpos[4,0]-row[1]>.065 and abs(d.xpos[4,2]-h-.03555)<.002 and abs(d.xmat[1,6])<.16 and d.qpos[2]>h+.087
        result.append([ok,np.degrees(np.arcsin(np.clip(ma,0,1))),mean*57.3/(j+1),mv,abs(d.qvel[0]-v)])
    stats=np.array(result)
    good=stats[stats[:,0]>0]
    return str(file),n,stats[:,0].mean(),*(good.mean(0)[1:] if len(good) else [99]*4)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('files',nargs='+')
    q.add_argument('--low',action='store_true')
    q.add_argument('--lengths',nargs='+',type=int,default=[64])
    q.add_argument('--n',type=int,default=25)
    q.add_argument('--workers',type=int,default=14)
    a=q.parse_args()
    data=np.load('early.npy' if a.low else 'tucked.npy',allow_pickle=False)
    if a.low:data=data[(data[:,0]<35)&(data[:,0]>=25)]
    batch=data[np.random.default_rng(826).permutation(len(data))[:a.n]]
    jobs=[(name,batch,not a.low,n) for name in a.files for n in a.lengths]
    with Pool(a.workers) as pool:
        out=pool.map(test,jobs)
    print('actor ticks success peak_pitch mean_pitch peak_rim velocity_error')
    for file,n,*m in sorted(out,key=lambda row:-row[2]+.003*row[3]+.001*row[5]+.06*row[6])[:12]:
        print(file,n,*np.round(m,3))
