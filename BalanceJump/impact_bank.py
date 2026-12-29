"""Collect paired closed-loop rewards on training-only impulses for a discrete PPO selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import random
import numpy as np
from recovery_eval import Strip,Crossing,DualRobot,Recovery
from ppo.recovery import contact_features

class Sample(Recovery):
    def activate(self,p,s,a,b):
        onset=self.age<0
        ok=super().activate(p,s,a,b)
        if onset and ok and not hasattr(self,'features'):
            self.features=contact_features(a,b)
        return ok

def episode(args):
    seed,kind,i,path=args
    r=DualRobot(course=Strip(seed,kind,i))
    test=Crossing(r,'ppo_pd',i)
    opt=Sample(None,path)
    r.policy.recovery=opt
    while not test.tick():pass
    assert test.status!='warning'
    reward=3.25*(test.status=='pass_ok')-1.85*(test.status=='fall')
    reward-=.72*min(1.,test.max_y/.5)+.85*min(1.,test.max_tilt/40.)
    reward-=.4*min(2.,test.row()['yaw_rmse'])+.42*min(2.,r.work_j/16.)
    reward+=.9*min(1.,test.last[0]/test.finish)
    return getattr(opt,'features',None),reward,int(test.status=='pass_ok')

def bank(paths,n,seed,jobs,file):
    rng=random.Random(seed)
    cases=[(rng.randrange(100000,9000000),rng.choice(['angle','single']),i%8) for i in range(n)]
    obs=[];rewards=[];scores=[]
    with ProcessPoolExecutor(jobs) as pool:
        runs=iter(pool.map(episode,[(s,k,i,p) for s,k,i in cases for p in paths]))
        for j in range(n):
            vals=[next(runs) for _ in paths]
            if vals[0][0] is not None:
                assert all(np.allclose(o,vals[0][0]) for o,_,_ in vals)
                obs.append(vals[0][0])
                rewards.append([v for _,v,_ in vals])
                scores.append([t for _,_,t in vals])
            if not (j+1)%32:print(j+1,n,flush=True)
    np.savez(file,x=np.asarray(obs,dtype='f'),r=np.asarray(rewards,dtype='f'),
             scores=np.array(scores),actors=paths,seed=seed)
    print('eligible',len(obs),'success',np.sum(scores,axis=0))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+')
    p.add_argument('--file',default='impact_bank.npz')
    p.add_argument('--n',type=int,default=384)
    p.add_argument('--jobs',type=int,default=20)
    p.add_argument('--seed',type=int,default=917047)
    args=p.parse_args()
    bank(**vars(args))