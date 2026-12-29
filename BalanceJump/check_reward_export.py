"""Check the NumPy runtime against the deterministic PyTorch actor across all phases."""
from types import SimpleNamespace
import numpy as np
import torch
from reward_policy import RUNS,RewardRecovery
from train_reward import Reflex
from ppo.level import Level

def check(name,iteration=500):
    path=RUNS/name/'latest.pt'
    rec=torch.load(path,map_location='cpu',weights_only=True)
    cfg=SimpleNamespace(**rec['config'])
    actor=Reflex(cfg)
    actor.load_state_dict(rec['model'])
    assert rec['iteration']==iteration
    actor.eval()
    phase=cfg.edge
    policy=Level()
    obj=RewardRecovery((name+str(iteration)+'.old') if phase else ('old.landing'+str(iteration)))
    obj.edge=obj.pool[1]
    obj.task=6
    obj.age=0  # contact has just been latched by Recovery.activate
    rng=np.random.default_rng(275532)
    length=166 if phase else 121
    batch=[]
    samples=[]
    for k in range(length):
        a,b=rng.normal(0.,.25,(2,27)).astype(np.float32)
        a[0]=b[0]=rng.uniform(.59,1.)
        a[1]=b[1]=0.
        a[14]=b[14]=0.
        gyroz=float(rng.uniform(-3.,3.))
        speed=float(rng.uniform(.60,.94))
        heading=float(rng.uniform(-.6,.6))
        s=np.zeros(28)
        s[[5,6,9]]=[gyroz,np.cos(.5*heading),np.sin(.5*heading)]
        gain=(obj.edge if phase else obj.land).input_gain
        batch.append(np.r_[a[:14],b[:14],a[14:]*gain,b[14:]*gain,
                           np.clip(-.8*gyroz,-2,2),a[10]*gyroz*.5,speed*gyroz*.5,np.clip(6*heading,-2,2),k])
        samples.append((s,a,b,speed,heading))
    x=torch.tensor(np.stack(batch),dtype=torch.float32)
    with torch.no_grad():cmd=actor.command(x,actor(x)).numpy()
    delta=[]
    for k,(s,a,b,speed,heading) in enumerate(samples):
        common=cmd[k,3:6].astype(float)
        diff=np.tanh(cmd[k,:3].astype(float))*actor.gain
        expected=np.clip(np.r_[common+diff,common-diff],-1.,1.)
        if phase:
            policy.speed=speed
            estimate=obj.action(policy,s,a,b,None,None,None,True)
            expected+=np.tile(cmd[k,6:],2)
        else:
            # Only the differential landing actor is retrained.
            prior=np.arctanh(np.clip(common,-.99999999,.99999999))
            estimate=obj.land.action(prior,a,b,speed,0.,s[5],.15*heading,k)
        delta.append(float(np.max(abs(estimate-expected))))
    print(name,'frames',length,'max_abs',max(delta))
    assert max(delta)<2e-5

if __name__=='__main__':
    torch.set_num_threads(1)
    for branch in ['support','center','early','landing']:check(branch)

