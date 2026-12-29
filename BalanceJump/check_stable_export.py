"""Compare the actual NumPy recovery and wheel/leg PD adaptation to Torch at 285 policy ticks."""
from types import SimpleNamespace
import numpy as np
import torch
from stable_policy import RUNS,StableRecovery
from train_stable_jump import Reflex
from ppo.level import Level
from ppo.policy import Policy,ROOT

def check(name):
    rec=torch.load(RUNS/name/'latest.pt',map_location='cpu',weights_only=True)
    actor=Reflex(SimpleNamespace(**rec['config']))
    actor.load_state_dict(rec['model'])
    actor.eval()
    policy=Level()
    pd=Policy(ROOT/'pd_jump.npz')
    obj=StableRecovery(RUNS/name/('actor_%s.npz'%rec['iteration']),'base')
    obj.landing=285
    rng=np.random.default_rng(969413)
    batch=[];samples=[]
    for k in range(285):
        a,b=rng.normal(0.,.25,(2,27)).astype(np.float32)
        a[0]=b[0]=rng.uniform(-.82,.85)
        a[1]=b[1]=0.
        a[14]=b[14]=0.
        gyroz=float(rng.uniform(-3.,3.))
        speed=float(rng.uniform(-.68,.94))
        heading=float(rng.uniform(-.6,.6))
        s=np.zeros(28)
        s[[5,6,9]]=[gyroz,np.cos(.5*heading),np.sin(.5*heading)]
        gain=obj.post.input_gain
        batch.append(np.r_[a[:14],b[:14],a[14:]*gain,b[14:]*gain,
                        np.clip(-.8*gyroz,-2,2),a[10]*gyroz*.5,speed*gyroz*.5,np.clip(6*heading,-2,2),k])
        samples.append((s,a,b,speed))
    x=torch.tensor(np.stack(batch),dtype=torch.float32)
    with torch.no_grad():cmd=actor.command(x,actor(x)).numpy()
    delta=[]
    for k,(s,a,b,speed) in enumerate(samples):
        common=cmd[k,3:6].astype(float)
        diff=np.tanh(cmd[k,:3].astype(float))*actor.gain
        want=np.clip(np.r_[common+diff,common-diff],-1.,1.)+np.tile(cmd[k,6:],2)
        policy.mode='JUMP' if k<121 else 'DRIVE'
        policy.speed=speed
        base=policy.jump_actor.predict(k,a,b) if k<121 else policy.drive.net('drive',np.r_[a[:14],b[:14]])
        got=obj.action(policy,s,a,b,a,b,base,False)
        if k<121:
            features=np.r_[policy.jump_actor.features,k/121.,.5*(got[:3]+got[3:])].astype(np.float32)
            got+=np.tile(.70*np.tanh(pd.net('adapt',features)),2)
        delta.append(float(np.max(abs(got-want))))
    print(name,'checked',len(delta),'frames, maximum absolute action error',max(delta))
    assert max(delta)<2.e-5
if __name__=='__main__':
    torch.set_num_threads(1)
    for n in ('damp','settle','brake'):check(n)
