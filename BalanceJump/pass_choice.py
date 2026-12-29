"""Choose a recovery continuation using just five frames of proprioception."""
import numpy as np
from pathlib import Path
from functools import lru_cache
from ppo.turn import Steering
from ppo.recovery import yaw

HOME=Path(__file__).resolve().parent/'pass_runs'
# option -> (PPO actor, offset in the learned recovery sequence)
MENU=(('prior',0),('prior',7),('prior',-6),('line100',0),('line100',7),('line300',0),('line450',6),('yaw250',0))
@lru_cache(None)
def actor(tag):
    return Steering(HOME/('line' if tag.startswith('line') else 'yaw')/('actor_'+tag[-3:]+'.npz'))

@lru_cache(None)
def weights(name):
    with np.load(HOME/'choice'/('actor_'+name+'.npz')) as w:return dict(w)

def predict(w,obs):
    x=np.clip((obs-w['mean'])/w['std'],-4,4)
    for i in (0,2,4):
        x=w[str(i)+'.weight']@x+w[str(i)+'.bias']
        if i!=4:x=np.tanh(x)
    return int(np.argmax(x))

class Decision:
    def __init__(self,name):
        self.net=weights(name) if name else None
        self.reset()
    def reset(self):
        self.frames=[]
        self.index=None
        self.fixed=None
        self.obs=None
    def update(self,opt,s,a,b):
        if opt.turning or opt.age not in (0,10,24,38,49) or self.index is not None:return
        if opt.age==0:
            self.sign=1 if a[23]>=b[23] else -1
        if len(self.frames)!=(0,10,24,38,49).index(opt.age):return
        self.frames.append(np.r_[a[:14],self.sign*a[14:],self.sign*np.sin(yaw(s)-opt.origin)])
        if opt.age!=49:return
        self.obs=np.concatenate(self.frames).astype('f')
        self.index=self.fixed if self.fixed is not None else predict(self.net,self.obs)
        branch,offset=MENU[self.index]
        if branch!='prior':opt.edge=actor(branch)
        opt.age+=offset
