"""Paired PPO policies for turn impacts and straight obstacle recovery."""
import json,re
from functools import lru_cache
import numpy as np
from pass_policy import ROOT,OriginalRobot,Response,resolve as prior,install as previous
from pass_choice import actor,predict
from ppo.turn import Steering
from ppo.recovery import yaw

STUDY=ROOT/'summit_study'
RUNS=ROOT/'summit_runs'
ARMS=('prior','roll','support','gentle','resume','line','split')
@lru_cache(None)
def weights(kind,num):
    with np.load(RUNS/kind/f'actor_{num}.npz') as z:return dict(z)

def resolve(spec):
    if spec=='summit':spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    x,y=map(int,spec.split('.'))
    if not all(0<=v<=2000 and v%100==0 for v in (x,y)):raise ValueError(spec)
    return x,y

class Adapt(Response):
    def __init__(self,edge=0,motion=0):
        files,gate=prior('pass')
        super().__init__(files,gate)
        if edge:self.decision.net=weights('edge',edge)
        self.motion=weights('motion',motion) if motion else None

    def reset(self):
        super().reset()
        self.fixed=self.first=self.obs=self.arm=None
        self.capture=False

    def activate(self,p,s,a,b):
        contact=super().activate(p,s,a,b)
        if not contact:return False
        if self.age==0:
            self.first=self.obs=self.arm=None
            if self.turning and (self.motion is not None or self.capture):
                self.sign=1 if a[23]>=b[23] else -1
                self.first=np.r_[b[:14],self.sign*b[14:],a[:14],self.sign*a[14:],
                                self.sign*s[5],self.sign*np.sin(yaw(s)-self.origin),
                                np.eye(4)[self.choices[-1]]]
        if self.age==1 and self.first is not None and self.arm is None:
            self.obs=np.r_[self.first,a[:14],self.sign*a[14:],self.sign*s[5],
                           self.sign*np.sin(yaw(s)-self.origin)].astype('f')
            self.arm=self.fixed if self.fixed is not None else predict(self.motion,self.obs) if self.motion else 0
            self.fixed=None
            choice=ARMS[self.arm]
            if choice=='resume':
                self.age=-1
                self.cool=0
                p.cooldown=42
                return False
            if choice=='support':self.edge=self.pool[1]
            if choice=='line':self.edge=actor('line100')
            if choice=='split':self.edge=self.pool[0]
            if choice=='gentle':self.edge=self.gentle
            if choice=='roll':self.edge=self.pool[3]
            self.task=int(self.edge.w.get('task',1))
        return True

def install(r,spec):
    if spec=='pass':return previous(r,'pass')
    edge,motion=resolve(spec)
    r.policy.recovery=Adapt(edge,motion)
    r.policy.steering.arc=Steering(ROOT/'stable_runs/turn/actor_300.npz')

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        install(self,'summit')
