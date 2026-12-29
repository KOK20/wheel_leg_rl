"""Sensor-only PPO + PD deployment for the support and landing reward experiment."""
import json,re
import numpy as np
from pathlib import Path
from math import pi
from controllers import DualRobot as OriginalRobot
from ppo.recovery import Recovery,yaw
from ppo.level import infer
from ppo.turn import Steering
from trained_2000 import configure as previous

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'reward_study'
RUNS=ROOT/'reward_final'

def actors(spec):
    if spec=='reward':spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    edge,landing=spec.split('.')
    for key,label in [('edge',edge),('landing',landing)]:
        if label=='old':continue
        part=re.fullmatch(r'(support|center|early|landing)([0-9]+)',label)
        if not part:raise ValueError(label)
        branch,it=part.groups()
        if (key=='landing')!=(branch=='landing'):raise ValueError(label)
        yield key,RUNS/branch/f'actor_{it}.npz'

class RewardRecovery(Recovery):
    def __init__(self,spec='reward'):
        super().__init__()
        previous(self)
        for key,path in actors(spec):
            net=Steering(path)
            if key=='landing':self.land=net
            else:self.pool[1]=self.pool[2]=net

    def action(self,p,s,a,b,f,prev,common,contact):
        variant=int(self.edge.w.get('variant',0))
        if not contact or variant not in (7,8):
            return super().action(p,s,a,b,f,prev,common,contact)
        stop,extend,start,gain=(39,64,48,1.32) if variant==8 else (45,74,60,1.02)
        net=p.special if self.age<stop else p.tuck if self.age<extend else p.stand
        err=(yaw(s)-self.origin+pi)%(2*pi)-pi
        out=self.edge.action(infer(net,a,b),a,b,p.speed,0.,s[5],.15*err)
        x=np.empty(45,np.float32)
        x[:14],x[14:28]=a[:14],b[:14]
        x[28:41]=abs(a[14:]*self.edge.input_gain)
        x[41:]=min(2.,abs(s[5]*.8)),min(2.,abs(err*6)),self.age/100.,x[23]
        extra=.39*np.tanh(self.edge.net('prior',x))
        ramp=max(0.,min(1.,(self.age-start)/12.))
        extra+=gain*ramp*np.tanh(self.edge.net('impact',x))
        out[:3]+=extra
        out[3:]+=extra
        self.bound=5.5
        self.age+=1
        if self.age>=166:
            self.age=-1
            self.cool=93
        return out

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.policy.recovery=RewardRecovery()

