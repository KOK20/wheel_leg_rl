"""Left/right PPO options for a split impact and for touchdown. No world state."""
from math import atan2, pi
import numpy as np
from pathlib import Path
from .policy import ROOT, Policy
from .turn import Steering

def contact_features(a,b):
    # Sign-invariant onset. No height, trial index or hit flag enters the network.
    v=max(.32,abs(float(b[10])))
    return np.array([a[0],b[10],(b[10]-a[10])/v,abs(a[23]-b[23])/v,
                     a[4]/v,a[5]/v,abs(a[18])/v,(a[3]-b[3])/v,
                     abs(a[16]-b[16])/v,abs(a[17]-b[17])/v,
                     abs(a[21]-b[21])/v,abs(a[22]-b[22])/v,
                     (a[10]-abs(a[23]))/v],dtype=np.float32)

def yaw(s):
    w,x,y,z=s[6:10]
    return atan2(2*(w*z+x*y),1.-2*(y*y+z*z))

class Recovery:
    def __init__(self,landing=ROOT/'touchdown.npz',edge=ROOT/'select.npz'):
        self.land=Steering(landing) if landing else None
        if self.land:self.land.input_gain[[1,2,4]]*=float(self.land.w.get('roll_gain',1.))
        self.gate=Policy(edge) if edge and Path(edge).stem.startswith('select') else None
        if self.gate:
            self.pool=[Steering(ROOT/(name+'.npz')) for name in ('split','brace','hook','skew')]
            self.edge=self.pool[0]
        else:self.edge=Steering(edge) if edge else None
        self.task=int(self.edge.w.get("task",1)) if self.edge else 0
        self.reset()

    def reset(self):
        self.age=-1
        self.landing=0
        self.origin=0.
        self.speed=0.
        self.contacts=0
        self.choices=[]
        self.cool=0
        self.bound=None

    def activate(self,p,s,a,b):
        self.bound=None
        self.cool=max(0,self.cool-1)
        if p.jump_tick==0:
            self.cool=0
            self.landing=235
            self.origin=yaw(s)
            self.age=-1
        if p.jump_tick>=0 or p.phase>=0:return False
        if self.age>=0:return True
        if not self.edge or self.cool or p.cooldown or self.landing>45 or not .26<a[0]<=1.07:return False
        # Common retardation alone cannot distinguish a symmetric step from a
        # one-sided strike. Compare the innovation of the two rim velocities.
        split=abs(a[23]-b[23])
        braking=a[4]<-.11 or b[10]-a[10]>.115
        asymmetric=split>.005 or abs(a[16]-b[16])>.008
        if not ((braking and asymmetric) or split>.18):return False
        if self.gate:
            x=contact_features(a,b)
            x=np.clip((x-self.gate.w['mean'])/self.gate.w['scale'],-4,4)
            idx=int(self.gate.net('gate',x).argmax())
            self.edge=self.pool[idx]
            self.task=int(self.edge.w.get('task',1))
            self.choices=[idx]
        self.age=0
        self.contacts+=1
        self.origin=p.straight.origin if p.straight.ready else yaw(s)
        self.speed=float(a[0])
        self.landing=0
        return True

    def action(self,p,s,a,b,f,prev,common,contact):
        err=(yaw(s)-self.origin+pi)%(2*pi)-pi
        if contact:
            raw=self.task in (3,6)
            if raw:
                from .level import infer
                stop,extend=(45,74) if self.task==6 else (57,89)
                net=p.special if self.age<stop else p.tuck if self.age<extend else p.stand
                common=infer(net,a,b)
            out=self.edge.action(common,a,b,p.speed,0.,s[5],.15*err)
            x=np.empty(45,np.float32)
            x[:14],x[14:28]=(a[:14],b[:14]) if raw else (f[:14],prev[:14])
            x[28:41]=abs(a[14:]*self.edge.input_gain)
            x[41:]=min(2.,abs(s[5]*.8)),min(2.,abs(err*6)),self.age/100.,x[23]
            extra=(.39 if raw else .64)*np.tanh(self.edge.net('impact',x))
            out[:3]+=extra
            out[3:]+=extra
            self.bound=5.5
            self.age+=1
            if self.age>={1:100,2:170,3:158,6:166}[self.task]:
                self.age=-1
                self.cool=93
            return out
        if self.cool and p.mode=='DRIVE' and not p.steering.active:
            if p.straight.ready:p.straight.origin=self.origin
            return self.edge.action(common,a,b,p.speed,0.,s[5],.15*err)
        if self.cool and p.mode=="DRIVE":
            self.bound=5.5
        if self.landing:
            self.landing-=1
            if self.land and (p.mode=='JUMP' or (p.mode=='DRIVE' and not p.steering.active)):
                return self.land.action(common,a,b,p.speed,0.,s[5],.15*err,234-self.landing)
        return None

