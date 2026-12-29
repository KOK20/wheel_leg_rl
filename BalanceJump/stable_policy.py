"""PPO + PD. Inference uses only motor signals, IMU, command and option history."""
import json,re
from math import pi
from pathlib import Path
import numpy as np
from ppo.recovery import yaw
from ppo.turn import Steering
from reward_policy import RewardRecovery
from controllers import DualRobot as OriginalRobot

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'stable_study'
RUNS=ROOT/'stable_runs'

def parse(spec):
    if spec=='stable':
        spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    land,turn,gate=spec.split('.')
    if gate not in ('base','guard','firm'):raise ValueError(gate)
    paths={}
    for key,label in [('jump',land),('turn',turn)]:
        if label=='old':continue
        m=re.fullmatch('(damp|settle|brake|turn)([0-9]+)',label)
        if not m or (key=='turn')!=(m[1]=='turn'):raise ValueError(label)
        paths[key]=RUNS/m[1]/('actor_'+m[2]+'.npz')
    return paths,gate

class StableRecovery(RewardRecovery):
    def __init__(self,weights,gate):
        super().__init__()
        self.safety=gate
        self.post=Steering(weights) if weights else None

    def activate(self,p,s,a,b):
        # During commanded turns wheel speeds naturally diverge. Only inhibit
        # weak transient triggers; a strong strike still invokes the same options.
        if (self.safety!='base' and p.steering.active and self.age<0 and p.phase<0 and
                p.jump_tick<0 and .26<a[0]<=1.07 and not self.cool):
            scale=1. if self.safety=='guard' else 1.6
            if abs(a[23]-b[23])<.28*scale and b[10]-a[10]<.19*scale and a[4]>-.22*scale:
                p.cooldown=max(p.cooldown,1)
        contact=super().activate(p,s,a,b)
        if self.post and p.jump_tick==0:self.landing=285
        return contact

    def action(self,p,s,a,b,f,prev,common,contact):
        if not self.post or not self.landing or contact:
            return super().action(p,s,a,b,f,prev,common,contact)
        k=285-self.landing
        self.landing-=1
        if p.mode!='JUMP' and (p.mode!='DRIVE' or p.steering.active):return None
        err=(yaw(s)-self.origin+pi)%(2*pi)-pi
        net=self.land if k<65 else self.post
        out=net.action(common,a,b,p.speed,0.,s[5],.15*err,k)
        if k>68 and 'settle.0.weight' in net.w:
            x=np.empty(45,np.float32)
            x[:14],x[14:28]=(a[:14],b[:14]) if k<121 else (f[:14],prev[:14])
            x[28:41]=abs(a[14:]*net.input_gain)
            x[41:]=min(2.,abs(s[5]*.8)),min(2.,abs(err*6)),k/100.,x[23]
            gain=float(net.w['scale'])*min(1.,(k-68.)/17.)*min(1.,(285.-k)/34.)
            extra=gain*np.tanh(net.net('settle',x))
            out[:3]+=extra
            out[3:]+=extra
        return out

def install(robot,spec='stable'):
    paths,gate=parse(spec)
    robot.policy.recovery=StableRecovery(paths.get('jump'),gate)
    if 'turn' in paths:robot.policy.steering.arc=Steering(paths['turn'])

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        install(self)
