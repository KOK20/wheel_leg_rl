"""Sensor-only reference frame and PPO inference."""
import numpy as np
from .policy import ROOT, Policy, encode
from .jump import JumpActor
from .turn import Turning
from .straight import Straight
from .recovery import Recovery

def project(a, sensors, offset):
    # Rotate the PPO input frame about the hip, with the inverse joint-coordinate shift.
    f=a.copy()
    si,co=np.sin(offset),np.cos(offset)
    f[2]=3*np.sin(np.arcsin(np.clip(a[2]/3,-1.,1.))+offset)
    f[6]-=3*offset
    f[4]=np.clip((sensors[0]*co-sensors[2]*si)/65,-4,4)
    f[5]=np.clip((sensors[0]*si+sensors[2]*co-9.80665)/65,-4,4)
    return f

def infer(net,f,b):
    main=np.concatenate((f[:14],b[:14]))
    common=net.net('drive',main)
    if 'mix.0.weight' in net.w:
        low=net.net('adapt',main)
        common+=low+(net.net('parallel',main)-low)/(1+np.exp(-net.net('mix',main)))
    elif 'adapt.0.weight' in net.w:
        common+=net.net('adapt',main)
    if f[1] and 'jump.0.weight' in net.w:
        common+=net.net('jump',main)
    return common

def hit(a,b):
    return (a[0]>.1 and b[10]>.23 and a[4]<-.145 and
            (b[10]-a[10]>.085 or a[3]-b[3]>.035))

def predict(gate,observations):
    x=np.clip((np.concatenate([f[:14] for f in observations])-gate['mean'])/gate['scale'],-7,7).astype(np.float32)
    for k in ('0','2','4'):
        x=gate[k+'.weight']@x+gate[k+'.bias']
        if k!='4':x=x/(1+np.exp(-np.clip(x,-60,60)))
    return float(x[0])

class Level:
    def __init__(self,expert=ROOT/'fold.npz',gate=ROOT/'gate2.npz',length=69,
                 recover=ROOT/'lift.npz',low=ROOT/'rolling.npz',direct_time=50,
                 jumper=ROOT/'landing.npz', steering=True):
        self.steering=Turning() if steering else None
        self.straight=Straight() if steering else None
        self.recovery=Recovery() if steering and expert else None
        self.jump_actor=JumpActor.release(jumper) if jumper is not None else None
        self.drive=Policy(ROOT/'base.npz')
        self.direct=Policy(ROOT/'direct.npz')
        self.special=Policy(expert) if expert else None
        self.tuck=Policy(ROOT/'tuck.npz') if expert else None
        self.stand=Policy(recover) if expert else None
        self.roll=Policy(low) if expert else None
        self.gentle=Policy(ROOT/'through.npz') if expert else None
        self.quick=Policy(ROOT/'fast.npz') if expert else None
        self.fast_time=53
        self.direct_time=direct_time
        self.gate=dict(np.load(gate,allow_pickle=False)) if self.special else None
        self.length=length
        self.rim_limit=None
        self.gate_threshold=-46.
        self.gate_slope=90.
        self.fast_threshold=1.0
        self.reset()

    def reset(self):
        if self.recovery:self.recovery.reset()
        if self.steering is not None:
            self.steering.reset()
            self.straight.reset()
        self.jump_tick=-1
        self.jump_held=False
        self.jump_lock=0
        self.jump_speed=0.
        self.speed=0.
        self.last=None
        self.prev=None
        self.phase=-1
        self.cooldown=0
        self.history=[]
        self.mode='DRIVE'
        self.high=False
        self.fast=False
        self.slow=False
        self.hard=False
        self.triggers=0
        self.impacts=0
        self.score=None

    def action(self,sensors,speed=0.,yaw_rate=0.,jump=False):
        """One decision in the policy's mirrored, dimensionless action coordinates."""
        if self.recovery and self.recovery.age>=0:
            speed=self.recovery.speed
            yaw_rate=0.
            jump=False
        if self.jump_actor is not None:
            self.jump_lock=max(0,self.jump_lock-1)
            if jump and not self.jump_held and not self.jump_lock and self.phase<0:
                self.jump_tick=0
                self.jump_lock=self.jump_actor.length+44
                # A key release in flight must not select a different launch/landing pair.
                prev_cmd=float(self.last[0]) if self.last is not None else 0.
                self.jump_speed=prev_cmd if abs(self.speed-prev_cmd)<.015 else self.speed
            self.jump_held=bool(jump)
            jump=False
            if self.jump_tick>=0:
                speed=self.jump_speed
                yaw_rate=0.
        if self.steering is not None:
            if self.jump_tick>=0 or self.phase>=0:
                self.steering.reset()
                yaw_rate=0.
            else:
                speed,yaw_rate=self.steering.commands(speed,yaw_rate,self.speed,sensors)
        self.speed+=.041*(speed-self.speed)
        offset=.067+.13*self.speed+.025*min(0.,self.speed)**2
        a=encode(sensors,speed,yaw_rate,jump)
        f=project(a,sensors,offset)
        b=self.prev if self.prev is not None else f
        last=self.last if self.last is not None else a
        self.cooldown=max(0,self.cooldown-1)
        if jump:self.cooldown=65
        if self.jump_tick>=0:self.cooldown=12
        contact=self.recovery and self.recovery.activate(self,sensors,a,last)
        if contact:
            self.steering.reset()
            self.cooldown=10
            self.straight.reset()
        if (self.phase<0 and not self.cooldown and hit(a,last)
                and (self.straight is None or self.straight.timer<0)):
            self.phase=0
            self.history=[last.copy()]
            self.high=False
            self.fast=self.slow=self.hard=False
            self.impacts+=1
        if self.jump_tick>=0:
            self.mode='JUMP'
            self.jump_frame=self.jump_tick
            common=self.jump_actor.predict(self.jump_tick,a,last)
            self.jump_tick+=1
            if self.jump_tick>=self.jump_actor.length:self.jump_tick=-1
        elif self.phase>=0:
            if self.phase<=1 or not self.special:
                self.history.append(a.copy())
            if self.phase==1 and self.special:
                self.score=predict(self.gate,self.history)
                # The PD inner loop attenuates the measured impulse at lower
                # approach commands. Use the held command, never scene state.
                threshold=self.gate_threshold-self.gate_slope*np.clip(1.3-speed,0.,.45)
                self.high=self.score>threshold
                # A stronger impact can call for more compliance while still rolling.
                self.hard=not self.high and self.score>-82.
                self.fast=not self.high and (speed>self.fast_threshold or (self.hard and speed>.91))
                self.slow=not self.high and speed<.81
                self.triggers+=int(self.high)
            if self.phase==0 or not self.special:
                self.mode='DIRECT'
                common=infer(self.direct,f,b)
            elif not self.high:
                self.mode='ROLL'
                self.roll_frame=self.phase-1
                rolling=self.gentle if self.slow else self.quick if self.fast else self.roll
                common=infer(rolling,a,last)
            elif self.phase<=57:
                self.mode='SUPPORT'
                common=infer(self.special,a,last)
            elif self.phase<=89:
                self.mode='TUCK'
                common=infer(self.tuck,a,last)
            else:
                self.mode='RISE'
                common=infer(self.stand,a,last)
            self.contact_frame=self.phase-1
            self.phase+=1
            end=90+self.length if self.high else 1+(self.fast_time if self.fast else self.direct_time)
            if self.phase>=end:
                self.phase=-1
                self.cooldown=50
        else:
            self.mode='JUMP' if jump else 'DRIVE'
            common=infer(self.drive,f,b)
        if self.straight is not None:
            # The high-speed actor keeps its original fast-roll recovery.
            # This selects a policy only; no speed request is clamped here.
            if self.jump_lock or self.mode=='JUMP' or self.steering.active or not .3<=speed<=1.:
                self.straight.reset()
            else:
                self.straight.observe(sensors, self.mode=='DRIVE' and not self.cooldown)
        self.prev=f
        self.last=a
        if self.recovery:
            option=self.recovery.action(self,sensors,a,last,f,b,common,contact)
            if option is not None:return option
        if self.mode=='DRIVE' and self.steering is not None and self.steering.active:
            return self.steering.actor.action(common,a,last,self.speed,yaw_rate,sensors[5])
        if self.straight is not None and self.straight.ready:
            if self.mode=='DRIVE':
                return self.straight.action(common,a,last,self.speed,sensors,f,b)
            return self.straight.impact(common,a,last,self.speed,sensors,
                                        self.mode,self.contact_frame,self.fast)
        diff=self.direct.net('turn',np.concatenate([a[14:],last[14:]]))
        return np.tanh(np.r_[common+diff,common-diff].astype(float))

    def rim_bound(self):
        if self.recovery and self.recovery.bound:return self.recovery.bound
        if self.mode=='JUMP' and self.jump_actor is not None:
            return self.jump_actor.rim
        if self.mode in ('SUPPORT','TUCK','RISE','ROLL'):
            return self.rim_limit or (5. if self.high else 17. if self.slow else
                                      8. if self.fast and not self.hard else 11.)
        return None
