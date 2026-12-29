"""Shared operator and independent scoring for two-dimensional tasks."""
from math import acos, atan2, cos, degrees, hypot, pi, sin, sqrt
import random
import numpy as np
import mujoco as mj
from arena import RADIUS
from control import clip, wrap
from ppo.turn import Steering

COUNTS = dict(route=6, wind=6, track=4, push=6, jump=4)
NAMES = dict(route="Random Patrol", wind="Disturbed Patrol", track="Tracking", push="Push Recovery", jump="Jump & Land")
OUTCOME = dict(pass_ok="Pass", fall="Fall", edge="Out of Bounds", halt="Halt", warning="Numerical Warning",
               missed="Missed", timeout="Timeout", unstable="Unstable", error="Tracking Error", low="Low Clearance")


class Operator:
    """No position truth. Integrate the two measured rim speeds along the IMU yaw."""
    def __init__(self, seed, rep, speed=.85):
        rng=random.Random(f"patrol-v1/{seed}/{rep}")
        self.speed=speed
        self.angle=rng.uniform(-pi,pi)
        self.goals=[]
        a=self.angle+rng.uniform(-1.1,1.1)
        direction=rng.choice([-1,1])
        for j in range(3):
            radius=rng.uniform(2.1,3.55)
            self.goals.append((radius*cos(a),radius*sin(a)))
            a+=direction*rng.uniform(.85,1.65)
        self.x=self.y=0.
        self.index=0
        self.end=None

    def command(self,f,dt,t):
        v=clip(.5*sum(f.wheels),1.55)
        self.x+=dt*v*cos(f.yaw)
        self.y+=dt*v*sin(f.yaw)
        if self.end is not None or t<1.:return 0.,0.
        x,y=self.goals[self.index]
        dx,dy=x-self.x,y-self.y
        dist=hypot(dx,dy)
        if dist<.35:
            self.index+=1
            if self.index==len(self.goals):
                self.end=t
                return 0.,0.
            return self.command(f,0.,t)
        err=wrap(atan2(dy,dx)-f.yaw)
        yaw=clip(2.6*err,1.85) if abs(err)>.018 else 0.
        speed=min(self.speed,.75*dist)*max(0.,cos(err))**2
        return (speed if speed>.14 else 0.),yaw


def reference(rep,t):
    # A fixed-time operator trace independent of both controllers.
    sign=(-1)**rep
    v=.68+.13*(rep//2)
    for until,s,w in [(1.,0,0),(2.4,v,0),(4.3,v,1.40*sign),(5.2,v,0),
                      (6.6,v,-1.2*sign),(7.4,0,0),(8.5,-.60,.68*sign),
                      (9.3,0,0),(10.45,0,-2.1*sign)]:
        if t<until:return s,w
    return 0.,0.


class Mission:
    def __init__(self,r,mode,task="route",rep=0,speed=.85,actor=None):
        self.r,self.task,self.rep,self.mode=r,task,rep,mode
        self.pilot=Operator(r.course.seed,rep,speed)
        if task in ("wander","square"):
            rng=random.Random(f"wander/{r.course.seed}/{rep}")
            goals=[]
            x=y=0.
            while len(goals)<(500 if task=="wander" else 4):
                a,b=rng.uniform(-3.85,3.85),rng.uniform(-3.85,3.85)
                if hypot(a-x,b-y)>1.6:
                    goals.append((a,b))
                    x,y=a,b
            self.pilot.goals=goals
        r.pending="lqr" if mode=="lqr" else "ppo_pd"
        r.ppo_speed=1.
        r.reset()
        if actor is not None:
            assert r.using_pd
            r.policy.steering.arc=Steering(actor)
        assert r.controller==("lqr" if mode=="lqr" else "ppo_pd")
        r.measure_work=True
        self.dt=r.dt
        self.start_yaw=ang=self.pilot.angle
        r.d.qpos[3:7]=[cos(ang/2),0,0,sin(ang/2)]
        mj.mj_forward(r.m,r.d)
        r.observe()
        r.yaw_ref=r.yaw
        self.status=None
        self.reached=self.steps=self.accepted=0
        self.path=self.tilt2=self.v2=self.w2=self.max_tilt=self.peak=self.quiet=self.flight=self.longest=0.
        self.recovery=None
        self.last=(0.,0.)
        self.trail=[]
        self.force=0.
        self.limit=dict(route=25.,wind=25.,track=12.2,push=4.5,jump=5.25,square=40.,wander=float('inf'))[task]
        self.body=r.m.body("trunk").id
        self.hit_blocks=set()
        self.blocks={r.m.geom(f"obstacle{i}").id for i in range(len(r.course.blocks))}
        self.airborne=False

    def tick(self):
        r=self.r
        d=r.d
        task=self.task
        t=self.steps*self.dt
        v=w=0.
        if task in ("route","wind","wander","square"):
            v,w=self.pilot.command(r.feedback,self.dt,t)
        elif task=="track":
            v,w=reference(self.rep,t)
        elif task=="jump":
            v=(0.,.55,-.55,.8)[self.rep] if 1.<=t<3.40 else 0.
        r.target_turn=w
        r.target_v=v if v else r.drive_command(0)
        if task=="jump" and self.steps==round(r.hz*2.25):
            self.accepted=int(r.jump())
        force=0.
        if task=="push" and 1.5<=t<1.6:
            force=(6.,12.,18.)[self.rep//2]
        if task=="wind" and (2.1<=t<2.2 or 5.1<=t<5.2):
            force=9. if t<4 else -9.
        self.force=max(self.force,abs(force))
        direction=self.start_yaw+(pi/2 if task=="wind" or self.rep%2 else 0.)
        d.xfrc_applied[self.body,0]=force*cos(direction)
        d.xfrc_applied[self.body,1]=force*sin(direction)
        r.step()
        self.steps+=1
        t=self.steps*self.dt
        # Evaluation only from this point. Crossing a target never changes the command.
        x,y=d.qpos[:2]
        self.path+=hypot(x-self.last[0],y-self.last[1])
        self.last=x,y
        if self.steps%max(1,round(.1*r.hz))==0:self.trail.append((round(float(x),3),round(float(y),3)))
        if task=="wander" and len(self.trail)>800:del self.trail[:200]
        if self.blocks:
            for pair in d.contact.geom:
                self.hit_blocks.update(self.blocks.intersection(pair))
        tilt=degrees(acos(clip(d.xmat[self.body,8],1.)))
        self.tilt2+=tilt*tilt
        self.max_tilt=max(self.max_tilt,tilt)
        self.v2+=(r.speed-v)**2
        self.w2+=(r.yaw_rate-w)**2
        if task=="jump" and t>=2.25 and t<3.4:
            self.peak=max(self.peak,r.gap)
            self.flight=self.flight+self.dt if r.gap>.005 and r.load<1. else 0.
            self.longest=max(self.longest,self.flight)
        if task in ("route","wind","square") and self.reached<len(self.pilot.goals):
            gx,gy=self.pilot.goals[self.reached]
            if hypot(x-gx,y-gy)<=.55:self.reached+=1
        quiet=tilt<10 and abs(r.speed)<.20 and abs(r.yaw_rate)<.35 and min(r.loads)>1.
        self.quiet=self.quiet+self.dt if quiet and t>=1.6-1e-8 else 0.
        if self.recovery is None and self.quiet>=.3-1e-8:
            self.recovery=t-1.6
        end=self.pilot.end
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            self.status="warning"
        elif tilt>=60:self.status="fall"
        elif max(abs(x),abs(y))>=RADIUS-.14:self.status="edge"
        elif r.state=="halt":self.status="halt"
        elif t>=self.limit-1e-9 or (end is not None and t>=end+1.65):
            if task in ("route","wind","square") and end is None:self.status="timeout"
            elif task in ("route","wind","square") and self.reached<len(self.pilot.goals):self.status="missed"
            elif self.quiet<.30-1e-8:self.status="unstable"
            elif task=="track" and (sqrt(self.v2/self.steps)>.50 or sqrt(self.w2/self.steps)>1.):self.status="error"
            elif task=="jump" and (not self.accepted or self.longest<.055 or self.peak<.06):self.status="low"
            else:self.status="pass_ok"
        if self.status:
            d.xfrc_applied[self.body,:]=0.
            r.measure_work=False
        return self.status

    step=tick

    def row(self):
        c=self.r.course
        return dict(kind=c.kind,seed=c.seed,task=self.task,rep=self.rep,controller=self.mode,
                    passed=int(self.status=="pass_ok"),reason=self.status,status=OUTCOME[self.status],
                    elapsed_s=round(self.steps*self.dt,4),path_m=round(self.path,4),
                    goals=self.reached,blocks=len(self.hit_blocks),force_n=self.force,
                    rms_tilt_deg=round(sqrt(self.tilt2/self.steps),4),peak_tilt_deg=round(self.max_tilt,4),
                    speed_rmse=round(sqrt(self.v2/self.steps),5),yaw_rmse=round(sqrt(self.w2/self.steps),5),
                    work_j=round(self.r.work_j,5),
                    cot=round(self.r.work_j/(self.r.weight*self.path),5) if self.path>.25 else "",
                    jump_mm=round(self.peak*1000,3),jump_accepted=self.accepted,
                    flight_s=round(self.longest,4),
                    recovery_s=round(self.recovery,4) if self.recovery is not None and self.task=="push" else "",
                    end_x=round(float(self.last[0]),4),end_y=round(float(self.last[1]),4))
