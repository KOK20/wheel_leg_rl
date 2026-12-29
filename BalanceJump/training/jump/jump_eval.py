"""Test the shipped PPO on the original scene. Optional legacy controller is evaluation-only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from sim import Simulation,ROOT

class Run:
    def __init__(self,name):
        self.name=name
        self.legacy=name=='traditional'
        if self.legacy:
            # Resolve the optional evaluation baseline both here and in a
            # temporary directory created by train_jump.sh.
            app = next(p for p in ROOT.parents if (p/'control.py').is_file() and
                       (p/'controllers.py').is_file() and (p/'gains.csv').is_file())
            sys.path.insert(0,str(app))
            from control import Robot
            self.sim=Robot()
            self.hz=300
            # Ensure both models represent the same mechanics before comparing.
            ref=Simulation(jumper=None).m
            for key in ('body_mass','body_inertia','body_ipos','body_pos','body_quat',
                        'jnt_range','jnt_stiffness','dof_armature','dof_damping','geom_solref',
                        'geom_size','geom_friction','actuator_ctrlrange'):
                np.testing.assert_allclose(getattr(self.sim.m,key),getattr(ref,key))
        else:
            self.sim=Simulation(jumper=None) if name=='level' else Simulation()
            self.hz=180
        self.d=self.sim.d
        self.m=self.sim.m
        self.wheels=[self.m.body(n+'_wheel').id for n in ('left','right')]
        self.body=self.m.body('trunk').id
        self.rad=self.m.geom('left_tire_collision').size[0]
        self.pos=None

    def reset(self,v,t=1.8,pitch=0,history=None):
        self.v=v
        if self.legacy:
            self.sim.reset(pitch_deg=pitch)
            self.sim.target_v=v
        else:
            self.sim.reset(pitch=np.deg2rad(pitch))
        for i in range(round(t*self.hz)):
            self.tick(-1)
            if history is not None:history.append(self.d.qpos.copy())
        self.mark()

    def mark(self):
        self.z=self.d.subtree_com[self.body,2]
        self.hip=self.d.qpos[2]
        self.pos=self.d.qpos[0]
        self.initial_speed=self.d.qvel[0]
        if self.legacy and not self.sim.jump():
            raise RuntimeError('Command refused by comparison controller')

    def tick(self,k):
        if self.legacy:self.sim.step()
        else:self.sim.tick(self.v,0.,0<=k<18)
        if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
            raise RuntimeError('Invalid simulation')

    def read(self):
        d=self.d
        clear=(min(d.xpos[self.wheels,2])-self.rad)*1000
        rise=(d.subtree_com[self.body,2]-self.z)*1000
        pitch=np.degrees(np.arcsin(np.clip(-d.xmat[self.body,6],-1,1)))
        return (clear,rise,pitch,d.qvel[0],(d.qpos[2]-self.hip)*1000,
                abs(-d.qvel[8]*self.rad-self.v),d.qpos[0]-self.pos,d.qpos[8],
                d.qvel[7],(d.xpos[self.wheels[0],0]-d.qpos[0])*1000)

    def trial(self,j,t,pitch,repeat=False):
        if repeat:self.mark()
        a=[]
        for k in range(round(1.4*self.hz)):
            self.tick(k)
            a.append(self.read())
        gap,z,p,v,hip,spin,x,knee,rate,dx=np.array(a).T
        apex=int(np.argmax(gap))
        start=next((k+1 for k in range(apex-1,-1,-1) if gap[k]<=1),0)
        end=next((k for k in range(apex,len(a)) if gap[k]<=1),len(a)-1)
        aft=slice(end,None)
        tail=slice(-int(.3*self.hz),None)
        error=np.mean(abs(v[tail]-self.v))
        launch=max(0.,max(gap[:start],default=0.))
        bounce=max(0.,max(gap[aft]))
        steady=np.max(abs(p[tail]))
        ok=(gap[apex]>=100 and max(z)>=70 and max(abs(p))<6 and
            (end-start)>.15*self.hz and steady<2 and error<.15 and max(gap[tail])<1 and
            launch<3 and bounce<5)
        metrics=dict(approach_ms=self.initial_speed,clear_mm=max(gap),com_mm=max(z),hip_mm=max(hip),
            peak_deg=max(abs(p)),flight_deg=max(abs(p[start:end+1])),land_deg=max(abs(p[aft])),
            final_deg=steady,flight_ms=(end-start)*1e3/self.hz,apex_ms=(apex+1)*1e3/self.hz,
            pre_mm=launch,bounce_mm=bounce,depth_mm=-min(gap),end_v_mae=error,
            max_rim_error=max(spin),max_knee_rate=max(abs(rate)),travel_error_mm=1000*(x[-1]-self.v*1.4),
            wheel_offset_mm=dx[apex])
        return dict(actor=self.name,v=self.v,index=j,wait=t,pitch0=pitch,ok=int(ok),
                    **{k:round(float(v),4) for k,v in metrics.items()})

def job(args):
    name,v,n,seed,pairs=args
    rng=np.random.default_rng(seed)
    s=Run(name)
    rows=[]
    for i in range(n):
        t=round(rng.uniform(1.25,2.25),3)
        pitch=round(rng.uniform(-.78,.78),4)
        s.reset(v,t,pitch)
        rows.append(s.trial(i*2,t,pitch))
        if pairs:rows.append(s.trial(i*2+1,t,pitch,True))
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--actors',nargs='+',choices=['traditional','level','new'],default=['level','new'])
    ap.add_argument('--speeds',nargs='+',type=float,default=[0.,.8,-.6,1.])
    ap.add_argument('--seed',type=int,default=723074)
    ap.add_argument('--n',type=int,default=6)
    ap.add_argument('--csv',default='jump_report.csv')
    ap.add_argument('--pairs',action='store_true')
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    tasks=[(name,v,a.n,a.seed+i,a.pairs) for name in a.actors for i,v in enumerate(a.speeds)]
    with Pool(a.workers) as pool:out=pool.map(job,tasks)
    with open(a.csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0][0]))
        w.writeheader()
        for group in out:w.writerows(group)
    keys='clear_mm com_mm peak_deg flight_deg land_deg flight_ms pre_mm bounce_mm depth_mm end_v_mae'.split()
    print('actor speed passed',' '.join(keys))
    for r in out:
        print(r[0]['actor'],r[0]['v'],sum(q['ok'] for q in r),'/',len(r),
              *[round(np.mean([q[k] for q in r]),2) for k in keys])
