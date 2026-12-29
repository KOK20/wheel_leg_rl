"""Matched simulation trials. Layout and contact instrumentation stay outside inference."""
import argparse, csv, hashlib, json, random
from pathlib import Path
from math import atan2, acos, cos, sin, radians, degrees, hypot, pi
from statistics import mean
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from arena_benchmark import sites, get_map, ROOT, ARENAS
from controllers import DualRobot
from missions import COUNTS, Mission
from terrain import Course, vec
from ppo.recovery import Recovery

STORE=ROOT/'recovery_study'
MODES=('lqr','previous','ppo_pd')
TASKS={**COUNTS,'square':6,'angle':8,'single':8}

def parameters(seed,kind,i):
    rng=random.Random(f'split_v1/{seed}/{kind}/{i}')
    height=rng.randint(*[(14,21),(22,29),(30,39),(40,60)][i//2])
    side=(-1 if (seed+i)%2 else 1)
    angle=side*rng.uniform(12,43) if kind=='angle' else 0.
    return dict(height_mm=height,angle_deg=round(angle,3),side=side if kind=='single' else 0,
                distance=round(rng.uniform(.62,.97),4),speed=round(rng.uniform(.60,1.0),4))

class Strip:
    surface_z=staticmethod(Course.surface_z)
    blocks=[0]
    def __init__(self,seed,kind,i):
        self.seed,self.kind=seed,kind
        p=self.spec=parameters(seed,kind,i)
        tree=ET.parse(ROOT/'scene.xml').getroot()
        a=radians(p['angle_deg'])
        sx=.193
        sy=.059 if p['side'] else 2.1
        x,y=p['distance']+sx*cos(a),p['side']*.092+sx*sin(a)
        ET.SubElement(tree.find('worldbody'),'geom',type='box',name='obstacle0',
                      size=vec(sx,sy,.04),pos=vec(x,y,p['height_mm']*.001-.04),
                      euler=vec(0,0,a),group='0',contype='1',conaffinity='2',
                      priority='1',condim='4',friction='1 .0015 .0001',
                      solref='.011 1',solimp='.96 .995 .001',material='step_mat')
        self.xml=ET.tostring(tree,encoding='unicode')

    def model(self):
        return mj.MjModel.from_xml_string(self.xml)

class Crossing(Mission):
    def __init__(self,r,mode,i):
        super().__init__(r,mode,'track',i)
        self.task=r.course.kind
        self.start_yaw=0.
        self.pilot.goals=[]
        r.d.qpos[3:7]=[1,0,0,0]
        mj.mj_forward(r.m,r.d)
        r.observe()
        r.yaw_ref=0.
        self.speed=r.course.spec['speed']
        self.limit=7.
        self.finish=r.course.spec['distance']+1.10
        self.contact=[None,None]
        self.stable=0.
        self.gid=r.m.geom('obstacle0').id
        self.max_y=0.

    def tick(self):
        r=self.r
        t=self.steps*self.dt
        v=self.speed if t>=1. else 0.
        r.target_v=v if v else r.drive_command(0)
        r.target_turn=0.
        r.step()
        self.steps+=1
        d=r.d
        self.v2+=(r.speed-v)**2
        self.w2+=r.yaw_rate**2
        x,y=d.qpos[:2]
        self.max_y=max(self.max_y,abs(y))
        self.last=x,y
        self.path+=hypot(x-self.prev_xy[0],y-self.prev_xy[1]) if hasattr(self,'prev_xy') else hypot(x,y)
        self.prev_xy=self.last
        if self.steps%max(1,round(.1*r.hz))==0:self.trail.append((round(float(x),3),round(float(y),3)))
        tilt=degrees(acos(np.clip(d.xmat[self.body,8],-1.,1.)))
        self.tilt2+=tilt*tilt
        self.max_tilt=max(tilt,self.max_tilt)
        for pair in d.contact.geom:
            if self.gid in pair:
                self.hit_blocks.add(self.gid)
                for j,wid in enumerate(r.wheel_ids):
                    if wid in pair and self.contact[j] is None:self.contact[j]=round(t+self.dt,5)
        past=min(d.geom_xpos[g,0] for g in r.wheel_ids)>=self.finish
        self.stable=self.stable+self.dt if past and tilt<10. and min(r.loads)>1. else 0.
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            self.status='warning'
        elif tilt>=60:self.status='fall'
        elif r.state=='halt':self.status='halt'
        elif abs(y)>.5 or x<-.6:self.status='edge'
        elif self.stable>=.30-1e-8:self.status='pass_ok' if any(self.contact) else 'missed'
        elif t+self.dt>=self.limit or x>self.finish+1.4:self.status='unstable' if past else 'timeout'
        return self.status

def run(job):
    name,seed,task,i,mode,land,edge=job
    target=task in ('single','angle')
    arena=Strip(seed,task,i) if target else get_map(name,seed)
    if not target:
        frozen=STORE/f'{name}_{seed}.xml'
        if frozen.exists():arena.xml=frozen.read_text(encoding='utf8')
    r=DualRobot(course=arena)
    trial=Crossing(r,mode,i) if target else Mission(r,mode,task,i)
    if mode=='previous' or mode=='lqr':r.policy.recovery=None
    elif land or edge:r.policy.recovery=Recovery(land,edge)
    else:assert r.policy.recovery is not None
    while not trial.tick():pass
    row=trial.row()
    row['family']=name
    row['reflexes']=r.policy.recovery.contacts if r.policy.recovery else 0
    row['last_option']=r.policy.recovery.choices[-1] if r.policy.recovery and r.policy.recovery.choices else ''
    for key in ['height_mm','angle_deg','side','distance','speed']:
        row[key]=arena.spec[key] if target else ''
    for j in (0,1):row['first_'+('left','right')[j]+'_s']=trial.contact[j] if target else ''
    row['lateral_peak_m']=round(trial.max_y,4) if target else ''
    if target:row['status']=dict(edge='Lane Exit',missed='No Contact',unstable='Unstable').get(row['reason'],row['status'])
    return row,dict(points=trial.trail,goals=trial.pilot.goals)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--out',type=Path,default=Path('recovery_rerun'))
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    p.add_argument('--land',nargs='+')
    p.add_argument('--edge',nargs='+')
    p.add_argument('--maps',type=int,default=10,choices=range(1,11))
    a=p.parse_args()
    if a.seed is None:
        from freeze_recovery import validate
        a.seed=validate()['seed']
    configs=[(m,None,None) for m in a.modes]
    if a.land or a.edge:
        configs=[('/'.join(str(z) for z in [l,e] if z),l,e)
                 for l in a.land or [None] for e in a.edge or [None]]
    maps=sites(a.seed)[:a.maps]
    jobs=[(k,n,t,i,m,l,e) for k,n in maps for t in a.tasks for i in range(TASKS[t]) for m,l,e in configs]
    rows=[];trails={}
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'runs.csv').open('w',encoding='utf-8-sig',newline='') as f, ProcessPoolExecutor(a.jobs) as pool:
        for row,trail in pool.map(run,jobs,chunksize=1):
            if not rows:
                w=csv.DictWriter(f,fieldnames=row);w.writeheader()
            rows.append(row);w.writerow(row)
            if not (a.edge or a.land):
                key='_'.join(str(row[k]) for k in ('family','seed','task','rep','controller'))
                trails[key]=trail
            if len(rows)%60==0 or len(rows)==len(jobs):
                f.flush();print(len(rows),'/',len(jobs),flush=True)
    if trails:(a.out/'trails.json').write_text(json.dumps(trails,separators=(',',':')),encoding='utf8')
    assert not any(r['reason']=='warning' for r in rows)
    for task in ['all',*a.tasks]:
        for m,_,_ in configs:
            d=[r for r in rows if r['controller']==m and task in ('all',r['task'])]
            print(task,m,dict(Counter(r['reason'] for r in d)),*[round(mean(r[k] for r in d),3)
                  for k in ['rms_tilt_deg','speed_rmse','yaw_rmse','reflexes']])

if __name__=='__main__':main()
