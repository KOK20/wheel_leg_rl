"""Evaluate frozen controllers with the same simulator, commands and scoring as recovery_eval."""
import argparse,csv,json
import numpy as np
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from arena_benchmark import sites,get_map
from controllers import DualRobot
from missions import Mission
from recovery_eval import Strip,Crossing,TASKS
from stable_policy import STUDY,install
from reward_policy import RewardRecovery
from math import degrees,acos,sqrt
from pathlib import Path

def run(job):
    name,seed,task,i,mode=job
    target=task in ('single','angle')
    arena=Strip(seed,task,i) if target else get_map(name,seed)
    if not target:
        frozen=STUDY/f'{name}_{seed}.xml'
        if frozen.exists():arena.xml=frozen.read_text(encoding='utf8')
    r=DualRobot(course=arena)
    trial=Crossing(r,mode,i) if target else Mission(r,mode,task,i)
    if mode=='lqr':r.policy.recovery=None
    elif mode=='reward':r.policy.recovery=RewardRecovery()
    else:install(r,mode)
    trace=[]
    touchdown=None;landing=[];steady=0.;settled=None;rebound=0.;max_rebound=0.
    while True:
        result=trial.tick()
        if task=='jump' and trial.longest>=.055 and trial.steps*trial.dt>=2.25:
            t=trial.steps*trial.dt
            if touchdown is None and max(r.loads)>1.:touchdown=t
            if touchdown is not None:
                tilt=degrees(acos(np.clip(r.d.xmat[trial.body,8],-1.,1.)))
                if t-touchdown<.60-1e-8:
                    landing.append(tilt)
                    rebound=rebound+trial.dt if r.load<1. and r.gap>.005 else 0.
                    max_rebound=max(max_rebound,rebound)
                stable=tilt<10 and min(r.loads)>1. and abs(r.yaw_rate)<1.25
                steady=steady+trial.dt if stable else 0.
                if settled is None and steady>=.20-1e-8:settled=t-touchdown+trial.dt
        if result:break
        opt=r.policy.recovery
        if opt and opt.contacts>len(trace) and opt.choices:trace.append(opt.choices[-1])
    row=trial.row()
    row.update(land_time=round(touchdown,5) if touchdown else '',
               land_rms=round(sqrt(mean(q*q for q in landing)),4) if landing else '',
               land_peak=round(max(landing),4) if landing else '',
               land_duration=round(len(landing)*trial.dt,5) if landing else '',
               land_stable_s=round(settled,5) if settled is not None else '',
               rebound_ms=round(max_rebound*1000,2) if landing else '')
    row['options']=''.join(map(str,trace))
    row['family']=name
    row['reflexes']=r.policy.recovery.contacts if r.policy.recovery else 0
    row['last_option']=r.policy.recovery.choices[-1] if r.policy.recovery and r.policy.recovery.choices else ''
    for key in ['height_mm','angle_deg','side','distance','speed']:
        row[key]=arena.spec[key] if target else ''
    for j in (0,1):row['first_'+('left','right')[j]+'_s']=trial.contact[j] if target else ''
    row['lateral_peak_m']=round(trial.max_y,4) if target else ''
    if target:row['status']=dict(edge='Lane Exit',missed='No Contact',unstable='Unstable').get(row['reason'],row['status'])
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    p.add_argument('--modes',nargs='+',default=['lqr','reward','stable'])
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--maps',type=int,default=10,choices=range(1,11))
    p.add_argument('--stride',type=int,default=1)
    a=p.parse_args()
    if not a.seeds:
        from freeze_stable import verify
        a.seeds=verify()['seeds']
    jobs=[(k,n,t,i,m) for seed in a.seeds for k,n in sites(seed)[:a.maps]
          for t in a.tasks for i in range(0,TASKS[t],a.stride) for m in a.modes]
    rows=[]
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open('x',encoding='utf-8-sig',newline='') as f, ProcessPoolExecutor(a.jobs) as pool:
        for row in pool.map(run,jobs,chunksize=1):
            if not rows:
                w=csv.DictWriter(f,fieldnames=row);w.writeheader()
            rows.append(row);w.writerow(row)
            if len(rows)%100==0 or len(rows)==len(jobs):
                f.flush();print(len(rows),'/',len(jobs),flush=True)
    assert not any(r['reason']=='warning' for r in rows)
    for task in ['all',*a.tasks]:
        for m in a.modes:
            d=[r for r in rows if r['controller']==m and task in ('all',r['task'])]
            print(task,m,sum(r['passed'] for r in d),len(d),'falls',sum(r['reason']=='fall' for r in d),
                  'tilt',round(mean(r['rms_tilt_deg'] for r in d),3))
if __name__=='__main__':main()




