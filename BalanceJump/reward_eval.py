"""Evaluate frozen controllers with the same simulator, commands and scoring as recovery_eval."""
import argparse,csv,json
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from arena_benchmark import sites,get_map
from controllers import DualRobot
from missions import Mission
from recovery_eval import Strip,Crossing,TASKS
from reward_policy import STUDY,RewardRecovery,previous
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
    elif mode=='ppo_2000':previous(r.policy.recovery)
    else:r.policy.recovery=RewardRecovery(mode)
    trace=[]
    while not trial.tick():
        opt=r.policy.recovery
        if opt and opt.contacts>len(trace) and opt.choices:trace.append(opt.choices[-1])
    row=trial.row()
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
    p.add_argument('--modes',nargs='+',default=['lqr','ppo_2000','reward'])
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--maps',type=int,default=10,choices=range(1,11))
    a=p.parse_args()
    if not a.seeds:
        from freeze_reward import verify
        a.seeds=verify()['seeds']
    jobs=[(k,n,t,i,m) for seed in a.seeds for k,n in sites(seed)[:a.maps]
          for t in a.tasks for i in range(TASKS[t]) for m in a.modes]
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

