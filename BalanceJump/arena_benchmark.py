"""Paired comparison of controllers. Score physics outcomes, not the policy reward."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import mean

from controllers import DualRobot
from arena import ARENAS, Arena, ROOT, TRAIN_SEED
from missions import COUNTS, Mission

DATA=ROOT/"arena_study"
PRIOR=ROOT/"ppo/turn.npz"
ARCS=ROOT/"ppo/arena_turn.npz"
SPLIT=DATA/"split.json"


def sites(seed):
    rng=random.Random(seed)
    ids=rng.sample(range(10000000,99999999),10)
    return [(kind,ids[j]) for j,kind in enumerate(list(ARENAS)*2)]


def freeze(seed):
    DATA.mkdir(exist_ok=True)
    if SPLIT.exists():raise FileExistsError("Keep the original split. Use --seed for an additional set.")
    layouts=sites(seed)
    records=[]
    for group,locations in (("train",[(k,TRAIN_SEED) for k in ARENAS]),("test",layouts)):
        for k,num in locations:
            field=Arena(k,num)
            raw=field.xml.encode('utf8')
            path=DATA/f"{k}_{num}.xml"
            path.write_bytes(raw)
            records.append(dict(kind=k,seed=num,split=group,friction=field.mu,xml=path.name))
    SPLIT.write_text(json.dumps(dict(master=seed,sites=records,counts=COUNTS),indent=2),encoding="utf8")


def held_out():
    spec=json.loads(SPLIT.read_text(encoding="utf8"))
    return [(item["kind"],item["seed"]) for item in spec["sites"] if item["split"]=="test"]


@lru_cache(maxsize=2)
def get_map(k,num):
    a=Arena(k,num)
    xml=DATA/f"{k}_{num}.xml"
    if xml.exists():a.xml=xml.read_text(encoding='utf8')
    return a


def run(job):
    k,num,task,rep,mode,actor=job
    r=DualRobot(course=get_map(k,num))
    trial=Mission(r,mode,task,rep,actor=actor)
    # Preserve the original steering-only paper and its archived weights.
    r.policy.recovery=None
    while not trial.tick():
        pass
    key=f"{k}_{num}_{task}_{rep}_{mode}"
    return trial.row(), (key,dict(goals=trial.pilot.goals,points=trial.trail))


def evaluate(jobs,workers,out,tracks=False):
    out.parent.mkdir(exist_ok=True,parents=True)
    rows=[]
    paths={}
    with ProcessPoolExecutor(max_workers=workers) as pool, out.open('w',newline='',encoding='utf-8-sig') as f:
        for row,(key,trail) in pool.map(run,jobs,chunksize=1):
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            rows.append(row)
            if tracks:paths[key]=trail
            writer.writerow(row)
            if len(rows)%40==0 or len(rows)==len(jobs):
                f.flush()
                print(len(rows),"/",len(jobs),flush=True)
    if tracks:out.with_suffix('.json').write_text(json.dumps(paths,separators=(',',':')),encoding='utf8')
    if any(r['reason']=='warning' for r in rows):raise RuntimeError("Invalid MuJoCo run")
    return rows


def summarize(rows):
    for task in ['all',*COUNTS]:
        for mode in dict.fromkeys(r['controller'] for r in rows):
            data=[r for r in rows if r['controller']==mode and task in ('all',r['task'])]
            if not data:continue
            print(task,mode,dict(Counter(r['reason'] for r in data)),
                  *[round(mean(r[k] for r in data),4) for k in ('rms_tilt_deg','speed_rmse','yaw_rmse','work_j')])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',type=int)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--dev',type=Path,nargs='+')
    parser.add_argument('--csv',type=Path,default=Path('arena_results.csv'))
    parser.add_argument('--tasks',nargs='+',choices=[*COUNTS,'square'],default=list(COUNTS))
    parser.add_argument('--modes',nargs='+',choices=['lqr','prior','ppo_pd'],default=['lqr','prior','ppo_pd'])
    a=parser.parse_args()
    if a.freeze is not None:
        freeze(a.freeze)
        return
    if a.dev:
        jobs=[(k,TRAIN_SEED,task,i,str(path),path) for path in a.dev for k in ARENAS
              for task in ('route','wind','track') for i in (0,1,2,3)]
    else:
        layouts=held_out() if a.seed is None else sites(a.seed)
        jobs=[(k,num,task,i,mode,PRIOR if mode=='prior' else ARCS if mode=='ppo_pd' else None)
              for k,num in layouts for task in a.tasks for i in range(COUNTS.get(task,6))
              for mode in a.modes]
    summarize(evaluate(jobs,a.jobs,a.csv,not a.dev))


if __name__=="__main__":main()
