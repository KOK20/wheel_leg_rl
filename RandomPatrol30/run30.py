"""30 independent arenas, ten random four-waypoint routes each, paired controllers."""
import os,sys,json,csv,time,random,math,itertools,argparse,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent/'BalanceJump'
sys.path.insert(0,str(PROJECT))
from arena import Arena, ARENAS
from controllers import DualRobot
from missions import Mission
from summit_policy import install
import numpy as np, mujoco as mj
def plan():
    # Use nine-digit IDs separate from eight-digit archived benchmark seeds.
    master=46235819
    seeds=random.Random(master).sample(range(100000000,999999999),30)
    lock=json.loads((PROJECT/'summit_study/policy.json').read_text(encoding='utf8'))
    records=[]
    (HERE/'maps').mkdir(exist_ok=True)
    for i,seed in enumerate(seeds):
        name=list(ARENAS)[i//6]
        a=Arena(name,seed)
        mid=f'{i+1:02d}'
        raw=a.xml.encode('utf8')
        (HERE/'maps'/f'{mid}.xml').write_bytes(raw)
        records.append(dict(id=mid,kind=name,name=ARENAS[name],seed=seed,mu=a.mu,blocks=len(a.blocks),rise_mm=(max([a.high]+[b[-2]+b[-1] for b in a.blocks])-a.low)*1e3))
    return dict(master=master,task='square',reps=list(range(10)),actors=['lqr','summit'],speed=.85,seconds=40,scenes=records,policy=lock['actors'],python=platform.python_version(),mujoco=mj.__version__,numpy=np.__version__)
def evaluate(job):
    scene,rep,mode=job
    m=scene['id']
    raw=(HERE/'maps'/f'{m}.xml').read_bytes()
    a=Arena(scene['kind'],scene['seed'])
    a.xml=raw.decode('utf8')
    r=DualRobot(course=a)
    t=Mission(r,mode,'square',rep,speed=.85)
    if mode=='lqr':r.policy.recovery=None
    else:install(r,'summit')
    setup=dict(angle=t.pilot.angle,goals=t.pilot.goals)
    assert len(setup['goals'])==4 and t.limit==40 and t.pilot.speed==.85
    while not t.tick():pass
    z=t.row()
    return dict(map_id=m,terrain=scene['name'],route=rep+1,controller_id=r.controller,**z),dict(id=m,route=rep+1,mode=mode,**setup,points=t.trail)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--jobs',type=int,default=12)
    args.add_argument('--prefix',default='run')
    a=args.parse_args()
    t0=time.monotonic()
    cfg=HERE/'design.json'
    if not cfg.exists():cfg.write_text(json.dumps(plan(),ensure_ascii=False,indent=2),encoding='utf8')
    spec=json.loads(cfg.read_text(encoding='utf8'))
    jobs=list(itertools.product(spec['scenes'],spec['reps'],spec['actors']))
    print(len(jobs),'runs',flush=True)
    with (HERE/(a.prefix+'.csv')).open('x',newline='',encoding='utf-8-sig') as f,(HERE/(a.prefix+'_tracks.jsonl')).open('x',encoding='utf8') as tr,ProcessPoolExecutor(a.jobs) as pool:
        for i,(z,path) in enumerate(pool.map(evaluate,jobs),1):
            if i==1:
                w=csv.DictWriter(f,fieldnames=z)
                w.writeheader()
            if i%2:
                prev=path
            else:
                assert all(prev[k]==path[k] for k in ('id','route','angle','goals'))
            w.writerow(z)
            tr.write(json.dumps(path,separators=(',',':'))+'\n')
            if i%10==0 or i==2:
                f.flush();tr.flush()
                print(i,round(time.monotonic()-t0,1),'s',flush=True)