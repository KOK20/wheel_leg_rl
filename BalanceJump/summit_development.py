"""One MuJoCo replay per action on development-only cases, for screening checkpoints."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import sys,json
from summit_policy import STUDY,RUNS,weights
from pass_choice import predict,weights as old
from recovery_eval import parameters
from arena_benchmark import sites
from summit_bank import collect

def generate(workers):
    jobs=[(n,t,i) for seed in range(883000,883012) for k,n in sites(seed)
          for t in ('angle','single') for i in range(2,8)]
    np.random.default_rng(50294).shuffle(jobs)
    data=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(collect,jobs)):
            if row:data.append(row)
            if not (i+1)%100:print(i+1,'/',len(jobs),flush=True)
    values,x,results=map(np.asarray,zip(*data))
    with (STUDY/'screen.npz').open('xb') as f:np.savez_compressed(f,jobs=values,x=x,results=results)
    print('recorded',len(values),flush=True)

def scores():
    with np.load(STUDY/'screen.npz') as z:
        x=z['x'];r=z['results'];jobs=z['jobs']
    h=np.array([parameters(int(n),'angle',int(i))['height_mm'] if t else 0 for n,t,i in jobs])
    rows=[]
    for i in range(0,2001,100):
        w=weights('edge',i) if i else old('75')
        choice=np.asarray([predict(w,s) for s in x])
        ok,fall,tilt,_,_=r[np.arange(len(x)),choice].T
        row=dict(iteration=i,n=len(x),passed=int(ok.sum()),high=int(ok[h>=35].sum()),single=int(ok[h==0].sum()),
                 falls=int(fall.sum()),high_cases=int(sum(h>=35)),single_cases=int(sum(h==0)))
        row['score']=round((row['passed']+1.3*row['high']-.50*row['falls'])/len(x),6)
        rows.append(row)
    return rows
if __name__=='__main__':
    if len(sys.argv)>1:generate(int(sys.argv[1]))
    else:
        for z in scores():print(z['iteration'],z['passed'],z['high'],z['single'],z['falls'],z['score'])