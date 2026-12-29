"""Parallel, fixed-validation-set evaluation. Test reporting uses evaluate.py with a different seed."""
import argparse, os, csv
from multiprocessing import Pool
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from evaluate import trial, Simulation, np

def group(job):
    path,task,vs,mm,n,seed,idle=job
    sim=Simulation(path)
    rng=np.random.default_rng(seed)
    return [trial(sim,task,v,mm,rng,j,idle) for v in vs for j in range(n)]

def run(a):
    jobs=[('flat',[0.,.6,-.6,.7,1.,1.1,1.5,-1.5],0),('switch',[0.],0),('turn',[-1.,1.],0),('jump',[0.,.8,-.6],0)]
    jobs += [('step',a.speeds,h) for h in a.heights]
    with Pool(a.workers) as pool:
        for path in a.weights:
            rows=pool.map(group,[(path,k,vs,mm,a.n,a.seed+i*167,a.idle) for i,(k,vs,mm) in enumerate(jobs)])
            if a.csv:
                with open(a.csv,'w',newline='',encoding='utf-8') as f:
                    out=csv.DictWriter(f,fieldnames=list(rows[0][0]))
                    out.writeheader()
                    for batch in rows:out.writerows(batch)
            print(path or 'Level', ' '.join(f'{mm or task}={sum(r["ok"] for r in batch)}/{len(batch)}'
                               for (task,_,mm),batch in zip(jobs,rows)),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('weights',type=Path,nargs='*',default=[None])
    parser.add_argument('--n',type=int,default=2)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--seed',type=int,default=19143)
    parser.add_argument('--csv')
    parser.add_argument('--idle',type=int,default=0,help='Wait this many control ticks before driving at a step')
    parser.add_argument('--speeds',type=float,nargs='+',default=[.7,1.1,1.5])
    parser.add_argument('--heights',type=float,nargs='+',default=[25,27,30,32,35,40,45,50,55,60])
    args=parser.parse_args()
    if args.csv and len(args.weights)>1:parser.error('Please supply one actor for a CSV report')
    run(args)
