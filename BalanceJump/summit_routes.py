"""Compare the turn-impact heads on paired development routes."""
from concurrent.futures import ProcessPoolExecutor
import csv,sys
from summit_eval import run
from summit_policy import STUDY
from arena_benchmark import sites
from recovery_eval import TASKS

def main():
    name=sys.argv[1]
    modes=sys.argv[2:]
    series=range(883020,883028) if name=='turn' else range(883030,883038)
    jobs=[(f,n,t,(j+s)%TASKS[t],m) for s in series
          for f,n in sites(s) if f in ('islands','basin','ridge')
          for j,t in enumerate(('route','square','wind','track')) for m in modes]
    with (STUDY/f'dev_{name}.csv').open('x',encoding='utf-8-sig',newline='') as f,ProcessPoolExecutor(45) as pool:
        rows=[]
        for i,r in enumerate(pool.map(run,jobs)):
            if not i:
                w=csv.DictWriter(f,fieldnames=r);w.writeheader()
            assert r['reason']!='warning'
            w.writerow(r);rows.append(r)
            if (i+1)%100==0 or i+1==len(jobs):f.flush();print(i+1,'/',len(jobs),flush=True)
    for m in modes:
        b=[x for x in rows if x['controller']==m]
        print(m,sum(x['passed'] for x in b),len(b),sum(x['reason']=='fall' for x in b))
if __name__=='__main__':main()