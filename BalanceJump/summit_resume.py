"""Resume the immutable baseline schedule at a whole paired trial using a larger worker pool."""
import csv,time,sys
from concurrent.futures import ProcessPoolExecutor
from summit_eval import run
from freeze_summit import verify,STUDY
from recovery_eval import TASKS
from arena_benchmark import sites

def main():
    sitespec=verify(False)
    modes=['lqr','pass']
    jobs=[(k,n,t,i,m) for s in sitespec['seeds'] for k,n in sites(s)
          for t in TASKS for i in range(TASKS[t]) for m in modes]
    source,workers=sys.argv[1],int(sys.argv[2])
    with open(source,encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    if rows and None in rows[-1].values():rows.pop()
    count=len(rows)//2*2
    for row,job in zip(rows[:count],jobs):
        assert (row['family'],int(row['seed']),row['task'],int(row['rep']),row['controller'])==job
        assert row['reason']!='warning'
    print('resuming after',count,flush=True)
    with (STUDY/'baselines.csv').open('x',encoding='utf-8-sig',newline='') as f,ProcessPoolExecutor(workers) as pool:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows[:count]);f.flush()
        for i,r in enumerate(pool.map(run,jobs[count:]),count+1):
            assert r['reason']!='warning'
            w.writerow(r)
            if i%100==0 or i==len(jobs):
                f.flush();print(i,'/',len(jobs),flush=True)
if __name__=='__main__':main()