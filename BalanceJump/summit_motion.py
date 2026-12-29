"""Training-only matched branching at a turn impact on hills and staggered platforms."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import sys
import numpy as np
from arena_benchmark import sites,get_map
from missions import Mission
from summit_policy import OriginalRobot,install,RUNS,ARMS

def episode(job):
    family,seed,task,i=job
    r=OriginalRobot(course=get_map(family,seed))
    t=Mission(r,'train',task,i)
    install(r,'0.0')
    opt=r.policy.recovery
    opt.capture=True
    while not t.tick():
        if opt.first is not None and opt.age==1:break
    else:
        assert t.status!='warning'
        return
    outcome=[]
    for arm in range(len(ARMS)):
        branch=deepcopy(t,{id(r.m):r.m})
        machine=branch.r
        q=machine.policy.recovery
        q.fixed=arm
        branch.tick()
        assert q.arm==arm
        if arm==0:obs=q.obs
        else:assert np.array_equal(q.obs,obs)
        q.capture=False
        steady=0
        duration=round(2.15/branch.dt)
        while not branch.status and branch.steps<t.steps+duration:
            branch.tick()
            stable=min(machine.loads)>1 and machine.d.xmat[branch.body,8]>.9848
            steady=steady+1 if stable else 0
        assert branch.status!='warning'
        length=branch.steps-t.steps
        d=machine.d.qpos[:2]
        progress=np.linalg.norm(d-r.d.qpos[:2])
        drift=0 if task=='track' else np.hypot(d[0]-branch.pilot.x,d[1]-branch.pilot.y)
        outcome.append([float(branch.status in (None,'pass_ok')),float(branch.status=='fall'),
                        np.sqrt((branch.tilt2-t.tilt2)/length),progress,drift,
                        np.sqrt((branch.v2-t.v2)/length),np.sqrt((branch.w2-t.w2)/length),
                        min(1.,steady/54.),float(branch.status=='pass_ok')])
    return seed,obs,outcome

def main():
    tasks=('route','wind','track','square')
    jobs=[(family,n,task,(i+j)% (4 if task=='track' else 6))
          for i in range(70) for family,n in sites(882000+i) if family in ('islands','basin')
          for j,task in enumerate(tasks)]
    np.random.default_rng(4155).shuffle(jobs)
    out=RUNS/'motion'
    out.mkdir(exist_ok=False)
    data=[]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,res in enumerate(pool.map(episode,jobs)):
            if res:data.append(res)
            if (i+1)%100==0 or i+1==len(jobs):
                print(i+1,len(jobs),'stored',len(data),flush=True)
                seeds,x,results=map(np.asarray,zip(*data))
                with (out/'temp').open('wb') as f:np.savez_compressed(f,seeds=seeds,x=x,results=results)
                (out/'temp').replace(out/'bank.npz')
    print('success',results[:,:,0].mean(0))
if __name__=='__main__':main()