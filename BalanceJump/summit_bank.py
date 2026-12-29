"""Generate training-only one-decision episodes with matched MuJoCo continuations."""
import copy,os,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from controllers import DualRobot
from arena_benchmark import sites
from recovery_eval import Crossing,Strip
from pass_policy import install
from pass_choice import Decision,MENU
from pathlib import Path
HOME=Path(__file__).resolve().parent/"summit_runs"

def collect(job):
    seed,task,rep=job
    r=DualRobot(course=Strip(seed,task,rep))
    t=Crossing(r,'train',rep)
    install(r,'old.old.old.split')
    opt=r.policy.recovery
    opt.decision=Decision('75')
    while opt.age!=49 or opt.edge is not opt.pool[1]:
        if t.tick():
            assert t.status!='warning'
            return
        if opt.contacts and opt.edge is not opt.pool[1]:return
    rewards=[]
    for i in range(len(MENU)):
        # All actions start at the identical MuJoCo, servo and recurrent state.
        roll=copy.deepcopy(t,{id(r.m):r.m})
        q=roll.r.policy.recovery.decision
        q.fixed=i
        roll.tick()
        assert q.index==i
        if i==0:obs=q.obs
        else:assert np.array_equal(q.obs,obs)
        while not roll.status:roll.tick()
        assert roll.status!='warning'
        result=roll.row()
        rewards.append([result['passed'],int(roll.status=='fall'),result['rms_tilt_deg'],roll.max_y,result['elapsed_s']])
    return (seed,int(task=='angle'),rep),obs,rewards

def main():
    # Concentrate the new rollouts on upper step bands, while retaining mild
    # and one-wheel impacts. Seeds are disjoint from both development and test.
    jobs=[(n,t,i) for s in range(881000,881120) for k,n in sites(s)
          for t in (('angle','single') if s<881020 else ('angle',))
          for i in range(2 if s<881020 else 4,8)]
    np.random.default_rng(819995).shuffle(jobs)
    output=HOME/'edge'
    output.mkdir(exist_ok=False)
    data=[]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,res in enumerate(pool.map(collect,jobs)):
            if res:data.append(res)
            if (i+1)%200==0 or i+1==len(jobs):
                print(i+1,len(jobs),'stored',len(data),flush=True)
                jobspec,x,measures=map(np.asarray,zip(*data))
                with (output/'temp').open('wb') as out:np.savez_compressed(out,jobs=jobspec,x=x,results=measures)
                (output/'temp').replace(output/'bank.npz')
    print('action pass fractions',measures[:,:,0].mean(0))
if __name__=='__main__':main()
