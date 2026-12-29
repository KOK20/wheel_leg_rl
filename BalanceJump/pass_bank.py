"""Generate training-only one-decision episodes with matched MuJoCo continuations."""
import copy,os,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from controllers import DualRobot
from arena_benchmark import sites
from recovery_eval import Crossing,Strip
from pass_policy import install
from pass_choice import Decision,MENU,HOME

def collect(job):
    seed,task,rep=job
    r=DualRobot(course=Strip(seed,task,rep))
    t=Crossing(r,'train',rep)
    install(r,'old.old.old.split')
    opt=r.policy.recovery
    opt.decision=Decision(None)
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
        while not roll.tick():pass
        assert roll.status!='warning' and q.index==i
        if i==0:obs=q.obs
        else:assert np.array_equal(q.obs,obs)
        result=roll.row()
        rewards.append([result['passed'],int(roll.status=='fall'),result['rms_tilt_deg'],roll.max_y,result['elapsed_s']])
    return (seed,int(task=='angle'),rep),obs,rewards

def main():
    jobs=[(n,t,i) for s in range(302550,302566) for k,n in sites(s) for t in ('angle','single') for i in range(2,8)]
    np.random.default_rng(1035).shuffle(jobs)
    output=HOME/'choice'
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