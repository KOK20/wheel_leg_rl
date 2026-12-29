"""Offline checkpoint averaging between related PPO snapshots. No runtime switching."""
import argparse
import numpy as np

def average(a,b,f,dest):
    assert 0<=f<=1
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        assert set(x.files)==set(y.files)
        result={k:(x[k]*(1-f)+y[k]*f).astype('float32') if k.startswith('adapt.') else x[k] for k in x.files}
    np.savez(dest,**result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor_a')
    p.add_argument('actor_b')
    p.add_argument('out')
    p.add_argument('--fraction',type=float,default=.5)
    args=p.parse_args()
    average(args.actor_a,args.actor_b,args.fraction,args.out)
