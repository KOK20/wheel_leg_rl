"""Development experiment. Compare differential initializations on the old layouts."""
import sys
from pathlib import Path
from arena_benchmark import sites,get_map,evaluate,summarize
from controllers import DualRobot
from missions import Mission
from ppo.turn import Steering
from concurrent.futures import ProcessPoolExecutor
def sim(job):
    k,n,task,i,name=job
    r=DualRobot(course=get_map(k,n))
    test=Mission(r,'ppo_pd',task,i)
    p=r.policy
    p.straight=None
    if name!='old':
        mod=Steering(Path('ppo')/(name+'.npz'))
        def diff(prefix,x):
            import numpy as np
            a,b=x[:13],x[13:]
            enc=lambda y:np.r_[np.zeros(14),y]
            out=mod.action(np.zeros(3),enc(a),enc(b),p.speed,0.,a[3]*3,0.)
            return np.arctanh(out[:3])
        p.direct.net0=p.direct.net
        p.direct.net=lambda tag,x:diff(tag,x) if tag=='turn' else p.direct.net0(tag,x)
    while not test.tick():pass
    row=test.row()
    row['controller']=name
    return row
if __name__=='__main__':
    jobs=[(k,n,'jump',i,v) for k,n in sites(20261218) for i in range(4) for v in ('arena_turn','contact','heading','turn')]
    with ProcessPoolExecutor(32) as p:summarize(list(p.map(sim,jobs)))