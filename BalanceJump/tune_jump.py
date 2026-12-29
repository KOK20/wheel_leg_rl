"""Select rollout feedback sensitivities on the old maps only."""
from recovery_eval import *
def test(job):
    k,n,i,file,g=job
    r=DualRobot(course=get_map(k,n))
    a=Mission(r,'ppo_pd','jump',i)
    opt=r.policy.recovery=Recovery(file,None)
    opt.land.input_gain[[1,2,4]]*=g
    while not a.tick():pass
    return a.row()

if __name__=='__main__':
    paths=['land/actor_100.npz','land/actor_350.npz','phase/actor_150.npz']
    gains=(.60,.82,1.22,1.45)
    with ProcessPoolExecutor(24) as pool:
        out=list(pool.map(test,[(k,n,i,l,g) for l in paths for g in gains
                                for k,n in sites(20261218) for i in range(4)]))
    for j,(path,g) in enumerate((l,g) for l in paths for g in gains):
        z=out[40*j:40*j+40]
        print(path,g,dict(Counter(r['reason'] for r in z)),mean(r['rms_tilt_deg'] for r in z))