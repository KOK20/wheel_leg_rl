"""CPU PPO, vectorized MuJoCo, frozen straight-line PPO + new symmetric steering actor."""
import argparse, ctypes as C, os, subprocess, time
from pathlib import Path
os.environ.setdefault('OMP_WAIT_POLICY','PASSIVE')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import mujoco
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent

def simulator():
    mj=Path(mujoco.__file__).parent
    lib=ROOT/f'arena_{os.getpid()}.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'stable_turn.cpp'),
                    '-I'+str(mj/'include'),str(next(mj.glob('libmujoco.so*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(lib)],check=True)
    dll=C.CDLL(str(lib))
    lib.unlink()
    dll.init.argtypes=[C.c_char_p]+[C.c_int]*3+[C.c_void_p]
    dll.curriculum.argtypes=[C.c_int]
    dll.curriculum.restype=None
    dll.advance.argtypes=[C.c_void_p]*5
    dll.advance.restype=dll.close_env.restype=None
    return dll

from train_turn import Steering
from arena import Arena, ARENAS, TRAIN_SEED
from tempfile import TemporaryDirectory


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    m=Steering(a)
    opt=torch.optim.Adam([dict(params=m.turn.parameters(),lr=a.lr),dict(params=m.value.parameters(),lr=.0016)],eps=1e-5)
    n,t=a.envs,a.steps
    s=torch.empty(n,58);obs=torch.empty(t,n,58)
    act=torch.empty(t,n,3);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,5)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    with TemporaryDirectory() as tmp:
        for stage,amp in enumerate((.62,.88,1.04)):
            for j,key in enumerate(ARENAS):
                arena=Arena(key,TRAIN_SEED+6300+stage*97,amp)
                (Path(tmp)/f'{5*stage+j}.xml').write_text(arena.xml,encoding='utf8')
        if env.init(os.fsencode(tmp),n,a.seed,a.threads,s.data_ptr()):
            raise RuntimeError('Cannot load training arenas')
    x=obs.view(-1,58);u=act.view(-1,3);old=mu.view(-1,3)
    base_std=torch.tensor([.135,.16,.125])*a.noise
    clock=time.monotonic()
    episode_stats=[]
    for i in range(1,a.iters+1):
        env.curriculum(int(i>a.iters*.23)+int(i>a.iters*.52))
        std=base_std*max(.25,1-.8*i/a.iters)
        torch.set_num_threads(1)
        with torch.no_grad():
            for j in range(t):
                obs[j].copy_(s)
                mu[j]=m(s)
                act[j]=mu[j]+torch.randn_like(mu[j])*std
                action=torch.cat((act[j],m.drive(s[:,:28])),1).contiguous()
                env.advance(action.data_ptr(),s.data_ptr(),rew[j].data_ptr(),done[j].data_ptr(),stats[j].data_ptr())
            torch.set_num_threads(2)
            v=m.value(x).view(t,n)
            nxt=m.value(s).flatten();gae=0
            for j in reversed(range(t)):
                gae=rew[j]-v[j]+a.gamma*(1-done[j])*(nxt+a.lam*gae)
                adv[j]=gae;nxt=v[j]
            target=(v+adv).flatten()
            A=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            oldlog=-.5*((u-old)/std).square().sum(1)
        for _ in range(a.epochs):
            for idx in torch.randperm(n*t).chunk(4):
                y=m(x[idx])
                ratio=(-.5*((u[idx]-y)/std).square().sum(1)-oldlog[idx]).exp()
                obj=torch.minimum(A[idx]*ratio,A[idx]*ratio.clamp(.8,1.2)).mean()
                loss=-obj+.5*(m.value(x[idx]).flatten()-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.turn.parameters(),1.)
                nn.utils.clip_grad_norm_(m.value.parameters(),5.)
                opt.step()
        with torch.no_grad():kl=.5*((m(x)-old)/std).square().sum(1).mean().item()
        lr=opt.param_groups[0]['lr']
        opt.param_groups[0]['lr']=max(.000015,min(2*a.lr,lr*(.70 if kl>.030 else 1.14 if kl<.010 else 1.)))
        episode_stats.append(stats[done.bool()].clone())
        if i%10==0 or i==1:
            now=time.monotonic()
            end=torch.cat(episode_stats)
            episode_stats.clear()
            if not torch.isfinite(stats).all() or not torch.isfinite(rew).all():raise RuntimeError("nonfinite log")
            if not len(end):end=torch.zeros(1,5)
            print(f'{i} fps={n*t*(1 if i==1 else 10)/(now-clock):.0f} reward={rew.mean():.3f} err={stats[:,:,0].mean():.3f} '
                  f'fall={end[:,1].mean():.3f} roll={stats[:,:,2].mean()*57.3:.2f} pitch={stats[:,:,4].mean()*57.3:.1f} kl={kl:.4f} lr={lr:.6f}',flush=True)
            clock=now
        if i%a.save==0 or i==a.iters:
            m.export(out/f'actor_{i}.npz')
            m.export(out/'actor.npz')
            torch.save(dict(iteration=i,model=m.state_dict(),optimizer=opt.state_dict(),config=vars(a)),out/'latest.pt')
    env.close_env()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(envs=150,steps=36,epochs=3,threads=28,seed=41237,noise=.52,lr=.00048,
                    gamma=.975,lam=.93,source='ppo/turn.npz',iters=550,
                    out='runs/arena',save=50).items():
        p.add_argument('--'+k,type=type(v),default=v)
    args=p.parse_args()
    args.task,args.scale=9,2.6
    main(args)
