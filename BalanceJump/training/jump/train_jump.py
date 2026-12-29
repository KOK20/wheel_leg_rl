"""CPU PPO, vectorized MuJoCo, no reference trajectories or pretrained controller."""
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
    lib=ROOT/f'jvec_{os.getpid()}.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'jump.cpp'),
                    '-I'+str(mj/'include'),str(next(mj.glob('libmujoco.so*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(lib)],check=True)
    dll=C.CDLL(str(lib))
    lib.unlink()
    dll.init.argtypes=[C.c_char_p]+[C.c_int]*4+[C.c_void_p,C.c_void_p]+[C.c_int]*4+[C.c_double]
    dll.advance.argtypes=[C.c_void_p]*5
    dll.advance.restype=dll.close_env.restype=None
    return dll

def mlp(n,h,m,bias=True):
    seq=nn.Sequential(nn.Linear(n,h,bias),nn.Tanh(),nn.Linear(h,h,bias),nn.Tanh(),nn.Linear(h,m,bias))
    for i in (0,2,4):
        nn.init.orthogonal_(seq[i].weight, (.055 if m==3 else 1.) if i==4 else 1.4)
        if bias: nn.init.zeros_(seq[i].bias)
    return seq

class Expert(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.drive=mlp(44,64,3)
        self.adapt=mlp(44,64,3)
        self.value=mlp(44,80,1)
        if source=='random':
            nn.init.zeros_(self.drive[4].weight)
        else:
            with np.load(source,allow_pickle=False) as f:
                self.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files if k.startswith(('drive.','adapt.'))},strict=False)
        self.drive.requires_grad_(False)

    def forward(self,x):
        return self.drive(x)+self.adapt(x)

    def export(self,path):
        with open(path.with_suffix('.tmp'),'wb') as f:
            np.savez(f,**{k:v.detach().numpy() for k,v in self.state_dict().items() if not k.startswith('value')})
        path.with_suffix('.tmp').replace(path)

def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    m=Expert(a.source)
    opt=torch.optim.Adam([dict(params=m.adapt.parameters(),lr=a.lr),dict(params=m.value.parameters(),lr=.0016)],eps=1e-5)
    data=np.load(a.data,allow_pickle=False)
    data=np.ascontiguousarray(data[(data[:,0]>=a.low)&(data[:,0]<=a.high)&(data[:,2]>=a.minspeed)],dtype=np.float64)
    if not len(data):
        raise ValueError("No start states match the requested speed range")
    n,t=a.envs,a.steps
    s=torch.empty(n,44);obs=torch.empty(t,n,44)
    act=torch.empty(t,n,3);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,5)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    if env.init(os.fsencode(ROOT/'scene.xml'),n,a.seed,a.threads,a.skip,s.data_ptr(),data.ctypes.data,*data.shape,a.length,a.task,a.rim):
        raise RuntimeError('bad training model or missing data')
    x=obs.view(-1,44);u=act.view(-1,3);old=mu.view(-1,3)
    std=torch.tensor([.15,.19,.18])*a.noise
    clock=time.monotonic()
    episode_stats=[]
    for i in range(1,a.iters+1):
        torch.set_num_threads(1)
        with torch.no_grad():
            for j in range(t):
                obs[j].copy_(s)
                mu[j]=m(s)
                act[j]=mu[j]+torch.randn_like(mu[j])*std
                env.advance(act[j].data_ptr(),s.data_ptr(),rew[j].data_ptr(),done[j].data_ptr(),stats[j].data_ptr())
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
                nn.utils.clip_grad_norm_(m.adapt.parameters(),1.)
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
            if not len(end):end=torch.zeros(1,5)
            print(f'{i} fps={n*t*(1 if i==1 else 10)/(now-clock):.0f} reward={rew.mean():.3f} score={end[:,0].mean():.3f} '
                  f'fall={end[:,1].mean():.3f} pitch={stats[:,:,2].mean()*57.3:.1f} gap={stats[:,:,3].max()*1e3:.1f} kl={kl:.4f} lr={lr:.6f}',flush=True)
            clock=now
        if i%a.save==0 or i==a.iters:
            m.export(out/f'actor_{i}.npz')
            m.export(out/'actor.npz')
            torch.save(dict(iteration=i,model=m.state_dict(),optimizer=opt.state_dict(),config=vars(a)),out/'latest.pt')
    env.close_env()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(envs=160,steps=32,epochs=3,skip=10,threads=24,length=96,seed=193,noise=.90,lr=.00085,
                    gamma=.993,lam=.972,data='flat_start.npy',source='random',low=0.,high=60.,iters=1300,
                    out='runs/jump',save=40,task=0,rim=6.,minspeed=-1.5).items():
        p.add_argument('--'+k,type=type(v),default=v)
    main(p.parse_args())

