"""CPU PPO, vectorized MuJoCo, PD reference training with frozen PPO features."""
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
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'pd_jump.cpp'),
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
    def __init__(self,source,task):
        super().__init__()
        self.adapt=mlp(48,64,3)
        self.value=mlp(48,80,1)
        nn.init.zeros_(self.adapt[4].weight)
        if source!='random':
            with np.load(source,allow_pickle=False) as f:
                self.adapt.load_state_dict({k[6:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('adapt.')})
        self.hidden=nn.ModuleList()
        self.rolling=task>=4
        if self.rolling:
            with np.load(ROOT/'ppo'/'fast.npz',allow_pickle=False) as f:
                for prefix in ('drive.','adapt.'):
                    model=mlp(28,64,3)
                    model.load_state_dict({k[len(prefix):]:torch.from_numpy(f[k]) for k in f.files if k.startswith(prefix)})
                    self.hidden.append(model.requires_grad_(False))
            return
        for name in ('crouch','launch','landing','reverse_push','reverse_land'):
            with np.load(ROOT/'ppo'/(name+'.npz'),allow_pickle=False) as f:
                for prefix in ('drive.','adapt.'):
                    model=mlp(44,64,3)
                    model.load_state_dict({k[len(prefix):]:torch.from_numpy(f[k]) for k in f.files if k.startswith(prefix)})
                    self.hidden.append(model.requires_grad_(False))

    def features(self,s):
        x=s[:,:44]
        if self.rolling:
            prior=(self.hidden[0](x[:,:28])+self.hidden[1](x[:,:28])).tanh()
            return torch.cat([x[:,:28],torch.zeros_like(x[:,28:]),s[:,44:45]/53.,prior],1)
        rev=(s[:,0]<-.9).long()*2
        k=s[:,44]
        opt=torch.where(k<24,0,torch.where(k<73,1+rev,2+rev))
        prior=torch.stack([(self.hidden[i](x)+self.hidden[i+1](x)).tanh() for i in range(0,10,2)],1)
        return torch.cat([x,k[:,None]/121.,prior[torch.arange(x.shape[0]),opt]],1)

    def forward(self,x):
        return self.adapt(x)

    def export(self,path):
        with open(path.with_suffix('.tmp'),'wb') as f:
            np.savez(f,**{'adapt.'+k:v.detach().numpy() for k,v in self.adapt.state_dict().items()})
        path.with_suffix('.tmp').replace(path)

def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    m=Expert(a.source,a.task)
    opt=torch.optim.Adam([dict(params=m.adapt.parameters(),lr=a.lr),dict(params=m.value.parameters(),lr=.0016)],eps=1e-5)
    data=np.load(a.data,allow_pickle=False)
    data=np.ascontiguousarray(data[(data[:,0]>=a.low)&(data[:,0]<=a.high)&(data[:,2]>=a.minspeed)],dtype=np.float64)
    if not len(data):
        raise ValueError("No start states match the requested speed range")
    n,t=a.envs,a.steps
    s=torch.empty(n,45);obs=torch.empty(t,n,48)
    act=torch.empty(t,n,3);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,5)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    if env.init(os.fsencode(ROOT/'scene.xml'),n,a.seed,a.threads,a.skip,s.data_ptr(),data.ctypes.data,*data.shape,a.length,a.task,a.rim):
        raise RuntimeError('bad training model or missing data')
    x=obs.view(-1,48);u=act.view(-1,3);old=mu.view(-1,3)
    start_std=torch.tensor([.14,.18,.115])*a.noise
    clock=time.monotonic()
    episode_stats=[]
    for i in range(1,a.iters+1):
        std=start_std*max(.35,1.-.7*i/a.iters)
        torch.set_num_threads(1)
        with torch.no_grad():
            for j in range(t):
                obs[j]=m.features(s)
                mu[j]=m(obs[j])
                act[j]=mu[j]+torch.randn_like(mu[j])*std
                control=torch.cat((obs[j][:,45:],act[j]),1).contiguous()
                env.advance(control.data_ptr(),s.data_ptr(),rew[j].data_ptr(),done[j].data_ptr(),stats[j].data_ptr())
            torch.set_num_threads(2)
            v=m.value(x).view(t,n)
            nxt=m.value(m.features(s)).flatten();gae=0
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
    for k,v in dict(envs=128,steps=32,epochs=3,skip=10,threads=24,length=121,seed=732,noise=.62,lr=.00085,
                    gamma=.993,lam=.958,data='pd_starts.npy',source='random',low=0.,high=60.,iters=540,
                    out='runs/pd_jump',save=30,task=0,rim=6.,minspeed=-1.5).items():
        p.add_argument('--'+k,type=type(v),default=v)
    main(p.parse_args())


