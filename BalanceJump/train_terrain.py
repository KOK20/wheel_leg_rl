"""CPU PPO, vectorized MuJoCo, frozen joint references + heading and descent specialists."""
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
    lib=ROOT/f'terrain_{os.getpid()}.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'terrain_env.cpp'),
                    '-I'+str(mj/'include'),str(next(mj.glob('libmujoco.so*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(lib)],check=True)
    dll=C.CDLL(str(lib))
    lib.unlink()
    dll.init.argtypes=[C.c_char_p]+[C.c_int]*4+[C.c_void_p,C.c_int,C.c_int]
    dll.advance.argtypes=[C.c_void_p]*5
    dll.advance.restype=dll.close_env.restype=None
    return dll

from train_turn import mlp
from terrain import Course
from tempfile import TemporaryDirectory


class Specialist(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.drive=mlp(28,64,3)
        with np.load(ROOT/'ppo/base.npz',allow_pickle=False) as f:
            self.drive.load_state_dict({k[6:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('drive.')})
        self.drive.requires_grad_(False)
        self.drop = a.task in (1,3,4)
        self.rise = a.task==4
        self.roll = a.task==3
        self.actor=mlp(30,32,3,self.drop)
        self.value=mlp(58,80,1)
        self.gain=np.array([.338,.33,.38])*(.22 if a.task==2 else 1.)
        self.impact=a.task==2
        if self.impact or self.roll or self.rise:
            self.common=nn.ModuleList()
            for name in (('through','rolling') if self.roll else ('fold','tuck','lift')):
                for prefix in ('drive.','adapt.'):
                    base=mlp(28,64,3)
                    with np.load(ROOT/'ppo'/(name+'.npz')) as f:
                        base.load_state_dict({k[len(prefix):]:torch.from_numpy(f[k])
                                              for k in f.files if k.startswith(prefix)})
                    self.common.append(base.requires_grad_(False))
        if self.drop:
            nn.init.zeros_(self.actor[4].weight)
        if a.source:
            with np.load(a.source,allow_pickle=False) as f:
                self.actor.load_state_dict({k[5:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('turn.')})
        elif not self.drop:
            with np.load(ROOT/'ppo/turn.npz',allow_pickle=False) as f:
                self.actor.load_state_dict({k[5:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('turn.')})
            # Replace the obsolete steering-command product with IMU heading error.
            self.actor[0].weight.data[:,29].zero_()

    def frozen(self,s):
        if self.roll:
            x=s[:,:28]
            first=self.common[0](x)+self.common[1](x)
            second=self.common[2](x)+self.common[3](x)
            prior=torch.where(x[:,:1]<.81, first, second)
            return torch.where(s[:,28:29]<1.,prior,self.drive(x))
        if self.rise:
            x=s[:,:28]
            k=(s[:,30]*224.).round().long()
            phase=(k>=57).long()+(k>=89).long()
            y=torch.stack([self.common[i](x)+self.common[i+1](x) for i in (0,2,4)],1)
            return torch.where(k[:,None]<158,y[torch.arange(len(x)),phase],self.drive(x))
        if not self.impact:
            return self.drive(s[:,:28])
        # Phase is scheduling metadata. It never goes into the differential actor.
        x=s[:,:28].clone()
        phase=x[:,1].long()
        x[:,1]=0.
        y=torch.stack([self.common[i](x)+self.common[i+1](x) for i in (0,2,4)],1)
        return y[torch.arange(len(x)),phase]

    def forward(self,x):
        return self.actor(x[:,:30] if self.drop else x[:,28:])

    def export(self,path):
        with open(path.with_suffix('.tmp'),'wb') as f:
            np.savez(f,gain=self.gain,sensitivity=.1,**{'turn.'+k:v.detach().numpy() for k,v in self.actor.state_dict().items()})
        path.with_suffix('.tmp').replace(path)

def initialize(env,s,a):
    scenes=['flat'] if a.task else ['flat','rough','uphill','downhill','flat','rough']*4
    with TemporaryDirectory() as tmp:
        for i,kind in enumerate(scenes):
            xml=(ROOT/'scene.xml').read_text(encoding='utf8') if kind=='flat' else Course(kind,a.seed+i).xml
            (Path(tmp)/f'{i}.xml').write_text(xml,encoding='utf8')
        if env.init(os.fsencode(tmp),a.envs,a.seed,a.threads,10,s.data_ptr(),a.task,len(scenes)):
            raise RuntimeError('Cannot load training model')

def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    m=Specialist(a)
    opt=torch.optim.Adam([dict(params=m.actor.parameters(),lr=a.lr),dict(params=m.value.parameters(),lr=.0016)],eps=1e-5)
    n,t=a.envs,a.steps
    s=torch.empty(n,58);obs=torch.empty(t,n,58)
    act=torch.empty(t,n,3);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,5)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    if a.task>=2:
        with np.load(a.data) as samples:
            rows=samples['state']
            valid=(samples['rewards'][:,1]>0) & (rows[:,0]>=31)
            if a.task==3:
                valid=((rows[:,0]<=35)&(rows[:,2]<=1.)&
                       ~((rows[:,2]>.91)&(samples['score']>-82)))
            if a.task==4:
                valid=(rows[:,0]>=35)
            starts=np.ascontiguousarray(rows[valid],np.float64)
        assert starts.shape[1]==102 and len(starts)
        env.set_impacts.argtypes=[C.c_void_p,C.c_int]
        env.set_impacts.restype=None
        env.set_impacts(starts.ctypes.data,len(starts))
    initialize(env,s,a)
    x=obs.view(-1,58);u=act.view(-1,3);old=mu.view(-1,3)
    base_std=torch.tensor([.135,.16,.125])*a.noise
    clock=time.monotonic()
    episode_stats=[]
    for i in range(1,a.iters+1):
        std=base_std*max(.25,1-.8*i/a.iters)
        torch.set_num_threads(1)
        with torch.no_grad():
            for j in range(t):
                obs[j].copy_(s)
                mu[j]=m(s)
                act[j]=mu[j]+torch.randn_like(mu[j])*std
                action=torch.cat((act[j],m.frozen(s)),1).contiguous()
                env.advance(action.data_ptr(),s.data_ptr(),rew[j].data_ptr(),done[j].data_ptr(),stats[j].data_ptr())
            torch.set_num_threads(2)
            v=m.value(x).view(t,n)
            nxt=m.value(s).flatten();gae=0
            for j in reversed(range(t)):
                gae=rew[j]-v[j]+a.gamma*(1-done[j])*(nxt+a.lam*gae)
                adv[j]=gae;nxt=v[j]
            target=(v+adv).flatten()
            mask=stats[:,:,3].bool().flatten()
            A=adv.flatten()
            if not mask.any():
                if i%a.save==0 or i==a.iters:
                    m.export(out/f'actor_{i}.npz')
                    m.export(out/'actor.npz')
                continue
            A=((A-A[mask].mean())/(A[mask].std()+1e-6))*mask.float()
            oldlog=-.5*((u-old)/std).square().sum(1)
        for _ in range(a.epochs):
            for idx in torch.randperm(n*t).chunk(4):
                y=m(x[idx])
                ratio=(-.5*((u[idx]-y)/std).square().sum(1)-oldlog[idx]).exp()
                obj=torch.minimum(A[idx]*ratio,A[idx]*ratio.clamp(.8,1.2)).mean()
                loss=-obj+.5*(m.value(x[idx]).flatten()-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.actor.parameters(),1.)
                nn.utils.clip_grad_norm_(m.value.parameters(),5.)
                opt.step()
        with torch.no_grad():kl=.5*((m(x)-old)/std).square().sum(1)[mask].mean().item()
        lr=opt.param_groups[0]['lr']
        opt.param_groups[0]['lr']=max(.000015,min(2*a.lr,lr*(.70 if kl>.030 else 1.14 if kl<.010 else 1.)))
        episode_stats.append(stats[done.bool()].clone())
        if i%10==0 or i==1:
            now=time.monotonic()
            end=torch.cat(episode_stats)
            episode_stats.clear()
            if not len(end):end=torch.zeros(1,5)
            print(f'{i} fps={n*t*(1 if i==1 else 10)/(now-clock):.0f} reward={rew.mean():.3f} yaw={stats[:,:,0].mean()*57.3:.3f} '
                  f'fall={end[:,1].mean():.3f} roll={stats[:,:,2].mean()*57.3:.2f} pitch={stats[:,:,4].mean()*57.3:.1f} kl={kl:.4f} lr={lr:.6f}',flush=True)
            clock=now
        if i%a.save==0 or i==a.iters:
            m.export(out/f'actor_{i}.npz')
            m.export(out/'actor.npz')
            torch.save(dict(iteration=i,model=m.state_dict(),optimizer=opt.state_dict(),config=vars(a)),out/'latest.pt')
    env.close_env()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(envs=144,steps=36,epochs=3,threads=24,seed=5337,noise=.55,lr=.0006,
                    gamma=.98,lam=.95,source='',iters=500,out='runs/heading',save=50,task=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--data',default='impacts.npz')
    main(p.parse_args())