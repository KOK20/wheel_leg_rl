"""PPO continuation of the deployed landing weights and the original fixed launch."""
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
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'pass_jump.cpp'),
                    '-I'+str(mj/'include'),str(next(mj.glob('libmujoco.so*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(lib)],check=True)
    dll=C.CDLL(str(lib))
    lib.unlink()
    dll.init.argtypes=[C.c_char_p]+[C.c_int]*3+[C.c_void_p,C.c_int]
    dll.curriculum.argtypes=[C.c_int]
    dll.curriculum.restype=None
    dll.advance.argtypes=[C.c_void_p]*5
    dll.advance.restype=dll.close_env.restype=None
    return dll

from train_turn import Steering, mlp
from arena import Arena, ARENAS, TRAIN_SEED
from tempfile import TemporaryDirectory


class Reflex(Steering):
    def __init__(self,a):
        import copy
        from train_pd import Expert
        super().__init__(a)
        self.variant=a.variant
        self.scale=(0.,0.,.16,.25)[a.variant]
        self.launch=copy.deepcopy(self.turn).requires_grad_(False)
        with np.load('reward_final/landing/actor_300.npz') as src:
            self.launch.load_state_dict({k[5:]:torch.from_numpy(src[k]) for k in src.files if k.startswith('turn.')})
        self.value=mlp(59,96,1)
        self.actor=nn.ModuleList([self.turn])
        if self.scale:
            correction=mlp(45,48,3)
            nn.init.zeros_(correction[4].weight)
            nn.init.zeros_(correction[4].bias)
            with np.load(a.source) as src:
                assert float(src['scale'])==self.scale
                correction.load_state_dict({k[7:]:torch.from_numpy(src[k]) for k in src.files if k.startswith('settle.')})
            self.actor.append(correction)
        self.prior=Expert('ppo/pd_jump.npz',2).requires_grad_(False)
        k=torch.arange(121)
        slot=torch.where(k<24,k,torch.where(k<73,k-10,k-73))
        self.clock=2*torch.exp(-((slot[:,None]-6*torch.arange(16))/5.)**2)

    def forward(self,x):
        u=self.turn(x[:,28:58])
        if not self.scale:return u
        y=torch.cat([x[:,:28],x[:,28:41].abs(),x[:,54:55].abs(),
                     x[:,57:58].abs(),x[:,58:59]/100.,x[:,23:24]],1)
        return torch.cat([u,self.actor[1](y)],1)

    def command(self,s,u):
        k=s[:,58].long()
        early=(k<65)[:,None]
        raw=torch.where(early,self.launch(s[:,28:58]),u[:,:3])
        ramp=((k-68.)/17.).clamp(0.,1.)*((285.-k)/34.).clamp(0.,1.)
        correction=(self.scale*ramp[:,None]*u[:,3:].tanh()) if self.scale else torch.zeros_like(raw)
        y=torch.cat([s[:,:28],self.clock[k.clamp(0,120)],s[:,58:59]],1)
        feats=self.prior.features(y)
        jumping=((k>=0)&(k<121))[:,None]
        common=torch.where(jumping,feats[:,45:],self.drive(s[:,:28]).tanh())
        diff=raw.tanh()*torch.tensor(self.gain,dtype=s.dtype)
        feats[:,45:]=.5*((common+diff).clamp(-1.,1.)+(common-diff).clamp(-1.,1.))+correction
        residual=correction+jumping*.7*self.prior(feats).tanh()
        return torch.cat([raw,common,residual],1).contiguous()

    def export(self,path):
        out=dict(gain=self.gain,sensitivity=.1,task=0,variant=self.variant,scale=self.scale)
        for model,tag in zip(self.actor,['turn','settle']):
            out.update({tag+'.'+k:v.detach().numpy() for k,v in model.state_dict().items()})
        with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**out)
        path.with_suffix('.tmp').replace(path)
        
def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    m=Reflex(a)
    opt=torch.optim.Adam([dict(params=m.actor.parameters(),lr=a.lr),dict(params=m.value.parameters(),lr=.0016)],eps=1e-5)
    n,t=a.envs,a.steps
    s=torch.empty(n,59);obs=torch.empty(t,n,59)
    dim=6 if m.scale else 3
    act=torch.empty(t,n,dim);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,6)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    with TemporaryDirectory() as tmp:
        for stage,amp in enumerate((.4,.7,1.)):
            for j,key in enumerate(ARENAS):
                xml=Arena(key,TRAIN_SEED+16000+stage*211+100*a.variant,(.76,.94,1.06)[stage]).xml
                (Path(tmp)/f'{5*stage+j}.xml').write_text(xml,encoding='utf8')
        if env.init(os.fsencode(tmp),n,a.seed,a.threads,s.data_ptr(),a.variant):
            raise RuntimeError('Cannot load training arenas')
    x=obs.view(-1,59);u=act.view(-1,dim);old=mu.view(-1,dim)
    base_std=torch.tensor([.135,.16,.125]+([.16,.18,.19] if m.scale else []))*a.noise
    clock=time.monotonic()
    norm=lambda x:torch.cat((x[:,:58],x[:,58:59]/160.),1)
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
                action=m.command(s,act[j])
                env.advance(action.data_ptr(),s.data_ptr(),rew[j].data_ptr(),done[j].data_ptr(),stats[j].data_ptr())
            torch.set_num_threads(2)
            v=m.value(norm(x)).view(t,n)
            nxt=m.value(norm(s)).flatten();gae=0
            for j in reversed(range(t)):
                gae=rew[j]-v[j]+a.gamma*(1-done[j])*(nxt+a.lam*gae)
                adv[j]=gae;nxt=v[j]
            target=(v+adv).flatten()
            A=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            oldlog=-.5*((u-old)/std).square().sum(1)
        # Ignore transitions before operator activation in the actor loss.
        active=(x[:,58]>=65).float()
        for _ in range(a.epochs):
            for idx in torch.randperm(n*t).chunk(4):
                y=m(x[idx])
                ratio=(-.5*((u[idx]-y)/std).square().sum(1)-oldlog[idx]).exp()
                obj=(active[idx]*torch.minimum(A[idx]*ratio,A[idx]*ratio.clamp(.8,1.2))).sum()/active[idx].sum().clamp_min(1)
                loss=-obj+.5*(m.value(norm(x[idx])).flatten()-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.actor.parameters(),1.)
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
            if not len(end):end=torch.zeros(1,6)
            if not torch.isfinite(stats).all() or not torch.isfinite(rew).all() or stats[:,:,5].max()>1. or stats[:,:,5].min()<0.:raise RuntimeError('Invalid telemetry')
            if i==1 and stats[:,:,5].max().item()<.1:raise RuntimeError('No bilateral wheel support at reset')
            print(f'{i} fps={n*t*(1 if i==1 else 10)/(now-clock):.0f} reward={rew.mean():.3f} err={stats[:,:,0].mean():.3f} '
                  f'load={stats[:,:,5].mean():.3f} fall={end[:,1].mean():.3f} steady={end[:,3].mean():.1f} roll={stats[:,:,2].mean()*57.3:.2f} pitch={stats[:,:,4].mean()*57.3:.1f} kl={kl:.4f} lr={lr:.6f}',flush=True)
            clock=now
        if i%a.save==0 or i==a.iters:
            m.export(out/f'actor_{i}.npz')
            m.export(out/'actor.npz')
            torch.save(dict(iteration=i,model=m.state_dict(),optimizer=opt.state_dict(),config=vars(a)),out/'latest.pt')
    env.close_env()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(envs=120,steps=40,epochs=3,threads=15,variant=1,seed=54167,noise=.46,lr=.00048,
                    gamma=.991,lam=.957,source='reward_final/landing/actor_300.npz',iters=500,
                    out='runs/recovery',save=50).items():
        p.add_argument('--'+k,type=type(v),default=v)
    args=p.parse_args()
    args.task,args.scale=9,2.6
    main(args)
