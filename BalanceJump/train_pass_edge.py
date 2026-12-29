"""Fine-tune the deployed contact option, optionally freezing its common correction."""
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
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'pass_edge.cpp'),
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
        super().__init__(a)
        self.variant=a.edge
        self.finish=a.edge>=6
        self.edge=3 if self.finish else 0
        self.advanced=a.advanced
        self.value=mlp(59,96,1)
        self.actor=nn.ModuleList([self.turn])
        if self.edge:
            extra=mlp(45,48,3)
            nn.init.zeros_(extra[4].weight)
            self.actor.append(extra)
            with np.load(a.source) as archive:
                if 'impact.0.weight' in archive:
                    extra.load_state_dict({k[7:]:torch.from_numpy(archive[k]) for k in archive.files if k.startswith('impact.')})
            if self.variant in (7,8):
                # The deployed correction remains the prior for an extra common-mode residual.
                import copy
                self.seed_net=copy.deepcopy(extra).requires_grad_(False)
                with np.load(a.source) as src:
                    assert self.variant==int(src['variant'])==8
                    self.seed_net.load_state_dict({k[6:]:torch.from_numpy(src[k]) for k in src.files if k.startswith('prior.')})
                if a.lock:extra.requires_grad_(False)
            if self.edge==3:
                from train_terrain import Specialist
                from types import SimpleNamespace
                self.climb=Specialist(SimpleNamespace(task=2,source='')).requires_grad_(False)
        else:
            # Fold deployment's roll gain into the same current/history columns.
            with np.load(a.source) as archive, torch.no_grad():
                g=float(archive.get('roll_gain',1.))
                self.turn[0].weight[:,[1,2,4,14,15,17]]*=g
            from train_pd import Expert
            self.prior=Expert('ppo/pd_jump.npz',2).requires_grad_(False)
            if self.advanced:
                extra=mlp(30,48,12,False)
                nn.init.zeros_(extra[4].weight)
                self.actor.append(extra)
            k=torch.arange(121)
            slot=torch.where(k<24,k,torch.where(k<73,k-10,k-73))
            self.clock=(2*torch.exp(-((slot[:,None]-6*torch.arange(16))/5.)**2))

    def forward(self,x):
        u=self.turn(x[:,28:58])
        if self.advanced:
            k=x[:,58]
            phase=(k>=37).long()+(k>=77).long()+(k>=121).long()
            y=self.actor[1](x[:,28:58]).view(-1,4,3)
            return u+y[torch.arange(len(k)),phase]*(k>=0)[:,None]
        if not self.edge:return u
        return torch.cat((u,self.actor[1](self.inputs(x))),1)

    def inputs(self,x):
        y=torch.cat([x[:,:28],x[:,28:41].abs(),x[:,54:55].abs(),
                    x[:,57:58].abs(),x[:,58:59]/100.,x[:,23:24]],1)
        return y

    def command(self,s,u):
        drive=self.drive(s[:,:28]).tanh()
        if self.edge:
            if self.edge==3:
                k=s[:,58]
                a=s[:,:28].clone()
                a[:,1]=(k>=(39 if self.variant==8 else 45)).float()+(k>=(64 if self.variant==8 else 74)).float()
                drive=torch.where(((k>=0)&(k<(166 if self.finish else 158)))[:,None],self.climb.frozen(a).tanh(),drive)
            adapt=.39*u[:,3:].tanh()
            if self.variant in (7,8):
                ramp=((k-(48 if self.variant==8 else 60))/12.).clamp(0.,1.)[:,None]
                scale=1.32 if self.variant==8 else 1.02
                adapt=.39*self.seed_net(self.inputs(s)).tanh()+scale*ramp*u[:,3:].tanh()
            return torch.cat([u[:,:3],drive,adapt],1).contiguous()
        k=s[:,58].long()
        y=torch.cat([s[:,:28],self.clock[k.clamp(0,120)],s[:,58:59]],1)
        feats=self.prior.features(y)
        common=torch.where(((k>=0)&(k<121))[:,None],feats[:,45:],drive)
        return torch.cat([u,common,.7*self.prior(feats).tanh()],1).contiguous()

    def export(self,path):
        out=dict(gain=self.gain,sensitivity=.1,task=6 if self.finish else 0,variant=self.variant)
        if self.variant in (7,8):
            out.update({'prior.'+k:v.detach().numpy() for k,v in self.seed_net.state_dict().items()})
        for model,tag in zip(self.actor,['turn','phase' if self.advanced else 'impact']):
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
    dim=6 if a.edge else 3
    act=torch.empty(t,n,dim);mu=torch.empty_like(act)
    rew=torch.empty(t,n);done=torch.empty_like(rew);adv=torch.empty_like(rew)
    stats=torch.empty(t,n,6)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    env=simulator()
    with TemporaryDirectory() as tmp:
        for stage,amp in enumerate((.4,.7,1.)):
            for j,key in enumerate(ARENAS):
                xml=(ROOT/'scene.xml').read_text(encoding='utf8') if a.edge else Arena(key,TRAIN_SEED+stage*257+1000,(.6,.87,1.)[stage]).xml
                if a.edge>=2:
                    xml=xml.replace('size="2 1.2 .04"',f'size=".193 {".059" if j<(1 if a.edge==8 else 2) else "2.1"} .04"')
                    xml=xml.replace('friction="1 .001 .0001"','friction="1 .0015 .0001"').replace('solref=".009 1" solimp=".87 .986 .001"','solref=".011 1" solimp=".96 .995 .001"')
                (Path(tmp)/f'{5*stage+j}.xml').write_text(xml,encoding='utf8')
        if env.init(os.fsencode(tmp),n,a.seed,a.threads,s.data_ptr(),4 if a.advanced else a.edge):
            raise RuntimeError('Cannot load training arenas')
    x=obs.view(-1,59);u=act.view(-1,dim);old=mu.view(-1,dim)
    base_std=torch.tensor([.135,.16,.125]+([.16,.18,.19] if a.edge else []))*a.noise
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
                if a.lock:act[j,:,3:]=mu[j,:,3:]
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
        active=(x[:,58]>=0).float()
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
    for k,v in dict(envs=120,steps=40,epochs=3,threads=15,edge=0,advanced=0,lock=0,seed=54167,noise=.46,lr=.00048,
                    gamma=.991,lam=.957,source='ppo/arena_turn.npz',iters=500,
                    out='runs/recovery',save=50).items():
        p.add_argument('--'+k,type=type(v),default=v)
    args=p.parse_args()
    args.task,args.scale=9,2.6
    main(args)
