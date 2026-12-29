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
    lib=ROOT/f'vec_{os.getpid()}.so'
    subprocess.run(['g++','-std=c++17','-fopenmp','-O3','-fPIC','-shared',str(ROOT/'env.cpp'),
                    '-I'+str(mj/'include'),str(next(mj.glob('libmujoco.so*'))),
                    '-Wl,-rpath,'+str(mj),'-o',str(lib)],check=True)
    dll=C.CDLL(str(lib))
    lib.unlink()
    dll.init.argtypes=[C.c_char_p]+[C.c_int]*4+[C.c_void_p,C.c_double,C.c_int]
    dll.advance.argtypes=[C.c_void_p]*5+[C.c_double]
    dll.advance.restype=dll.close_env.restype=None
    return dll

def mlp(n,h,m,bias=True):
    seq=nn.Sequential(nn.Linear(n,h,bias),nn.Tanh(),nn.Linear(h,h,bias),nn.Tanh(),nn.Linear(h,m,bias))
    for i in (0,2,4):
        nn.init.orthogonal_(seq[i].weight, (.055 if m==3 else 1.) if i==4 else 1.4)
        if bias: nn.init.zeros_(seq[i].bias)
    return seq

class PPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.drive=mlp(28,64,3)
        self.turn=mlp(26,32,3,False)
        self.critic=mlp(54,96,1)
        self.jump=mlp(28,32,3)
        self.use_jump=False
        self.adapt=mlp(28,64,3)
        nn.init.zeros_(self.adapt[-1].weight)
        self.use_adapt=False
        self.use_mix=False

    def add_mix(self, temporal=False):
        self.use_mix=True
        self.temporal=temporal
        self.parallel=mlp(28,64,3)
        self.mix=mlp(14 if temporal else 28,32,3,not temporal)
        if temporal:nn.init.orthogonal_(self.mix[4].weight,1.4)

    def actor(self,x):
        main=torch.cat((x[:,:14],x[:,27:41]),1)
        side=torch.cat((x[:,14:27],x[:,41:]),1)
        move=self.drive(main)
        if self.use_mix:
            if self.temporal:
                coeff=torch.tanh(self.mix(main[:,:14]-main[:,14:])).square()
            else:
                coeff=torch.sigmoid(self.mix(main))
            move=move+torch.lerp(self.adapt(main),self.parallel(main),coeff)
        elif self.use_adapt:
            move=move+self.adapt(main)
        if self.use_jump:
            move=move+x[:,1:2]*self.jump(main)
        return torch.cat((move,self.turn(side)),1)

    def export(self,path):
        arrays={k:v.detach().numpy() for k,v in self.state_dict().items()
                if not k.startswith('critic') and (self.use_jump or not k.startswith('jump'))
                and (self.use_adapt or not k.startswith('adapt'))}
        with open(path.with_suffix('.part'),'wb') as f:
            np.savez(f,**arrays)
        path.with_suffix('.part').replace(path)

def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.torch_threads)
    model=PPO()
    model.use_jump=a.focus in (1,3,4,6,10)
    model.use_adapt=a.focus in (3,4,6,10)
    if model.use_jump:
        model.drive.requires_grad_(False)
        model.turn.requires_grad_(False)
    actors=list(model.jump.parameters()) if model.use_jump else list(model.drive.parameters())+list(model.turn.parameters())
    if model.use_adapt:
        model.jump.requires_grad_(False)
        actors=list(model.adapt.parameters())
        if not a.resume:
            with np.load(a.base,allow_pickle=False) as f:
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=False)
        from sim import Simulation
        from policy import encode
        sim=Simulation(a.base)
        # KL regularization evaluated on the frozen PPO actor's own observations.
        states=[]
        for v in (0.,.3,.6,.8,1.,1.2,1.5,-.6,-1.,-1.5):
            sim.reset()
            prev=None
            for frame in range(363):
                j=175<=frame<193
                f=encode(sim.d.sensordata,v,0,j)[:14]
                states.append(np.concatenate((f,f if prev is None else prev)))
                sim.tick(v,0,j)
                if sim.fell():break
                prev=f
        anchor=torch.tensor(np.stack(states))
    if a.focus in (8,9):
        model.add_mix(a.focus==9)
        model.use_jump=model.use_adapt=True
        model.requires_grad_(False)
        model.critic.requires_grad_(True)
        model.mix.requires_grad_(True)
        actors=list(model.mix.parameters())
        with np.load(a.base,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=False)
        with np.load(a.second,allow_pickle=False) as f:
            model.parallel.load_state_dict({k[6:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('adapt.')})
    if a.focus==7:
        model.use_jump=model.use_adapt=True
        model.requires_grad_(False)
        model.critic.requires_grad_(True)
        model.adapt[4].requires_grad_(True)
        actors=list(model.adapt[4].parameters())
        with np.load(a.base,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=False)
    if a.focus==11:
        model.use_jump=model.use_adapt=True
        model.requires_grad_(False)
        model.critic.requires_grad_(True)
        model.jump.requires_grad_(True)
        actors=list(model.jump.parameters())
        with np.load(a.base,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=False)
    if a.focus==5:
        model.use_jump=model.use_adapt=True
        model.drive.requires_grad_(False)
        model.jump.requires_grad_(False)
        model.adapt.requires_grad_(False)
        with np.load(a.base,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=False)
        actors=list(model.turn.parameters())
    opt=torch.optim.Adam([dict(params=actors,lr=a.lr),
                          dict(params=model.critic.parameters(),lr=.0015)],eps=1e-5)
    start=0
    if a.resume:
        ckpt=torch.load(a.resume,map_location='cpu',weights_only=True)
        missing,extra=model.load_state_dict(ckpt['model'],strict=False)
        assert not extra and all(k.startswith(('jump.','adapt.')) for k in missing)
        if a.finetune and model.use_jump:
            model.critic[4].weight.data.zero_()
            model.critic[4].bias.data.zero_()
        if not a.finetune:
            opt.load_state_dict(ckpt['opt'])
            start=ckpt['iteration']
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    n,t=a.envs,a.horizon
    assert n*t%a.batches==0
    limit=ckpt.get('level',a.begin) if a.resume and not a.finetune else a.begin
    def stage(i):return limit if a.adaptive else min(a.end,a.begin+i/a.ramp)
    nstep=npass=0
    env=simulator()
    state=torch.empty(n,54)
    err=env.init(os.fsencode(ROOT/'scene.xml'),n,a.seed+start,a.threads,a.substeps,state.data_ptr(),stage(start),a.focus)
    if err:raise RuntimeError(f'Invalid scene ({err})')
    obs=torch.empty(t,n,54);act=torch.empty(t,n,6);means=torch.empty_like(act)
    val=torch.empty(t,n);rew=torch.empty_like(val);done=torch.empty_like(val)
    adv=torch.empty_like(val);log=torch.empty(t,n,9)
    x=obs.flatten(0,1);actions=act.flatten(0,1);old=means.flatten(0,1)
    last=time.monotonic()
    for i in range(start+1,a.iters+1):
        torch.set_num_threads(1)
        level=stage(i)
        std=torch.tensor([.14,.18,.155,.035,.035,.048])*a.noise*max(.53,1.-level*.27)
        if a.focus==2:std[3:]*=.5
        if a.focus==3:std[3:]*=.24
        if a.focus==4:std[3:]*=.08
        if a.focus==5:std[:3]*=.08
        if a.focus==6:std[3:]*=.09
        if a.focus==7:std[3:]*=.12
        if a.focus in (8,9,10):std[3:]*=.1
        with torch.no_grad():
            for j in range(t):
                obs[j].copy_(state)
                means[j]=model.actor(state)
                scale=state[:,1:2] if a.focus in (1,11) else 1.
                act[j]=means[j]+std*torch.randn_like(means[j])*scale
                env.advance(act[j].data_ptr(),state.data_ptr(),rew[j].data_ptr(),
                            done[j].data_ptr(),log[j].data_ptr(),level)
            torch.set_num_threads(a.torch_threads)
            val.copy_(model.critic(x).view(t,n))
            nxt=model.critic(state).flatten()
            gae=0
            for j in reversed(range(t)):
                disc=(1-done[j])*a.gamma
                # A time limit truncates a rollout without a physical failure.
                # Bootstrap from the last in-episode value, never the next reset.
                bootstrap=(done[j]-log[j,:,4])*val[j]*a.gamma
                gae=rew[j]+bootstrap-val[j]+disc*(nxt+a.lam*gae)
                adv[j]=gae;nxt=val[j]
            target=(val+adv).flatten()
            active=torch.where(x[:,1]>.5)[0] if a.focus in (1,11) else torch.arange(n*t)
            if len(active)<32:continue
            aa=adv.flatten()[active]
            advantages=((adv-aa.mean())/(aa.std()+1e-6)).flatten()
            logp=-.5*(((actions-old)/std)**2).sum(1)
        losses=[]
        for _ in range(a.epochs):
            for idx,vi in zip(active[torch.randperm(len(active))].chunk(a.batches),torch.randperm(n*t).chunk(a.batches)):
                batch=x[idx];mu=model.actor(batch)
                lp=-.5*(((actions[idx]-mu)/std)**2).sum(1)
                ratio=(lp-logp[idx]).exp()
                at=advantages[idx]
                policy=-torch.minimum(ratio*at,ratio.clamp(.8,1.2)*at).mean()
                vf=(model.critic(x[vi]).flatten()-target[vi]).square().mean()
                loss=policy+.5*vf
                if a.focus in (3,4,6,10):
                    prior=anchor[torch.randint(len(anchor),(512,))]
                    correction=model.adapt(prior)
                    loss=loss+a.anchor*correction.square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.drive.parameters(),1.)
                nn.utils.clip_grad_norm_(model.turn.parameters(),1.)
                nn.utils.clip_grad_norm_(model.jump.parameters(),1.)
                nn.utils.clip_grad_norm_(model.adapt.parameters(),1.)
                if model.use_mix:nn.utils.clip_grad_norm_(model.mix.parameters(),1.)
                nn.utils.clip_grad_norm_(model.critic.parameters(),5.)
                opt.step()
                losses.append(vf.item())
        with torch.no_grad():
            divergence=.5*(((model.actor(x[active])-old[active])/std)**2).sum(1).mean().item()
        lr=opt.param_groups[0]['lr']
        if a.adaptive:
            ended=(log[:,:,5]>0)&(log[:,:,6]==2)
            nstep+=ended.sum().item()
            npass+=(ended&(log[:,:,4]==0)&(log[:,:,8]>0)).sum().item()
            if nstep>=900:
                good=npass/nstep
                limit=min(a.end,max(a.begin,limit+max(-.009,min(.015,(good-.57)*.065))))
                nstep=npass=0
        fac=1.15 if divergence<.009 else (.72 if divergence>.026 else 1)
        opt.param_groups[0]['lr']=max(.00001,min(a.lr*2,lr*fac))
        if i%a.report==0 or i==1 or i==a.iters:
            now=time.monotonic()
            stat=log.reshape(-1,9)
            ended=stat[:,5]>0
            eps=stat[ended]; jumps=eps[eps[:,6]==1];curbs=eps[eps[:,6]==2]
            def avg(b):return b.mean().item() if b.numel() else -1.
            print(f'{i} lv={level:.2f} fps={n*t*(1 if i==1 else a.report)/(now-last):.0f} '
                  f'r={rew.mean():.3f} len={avg(eps[:,5]):.0f} fail={avg(eps[:,4]):.2f} '
                  f've={avg(stat[:,0]):.3f} p={avg(stat[:,1]):.3f} z={avg(stat[:,2]):.3f} '
                  f'we={avg(stat[:,3]):.2f} jump={avg(jumps[:,7]):.3f} curb={avg(curbs[:,8]):.2f} '
                  f'kl={divergence:.4f} lr={lr:.6f} vf={np.mean(losses):.2f}',flush=True)
            last=now
        if i%a.save==0 or i==a.iters:
            state_dict=dict(iteration=i,model=model.state_dict(),opt=opt.state_dict(),level=limit,config=vars(a))
            torch.save(state_dict,out/'tmp.pt')
            (out/'tmp.pt').replace(out/'latest.pt')
            model.export(out/'policy.npz')
            model.export(out/f'policy_{i}.npz')
            if i%200==0:
                torch.save(state_dict,out/f'step_{i}.pt')
    env.close_env()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,default in dict(seed=71,threads=28,torch_threads=3,envs=512,horizon=48,focus=0,
                             batches=6,epochs=4,substeps=5,iters=3200,ramp=850.,
                             begin=0.,end=1.85,noise=1.,gamma=.992,lam=.95,lr=.0004,
                             report=10,save=50,out='runs/main',resume='',base='base.npz',second='',anchor=25.).items():
        p.add_argument('--'+name,default=default,type=type(default))
    p.add_argument('--finetune',action='store_true')
    p.add_argument('--adaptive',action='store_true',help='Adjust curb height using completed training episodes')
    train(p.parse_args())
