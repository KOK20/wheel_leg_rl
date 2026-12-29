"""Two context-dependent categorical PPO heads in one joint 2,000-update run.
For each decision the cached MuJoCo branch is a deterministic environment.
Each batch samples actions from the current actor. The value is the exact
expectation across that context's actions under the detached on-policy probabilities.
"""
from pathlib import Path
import copy, json, os
import numpy as np
import torch
from torch import nn
from pass_choice import weights as prior,HOME
from summit_policy import RUNS
from recovery_eval import parameters
from train_turn import mlp

SEED=885960
ROUNDS=2000
EPOCHS=4
BATCH=(768,256)
def dataset(name):
    def read(path):
        with np.load(path) as z:
            return z['x'],z['results'],z['jobs'] if 'jobs' in z else z['seeds']
    x,m,j=read(RUNS/name/'bank.npz')
    if name=='edge':
        old=read(HOME/'choice/bank.npz')
        x,m,j=(np.concatenate((a,b)) for a,b in zip((x,m,j),old))
        height=np.array([parameters(int(seed),'angle',int(i))['height_mm'] if t else 0 for seed,t,i in j])
        hi=torch.tensor(height>=35).float()
        ok,fall,tilt,lateral,elapsed=torch.from_numpy(m).float().unbind(-1)
        # Normalized around the lane boundary. Never reward a quick failure.
        margin=((lateral-.23)/.27).clamp(0.,1.)
        R=(2.45+.9*hi[:,None])*ok-1.38*fall-.24*margin.square()-.10*(tilt/8.).clamp(max=3)
        R+=ok*(.16*(1-margin)+.08*((4.7-elapsed)/2.).clamp(0,1))
        # Retain a floor for easier and single-wheel impacts.
        focus=.8+.38*hi+.8*(ok.amax(1)>ok.amin(1)).float()+.5*torch.from_numpy(height==0).float()
    else:
        alive,fall,tilt,dist,drift,velocity,yaw,both,arrived=torch.from_numpy(m).float().unbind(-1)
        # Velocity, progress and tracking discourage freezing or accelerating
        # off course. Strong success credit needs both traction and low drift.
        corridor=torch.exp(-(drift/.53).square())
        fit=torch.exp(-.5*(velocity/.56).square()-.4*(yaw/1.5).square())
        progress=(dist/1.25).clamp(0.,1.)
        R=1.75*alive-1.45*fall+2.3*arrived-.45*(tilt/11.).clamp(max=3)
        R+=alive*(.75*progress+.95*corridor+.92*fit+.96*both+.53*both*corridor)
        R-=.37*(drift/.57).clamp(max=2)+.24*(velocity/.55).clamp(max=3)
        R[:,0]+=.13
        focus=torch.ones(len(x))
    assert np.isfinite(x).all() and torch.isfinite(R).all()
    return torch.from_numpy(x).float(),R,focus

class Head:
    def __init__(self,name,n):
        self.name,self.n=name,n
        x,self.r,self.focus=dataset(name)
        if name=='edge':
            # Warm-start from the deployed 140 x 48 x 48 x 8 selector; append
            # extra hidden units with zero output weights for identical initial logits.
            base=prior('75')
            self.mu,self.sig=map(torch.from_numpy,(base['mean'],base['std']))
            self.net=mlp(x.shape[1],112,self.r.size(1))
            with torch.no_grad():
                for i in (0,2,4):
                    w=torch.from_numpy(base[f'{i}.weight'])
                    self.net[i].weight[:w.size(0)].zero_()
                    self.net[i].weight[:w.size(0),:w.size(1)]=w
                    self.net[i].bias[:w.size(0)]=torch.from_numpy(base[f'{i}.bias'])
        else:
            self.mu=x.mean(0)
            self.sig=x.std(0).clamp_min(.02)
            self.net=mlp(x.shape[1],64,self.r.size(1))
            with torch.no_grad():
                self.net[4].weight.mul_(.035)
                self.net[4].bias[0]=1.3
        self.z=((x-self.mu)/self.sig).clamp(-4.,4.)
        self.ema=copy.deepcopy(self.net).requires_grad_(False)

    @torch.no_grad()
    def sample(self,i):
        # Context selection and reward can use ground truth. Only the five
        # sensor frames (three in motion) are presented to the actors.
        idx=torch.multinomial(self.focus,self.n,replacement=True)
        s=self.z[idx]
        s=s+torch.randn_like(s)*(.018 if self.name=='edge' else .027)
        oldlog=self.net(s).log_softmax(-1)
        prob=oldlog.exp()
        a=torch.multinomial(prob,1)
        all_r=self.r[idx]
        ret=all_r.gather(1,a)
        adv=ret-(prob*all_r).sum(-1,keepdim=True)
        self.batch=(s,a,oldlog.gather(1,a),adv/adv.std().clamp_min(.25))
        return ret.mean().item()

    def loss(self,i):
        s,a,old,adv=self.batch
        logp=self.net(s).log_softmax(-1)
        ratio=(logp.gather(1,a)-old).exp()
        clipped=torch.minimum(ratio*adv,ratio.clamp(.82,1.18)*adv)
        entropy=-(logp*logp.exp()).sum(-1).mean()
        return -clipped.mean()-(.084-.047*i/ROUNDS)*entropy

    @torch.no_grad()
    def update(self,i):
        for a,b in zip(self.ema.parameters(),self.net.parameters()):
            a.lerp_(b,max(.043,1/i))
        s,act,old,_=self.batch
        delta=self.net(s).log_softmax(-1).gather(1,act)-old
        return float((delta.exp()-1-delta).mean())

    def export(self,i):
        arrays={k:v.detach().numpy() for k,v in self.ema.state_dict().items()}
        assert all(np.isfinite(v).all() for v in arrays.values())
        path=RUNS/self.name/f'actor_{i}.npz'
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f,**arrays,mean=self.mu.numpy(),std=self.sig.numpy())
        path.with_suffix('.tmp').replace(path)

def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    assert not (RUNS/'latest.pt').exists()
    heads=[Head(k,n) for k,n in zip(('edge','motion'),BATCH)]
    params=[dict(params=h.net.parameters(),lr=lr) for h,lr in zip(heads,(.00047,.00040))]
    opt=torch.optim.AdamW(params,eps=1.e-5,weight_decay=.012)
    print('contexts',*[len(h.z) for h in heads],flush=True)
    returns=[];kls=[]
    for i in range(1,ROUNDS+1):
        for g,start in zip(opt.param_groups,(.00047,.00040)):
            g['lr']=start*(1-.76*i/ROUNDS)
        returns.append([h.sample(i) for h in heads])
        for epoch in range(EPOCHS):
            loss=sum(h.loss(i) for h in heads)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for h in heads:nn.utils.clip_grad_norm_(h.net.parameters(),.65,error_if_nonfinite=True)
            opt.step()
        kls.append([h.update(i) for h in heads])
        if i%20==0:
            print(i,'return',*np.mean(returns,0).round(6),'kl',*np.mean(kls,0).round(6),flush=True)
            returns=[];kls=[]
        if i%100==0:
            for h in heads:h.export(i)
            state=dict(update=i,seed=SEED,batch=BATCH,epochs=EPOCHS,
                       optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                       models={h.name:h.net.state_dict() for h in heads},
                       ema={h.name:h.ema.state_dict() for h in heads})
            torch.save(state,RUNS/'pending.pt')
            (RUNS/'pending.pt').replace(RUNS/'latest.pt')
if __name__=='__main__':main()
