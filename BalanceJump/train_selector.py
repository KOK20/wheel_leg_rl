"""One-step categorical PPO. Rewards are paired full physics rollouts at a shared onset."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_turn import mlp

def train(file,out,seed=701):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with np.load(file) as f:
        x=torch.from_numpy(f['x']);scores=torch.from_numpy(f['scores'])
        r=torch.from_numpy(f['r'])
    mean=x.mean(0);scale=x.std(0).clamp_min(.01)
    y=((x-mean)/scale).clamp(-4,4)
    actor=mlp(x.size(1),24,r.size(1))
    critic=mlp(x.size(1),32,1)
    opt=torch.optim.Adam([{'params':actor.parameters(),'lr':.0025},{'params':critic.parameters(),'lr':.007}])
    for it in range(1,161):
        with torch.no_grad():
            idx=torch.randint(len(y),(1024,))
            z=y[idx]
            pi=torch.distributions.Categorical(logits=actor(z))
            u=pi.sample()
            returns=r[idx,u]
            adv=returns-critic(z).flatten()
            adv=(adv-adv.mean())/adv.std().clamp_min(.01)
            old=pi.log_prob(u)
        for _ in range(3):
            dist=torch.distributions.Categorical(logits=actor(z))
            ratio=(dist.log_prob(u)-old).exp()
            obj=torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
            loss=-obj-.065*dist.entropy().mean()+.33*(critic(z).flatten()-returns).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        if it%40==0:
            choice=actor(y).argmax(1)
            print(it,'train successes',int(scores[torch.arange(len(y)),choice].sum()),'selections',choice.bincount())
            np.savez(out/f'select_{it}.npz',mean=mean.numpy(),scale=scale.numpy(),
                     **{'gate.'+k:v.numpy() for k,v in actor.state_dict().items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--file',default='impact_bank.npz')
    p.add_argument('--out',default='select')
    train(**vars(p.parse_args()))