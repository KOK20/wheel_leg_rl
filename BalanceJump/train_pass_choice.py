"""One-decision categorical PPO for the post-impact option using cached simulator outcomes."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from pass_choice import HOME,MENU,predict
from train_turn import mlp

def main():
    torch.manual_seed(149910)
    torch.set_num_threads(1)
    out=HOME/'choice'
    with np.load(out/'bank.npz') as f:
        x=torch.from_numpy(f['x'])
        measures=torch.from_numpy(f['results']).float()
        specs=f['jobs']
    assert len(x)>1100 and x.shape==(len(specs),140) and measures.shape==(len(x),len(MENU),5)
    # No seed, map, geometry, future state or contact label enters either MLP.
    mean=x.mean(0)
    std=x.std(0).clamp_min(.012)
    z=((x-mean)/std).clamp(-4,4)
    ok,fall,tilt,lateral,duration=measures.unbind(-1)
    reward=2.25*ok-.65*fall-.09*(tilt/8).clamp(max=3)-.15*(lateral/.45).clamp(max=1.3)
    actor=mlp(x.size(1),48,len(MENU))
    critic=mlp(x.size(1),64,1)
    with torch.no_grad():
        actor[4].weight.mul_(.04)
        actor[4].bias[0]=.20
    opt=torch.optim.Adam([dict(params=actor.parameters(),lr=.0013),
                          dict(params=critic.parameters(),lr=.0022)],eps=1e-5)
    for i in range(1,251):
        with torch.no_grad():
            idx=torch.randint(len(z),(768,))
            s=z[idx]
            old=Categorical(logits=actor(s))
            action=old.sample()
            oldlog=old.log_prob(action)
            # A single action is chosen per episode. It determines the entire
            # continuation, so the terminal reward is the exact Monte Carlo return.
            ret=reward[idx,action]
            adv=ret-critic(s).flatten()
            adv=(adv-adv.mean())/(adv.std()+1e-6)
        for step in range(4):
            new=Categorical(logits=actor(s))
            ratio=(new.log_prob(action)-oldlog).exp()
            clip=torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))
            value=(critic(s).flatten()-ret).square().mean()
            loss=-clip.mean()+.5*value-.045*new.entropy().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),.6)
            nn.utils.clip_grad_norm_(critic.parameters(),1.5)
            opt.step()
        if i%25==0:
            with torch.no_grad():
                ids=actor(z).argmax(-1)
                print(i,'train_return',round(float(ret.mean()),4),'train_pass',round(float(ok[torch.arange(len(x)),ids].mean()),5),
                      'choices',ids.bincount(minlength=len(MENU)).tolist(),flush=True)
                weights=dict(mean=mean.numpy(),std=std.numpy(),**{k:v.numpy() for k,v in actor.state_dict().items()})
                assert all(predict(weights,x[j].numpy())==int(ids[j]) for j in range(len(x)))
                np.savez(out/f'actor_{i}.npz',**weights)
    torch.save(dict(iteration=i,model=actor.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),seed=149910,
               contexts=len(x),batch=768),out/'latest.pt')
if __name__=='__main__':main()
