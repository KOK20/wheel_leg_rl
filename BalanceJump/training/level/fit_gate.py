"""Offline simulation labels for the impact classifier. Input is 3 sensor frames."""
import numpy as np
import torch
from torch import nn
import argparse
from policy import encode

def main(a):
    rows=np.load(a.input,allow_pickle=False)
    if a.extra:rows=np.vstack((rows,np.load(a.extra,allow_pickle=False)))
    # Sample snapshots after the first normal PPO update following impact.
    assert rows.shape[1]==129
    v=rows[:,2]
    now=np.stack([encode(s,x,0,False) for s,x in zip(rows[:,46:74],v)])[:,:14]
    seq=np.column_stack((rows[:,101:],now))
    dist=rows[:,0]
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    idx=np.random.default_rng(a.seed).permutation(len(rows))
    split=round(len(rows)*.8)
    train,test=idx[:split],idx[split:]
    mean=seq[train].mean(0)
    scale=np.maximum(.004,seq[train].std(0))
    x=torch.tensor(np.clip((seq-mean)/scale,-7,7),dtype=torch.float32)
    y=torch.tensor(dist>=35,dtype=torch.float32)
    net=nn.Sequential(nn.Linear(42,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for i in range(310):
        for b in torch.as_tensor(train)[torch.randperm(len(train))].split(384):
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[b]).flatten(),y[b])
            opt.zero_grad();loss.backward();opt.step()
        if i in (99,199):opt.param_groups[0]['lr']*=.45
    with torch.no_grad():
        score=net(x).flatten().numpy()
        print('validation high / trials by height')
        for l,r in [(22,30),(30,33),(33,34),(34,35),(35,36),(36,40),(40,50),(50,61)]:
            subset=test[(dist[test]>=l)&(dist[test]<r)]
            print(l,r,int((score[subset]>0).sum()),len(subset))
    np.savez(a.out,mean=mean,scale=scale,**{k:t.detach().numpy() for k,t in net.state_dict().items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='early.npy')
    p.add_argument('--seed',default=817,type=int)
    p.add_argument('--extra',default='')
    p.add_argument('--out',default='gate2.npz')
    main(p.parse_args())
