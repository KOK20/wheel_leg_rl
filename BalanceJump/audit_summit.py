"""Verify the 2,000 clipped PPO updates, provenance, and both deployed NumPy actors."""
from train_summit import *
from pass_choice import predict
from freeze_pass import hashes
from summit_policy import ROOT
import mujoco
import sys

def main():
    torch.set_num_threads(1)
    state=torch.load(RUNS/'latest.pt',weights_only=True,map_location='cpu')
    assert state['update']==ROUNDS==2000 and state['epochs']==EPOCHS==4
    assert state['batch']==BATCH and state['seed']==SEED
    assert {int(v['step']) for v in state['optimizer']['state'].values()}=={EPOCHS*ROUNDS}
    log=(RUNS/'train.log').read_text().splitlines()
    assert [int(s.split()[0]) for s in log if 'return' in s]==list(range(20,2001,20))
    assert all(np.isfinite(float(y)) for s in log if 'return' in s for y in s.split()[2:4]+s.split()[5:])
    report=dict(rounds=ROUNDS,batch=BATCH,seed=SEED,optimizer_steps=ROUNDS*EPOCHS,
                decisions=ROUNDS*sum(BATCH),mujoco=mujoco.__version__,torch=str(torch.__version__),
                python=sys.version.split()[0],heads={})
    for key,n in zip(('edge','motion'),BATCH):
        d=RUNS/key
        x,r,_=dataset(key)
        with np.load(d/'bank.npz') as z:
            rows,zdim=z['x'].shape
            assert np.isfinite(z['x']).all() and np.isfinite(z['results']).all()
            assert z['results'].shape[:2]==(rows,r.size(1))
        h=Head(key,n)
        h.net.load_state_dict(state['ema'][key])
        t=h.net(h.z[:200]).argmax(1).tolist()
        for i in range(100,2001,100):
            with np.load(d/f'actor_{i}.npz') as z:
                assert all(np.isfinite(z[k]).all() for k in z.files)
                if i==2000:
                    for k,v in h.net.state_dict().items():assert np.array_equal(z[k],v.numpy())
                    w=dict(z)
                    assert t==[predict(w,s) for s in x[:200].numpy()]
        report['heads'][key]=dict(input_size=zdim,branch_count=r.size(1),new_contexts=rows,
                rollouts=rows*r.size(1),total_contexts=len(x),decisions=n*ROUNDS)
    assert len(log)>=101
    report['inputs']=hashes([HOME/'choice'/'actor_75.npz',HOME/'choice'/'bank.npz',RUNS/'latest.pt'])
    target=RUNS/'audit.json'
    txt=json.dumps(report,indent=2)
    if target.exists():assert json.loads(target.read_text())==json.loads(txt)
    else:target.write_text(txt,encoding='utf8')
    print(txt)
if __name__=='__main__':main()