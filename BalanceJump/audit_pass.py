"""Validate the completed, server-side PPO jobs against the exported NumPy actors."""
from pathlib import Path
import hashlib,json,re,sys
import numpy as np
import mujoco,torch
from pass_policy import RUNS,ROOT
from pass_choice import MENU

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(name,edge):
    folder=RUNS/name
    ckpt=folder/'latest.pt'
    rec=torch.load(ckpt,map_location='cpu',weights_only=True)
    cfg=rec['config']
    src=ROOT/cfg['source']
    assert cfg.get('edge',cfg.get('variant',0))==edge
    assert src==ROOT/{0:'stable_runs/turn/actor_300.npz',2:'stable_runs/settle/actor_450.npz',8:'reward_final/early/actor_400.npz'}[edge]
    assert rec['iteration']==cfg['iters']==500
    assert (cfg['steps'],cfg['envs'],cfg['epochs'])==(40,120,3)
    states=rec['optimizer']['state']
    assert states and {int(s['step']) for s in states.values()}=={500*3*4}
    assert all(torch.isfinite(t).all() for t in rec['model'].values())
    logs=(RUNS/(name+'.log')).read_text(encoding='utf8').splitlines()
    assert [int(s.split()[0]) for s in logs if 'fps=' in s]==[1,*range(10,501,10)]
    assert all(not re.search(r'\b(nan|inf|warning|traceback)\b',s,re.I) for s in logs if not s.startswith('bash: warning: setlocale:'))
    values=[float(re.search(r'load=([\d.]+)',l).group(1)) for l in logs if 'load=' in l]
    if edge:assert len(values)==51 and all(0<=x<=1 for x in values) and max(values)>.1
    for i in range(50,501,50):
        with np.load(folder/f'actor_{i}.npz') as a:
            assert all(np.isfinite(a[k]).all() for k in a.files)
    with np.load(folder/'actor_500.npz') as a,np.load(src) as initial,np.load(folder/'actor.npz') as end:
        assert set(a.files)==set(end.files)
        for key in a.files:
            assert np.array_equal(a[key],end[key])
            if '.' not in key:continue
            net,suffix=key.split('.',1)
            tag={'turn':'actor.0','settle':'actor.1','impact':'actor.1','prior':'seed_net'}[net] if edge else 'turn'
            assert np.array_equal(a[key],rec['model'][tag+'.'+suffix].numpy())
        assert not np.array_equal(a['turn.4.weight'],initial['turn.4.weight'])
        if edge==2:assert np.max(np.abs(a['settle.4.weight']))>0
        if edge==2:
            with np.load(ROOT/'reward_final/landing/actor_300.npz') as launch:
                assert np.array_equal(rec['model']['launch.4.weight'].numpy(),launch['turn.4.weight'])
        if edge==8:
            assert np.array_equal(a['prior.4.weight'],initial['prior.4.weight'])
            assert np.array_equal(a['impact.4.weight'],initial['impact.4.weight'])==(name=='yaw')
    return dict(actor=name,iteration=rec['iteration'],config=cfg,policy_samples=cfg['steps']*cfg['envs']*rec['iteration'],
                optimizer_steps=6000,source_sha256=sha(src),checkpoint_sha256=sha(ckpt),last_sha256=sha(folder/'actor_500.npz'))

if __name__=='__main__':
    torch.set_num_threads(1)
    branches=[audit(n,e) for n,e in [('arc',0),('line',8),('yaw',8),('stop',2)]]
    samples=sum(b['policy_samples'] for b in branches)
    report=dict(rounds=sum(b['iteration'] for b in branches),samples=samples,physics_steps=10*samples,
                versions=dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,mujoco=mujoco.__version__),
                branches=branches)
    assert report['rounds']==2000
    folder=RUNS/'choice'
    ckpt=folder/'latest.pt'
    state=torch.load(ckpt,weights_only=True,map_location='cpu')
    assert state['iteration']==250 and {int(x['step']) for x in state['optimizer']['state'].values()}=={1000}
    with np.load(folder/'actor_250.npz') as net,np.load(folder/'bank.npz') as bank:
        assert all(np.array_equal(net[k],v.numpy()) for k,v in state['model'].items())
        assert all(np.isfinite(bank[k]).all() for k in bank.files)
        assert len(np.unique(bank['jobs'],axis=0))==state['contexts']==len(bank['x'])
        assert bank['results'].shape==(state['contexts'],len(MENU),5)
    report['choice']=dict(iterations=250,optimizer_steps=1000,contexts=state['contexts'],
               simulations=state['contexts']*len(MENU),samples=250*state['batch'],checkpoint_sha256=sha(ckpt))
    print(json.dumps({k:v for k,v in report.items() if k!='branches'}))
    path=RUNS/'audit.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf8'))
        assert previous['branches']==branches and previous['choice']==report['choice']
    else:path.write_text(json.dumps(report,indent=2),encoding='utf8')
