"""Freeze the full control stack and the new paired-test schedule before running."""
import hashlib, json, secrets, argparse
from recovery_eval import ROOT, STORE, TASKS, MODES, sites, parameters
from arena import Arena

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def current():
    paths=[*(ROOT/'ppo').glob('*.py'),*(ROOT/'ppo').glob('*.npz')]
    paths.extend(ROOT/k for k in ('control.py','controllers.py','climb.py','feedback.py','scene.xml',
                  'poses.py','loads.py','gains.csv','arena.py','missions.py','terrain.py','recovery_eval.py'))
    return {k.relative_to(ROOT).as_posix():digest(k.read_bytes().replace(b'\r\n',b'\n') if k.suffix=='.py' else k.read_bytes()) for k in sorted(paths)}

def freeze(seed):
    STORE.mkdir(exist_ok=True)
    path=STORE/'manifest.json'
    if path.exists():raise FileExistsError(path)
    data=dict(seed=seed,models=current(),tasks=TASKS,modes=MODES,layouts=[],obstacles=[])
    for k,n in sites(seed):
        xml=Arena(k,n).xml.encode()
        (STORE/f'{k}_{n}.xml').write_bytes(xml)
        data['layouts'].append(dict(family=k,seed=n,sha256=digest(xml)))
        for task in ['angle','single']:
            for i in range(TASKS[task]):
                data['obstacles'].append(dict(seed=n,task=task,rep=i,**parameters(n,task,i)))
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(seed,flush=True)

def validate():
    data=json.loads((STORE/'manifest.json').read_text(encoding='utf8'))
    assert data['models']==current(),[k for k,v in current().items() if data['models'].get(k)!=v]
    assert data['tasks']==TASKS and list(MODES)==data['modes']
    assert sites(data['seed'])==[(r['family'],r['seed']) for r in data['layouts']]
    previous={n for _,n in sites(20261218)}
    for r in data['layouts']:
        assert r['seed'] not in previous
        xml=(STORE/f"{r['family']}_{r['seed']}.xml").read_bytes()
        assert digest(xml)==r['sha256']
    for p in data['obstacles']:
        assert parameters(p['seed'],p['task'],p['rep'])=={k:v for k,v in p.items() if k not in ('seed','task','rep')}
    return data

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--new',action='store_true')
    if parser.parse_args().new:freeze(secrets.randbelow(2**31))
    else:print('verified',validate()['seed'])