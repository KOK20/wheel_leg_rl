"""First fix the paired test schedule, then lock the selected actors before final testing."""
import argparse, hashlib, json, secrets
from arena import Arena,TRAIN_SEED
from arena_benchmark import sites
from recovery_eval import TASKS,parameters
from freeze_recovery import current
from reward_policy import STUDY,ROOT,RUNS,actors
from freeze_2000 import verify as prior_check

SCHEDULE=STUDY/'schedule.json'
LOCK=STUDY/'policy.json'

def digest(path):
    raw=path.read_bytes()
    if path.suffix in {'.py','.cpp','.sh'}:raw=raw.replace(b'\r\n',b'\n')
    return hashlib.sha256(raw).hexdigest()

def hashes(paths):
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def base():
    prior_check()
    return {**current(),**hashes(ROOT/n for n in [
        'trained_2000.py','continuation_eval.py','arena_benchmark.py','freeze_2000.py',
        'continuation_study/policy.json','reward_eval.py','reward_policy.py','freeze_reward.py',
        'train_reward.py','train_reward.sh','reward_env.cpp','select_reward.py','audit_reward.py'])}

def schedule():
    STUDY.mkdir(exist_ok=True)
    if SCHEDULE.exists() or LOCK.exists():raise FileExistsError(SCHEDULE)
    seen={n for s in [20261218,1100700055,4486897,635664794,20261219,20261220,525621960,1681544028,650726395,318431,318533,318633] for k,n in sites(s)}
    seen.update(TRAIN_SEED+107*j for j in range(3))
    seen.update(TRAIN_SEED+1000+257*j for j in range(3))
    data=dict(seeds=[],tasks=TASKS,models=base(),layouts=[],obstacles=[])
    while len(data['seeds'])<3:
        seed=secrets.randbits(31)
        maps=sites(seed)
        if any(n in seen for k,n in maps):continue
        data['seeds'].append(seed)
        for k,n in maps:
            seen.add(n)
            p=STUDY/f'{k}_{n}.xml'
            p.write_bytes(Arena(k,n).xml.encode('utf8'))
            data['layouts'].append(dict(family=k,seed=n,sha256=digest(p)))
            for t in ['angle','single']:
                for i in range(TASKS[t]):
                    data['obstacles'].append(dict(seed=n,task=t,rep=i,**parameters(n,t,i)))
    SCHEDULE.write_text(json.dumps(data,indent=2),encoding='utf8')
    print('Paired test sites fixed:',len(data['layouts']))

def verify(locked=True):
    data=json.loads(SCHEDULE.read_text(encoding='utf8'))
    assert data['models']==base() and data['tasks']==TASKS
    assert [(k,n) for s in data['seeds'] for k,n in sites(s)]==[(r['family'],r['seed']) for r in data['layouts']]
    for r in data['layouts']:
        assert digest(STUDY/f"{r['family']}_{r['seed']}.xml")==r['sha256']
    for r in data['obstacles']:
        assert all(r[k]==v for k,v in parameters(r['seed'],r['task'],r['rep']).items())
    if locked:
        spec=json.loads(LOCK.read_text(encoding='utf8'))
        assert spec['schedule']==digest(SCHEDULE)
        assert spec['weights']==hashes(p for slot,p in actors('reward'))
        assert spec['records']==hashes(ROOT/k for k in spec['records'])
    return data

def freeze(selection):
    if LOCK.exists():raise FileExistsError(LOCK)
    verify(False)
    report=json.loads((RUNS/'audit.json').read_text(encoding='utf8'))
    assert report['rounds']==2000
    paths=[RUNS/'audit.json',*sorted(RUNS.glob('*.log')),*sorted(RUNS.glob('*/*.pt')),*sorted(RUNS.glob('*/*.npz'))]
    item=dict(actors=selection,
              weights=hashes(p for slot,p in actors(selection)),schedule=digest(SCHEDULE),records=hashes(paths))
    LOCK.write_text(json.dumps(item,indent=2),encoding='utf8')
    verify()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--schedule',action='store_true')
    p.add_argument('--lock')
    a=p.parse_args()
    if a.schedule:schedule()
    elif a.lock:freeze(a.lock)
    else:print('verified',len(verify()['layouts']))

