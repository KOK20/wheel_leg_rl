"""First fix the paired test schedule, then lock the selected actors before final testing."""
import argparse, hashlib, json, secrets
from arena import Arena,TRAIN_SEED
from arena_benchmark import sites
from recovery_eval import TASKS,parameters
from freeze_recovery import current
from summit_policy import STUDY,ROOT,RUNS,resolve
from freeze_pass import verify as pass_check
from freeze_stable import verify as prior_check

SCHEDULE=STUDY/'schedule.json'
LOCK=STUDY/'policy.json'

def digest(path):
    raw=path.read_bytes()
    if path.suffix in {'.py','.cpp','.sh'}:raw=raw.replace(b'\r\n',b'\n')
    return hashlib.sha256(raw).hexdigest()

def hashes(paths):
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def files(label):
    return [RUNS/key/f"actor_{v}.npz" for key,v in zip(("edge","motion"),resolve(label)) if v]

def base():
    pass_check()
    prev=json.loads((ROOT/"pass_study/selection.json").read_text(encoding="utf8"))["extra"]
    assert prev==hashes(ROOT/k for k in prev)
    prior_check()
    lock=json.loads((ROOT/'stable_study/policy.json').read_text(encoding='utf8'))
    assert lock['extras']==hashes(ROOT/k for k in lock['extras'])
    return {**current(),**hashes(ROOT/n for n in [
        'trained_2000.py','continuation_eval.py','arena_benchmark.py','freeze_2000.py',
        'continuation_study/policy.json','reward_eval.py','reward_policy.py','freeze_reward.py',
        'reward_study/policy.json','train_stable_jump.py','stable_jump.cpp','train_stable_turn.py','stable_turn.cpp',
        'stable_eval.py','stable_policy.py','train_stable.sh','freeze_stable.py','stable_study/policy.json',
        'stable_corner.py','train_pass.sh','train_pass_edge.py','pass_edge.cpp','train_pass_jump.py',
        'pass_jump.cpp','train_pass_turn.py','pass_turn.cpp','pass_eval.py','freeze_pass.py','pass_policy.py','pass_choice.py','pass_study/policy.json','summit_eval.py','freeze_summit.py'])}

def schedule():
    STUDY.mkdir(exist_ok=True)
    if SCHEDULE.exists() or LOCK.exists():raise FileExistsError(SCHEDULE)
    seen={n for s in [20261218,1100700055,4486897,635664794,20261219,20261220,525621960,1681544028,650726395,318431,318533,318633,1195274274,1276976512,415848636,*range(992011,992030)] for k,n in sites(s)}
    seen.update(TRAIN_SEED+107*j for j in range(3))
    seen.update(TRAIN_SEED+1000+257*j for j in range(3))
    seen.update(TRAIN_SEED+9000+211*j+100*v for v in (1,2,3) for j in range(3))
    seen.update(TRAIN_SEED+6300+j*97 for j in range(3))
    seen.update(r['seed'] for r in prior_check()['layouts'])
    seen.update(n for s in range(302501,302600) for k,n in sites(s))
    seen.update(TRAIN_SEED+16200+211*j for j in range(3))
    seen.update(TRAIN_SEED+17000+97*j for j in range(3))
    seen.update(r['seed'] for r in pass_check()['layouts'])
    seen.update(n for s in (*range(881000,881120),*range(882000,882070),*range(883000,883200)) for k,n in sites(s))
    data=dict(seeds=[],extra=[],tasks=TASKS,models=base(),layouts=[],obstacles=[])
    while len(data['seeds'])<8:
        seed=secrets.randbits(31)
        maps=sites(seed)
        if any(n in seen for k,n in maps):continue
        extended=False
        data['extra' if extended else 'seeds'].append(seed)
        for k,n in maps:
            seen.add(n)
            p=STUDY/f'{k}_{n}.xml'
            p.write_bytes(Arena(k,n).xml.encode('utf8'))
            data['layouts'].append(dict(family=k,seed=n,sha256=digest(p),extra=extended))
            if extended:continue
            for t in ['angle','single']:
                for i in range(TASKS[t]):
                    data['obstacles'].append(dict(seed=n,task=t,rep=i,**parameters(n,t,i)))
    SCHEDULE.write_text(json.dumps(data,indent=2),encoding='utf8')
    print('Paired test sites fixed:',len(data['layouts']))

def verify(locked=True):
    data=json.loads(SCHEDULE.read_text(encoding='utf8'))
    assert data['models']==base() and data['tasks']==TASKS
    assert [(k,n) for s in data['seeds']+data['extra'] for k,n in sites(s)]==[(r['family'],r['seed']) for r in data['layouts']]
    for r in data['layouts']:
        assert digest(STUDY/f"{r['family']}_{r['seed']}.xml")==r['sha256']
    for r in data['obstacles']:
        assert all(r[k]==v for k,v in parameters(r['seed'],r['task'],r['rep']).items())
    if locked:
        spec=json.loads(LOCK.read_text(encoding='utf8'))
        assert spec['schedule']==digest(SCHEDULE)
        assert spec['weights']==hashes(files('summit'))
        assert spec['records']==hashes(ROOT/k for k in spec['records'])
    return data

def freeze(selection):
    if LOCK.exists():raise FileExistsError(LOCK)
    verify(False)
    assert selection==json.loads((STUDY/'selection.json').read_text(encoding='utf8'))['actors']
    report=json.loads((RUNS/'audit.json').read_text(encoding='utf8'))
    assert report['rounds']==2000
    paths=[ROOT/'summit_policy.py',ROOT/'audit_summit.py',ROOT/'select_summit.py',ROOT/'train_summit.py',ROOT/'summit_bank.py',ROOT/'summit_motion.py',ROOT/'train_summit.sh',STUDY/'selection.json',
           *sorted(STUDY.glob('dev*.csv')),RUNS/'audit.json',*sorted(RUNS.glob('*.log')),*sorted(RUNS.glob('*/*.pt')),*sorted(RUNS.glob('*/*.npz'))]
    item=dict(actors=selection,
              weights=hashes(files(selection)),schedule=digest(SCHEDULE),records=hashes(paths))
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
