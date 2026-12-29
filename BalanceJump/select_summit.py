"""Check paired development trials before locking the two controllers."""
import csv,json
from collections import defaultdict
from summit_policy import STUDY,RUNS,ROOT,resolve
from freeze_summit import verify,hashes,freeze
from summit_development import scores
from arena_benchmark import sites
from recovery_eval import TASKS

def select():
    validate=verify(False)
    screen=scores()
    edge=max(screen,key=lambda r:(r['score'],r['high'],-r['falls']))['iteration']
    test_seeds={b['seed'] for b in validate['layouts']}
    expected={(f,n,t,(j+s)%TASKS[t]) for s in range(883020,883028) for f,n in sites(s)
              if f in ('islands','basin','ridge') for j,t in enumerate(('route','square','wind','track'))}
    assert len(expected)==192 and not {j[1] for j in expected}&test_seeds
    rows=defaultdict(list)
    with (STUDY/'dev_turn.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            assert row['reason']!='warning'
            rows[row['controller']].append(row)
    assert set(rows)=={'pass','0.200','0.600','0.1200','0.2000'}
    motion={}
    for m,obs in rows.items():
        assert len(obs)==len(expected)
        assert {(r['family'],int(r['seed']),r['task'],int(r['rep'])) for r in obs}==expected
        ok=sum(int(r['passed']) for r in obs)
        falls=sum(r['reason']=='fall' for r in obs)
        motion[m]=dict(n=len(obs),passed=ok,falls=falls,score=ok-.20*falls)
    best=max(motion,key=lambda m:(motion[m]['score'],motion[m]['passed'],m=='pass'))
    spec=str(edge)+'.'+('0' if best=='pass' else best.split('.')[1])
    resolve(spec)
    data=dict(actors=spec,straight=screen,turn=motion,
              extra=hashes(ROOT/n for n in ['summit_study/screen.npz','summit_routes.py','summit_development.py','summit_resume.py']))
    dst=STUDY/'selection.json'
    if dst.exists():assert json.loads(dst.read_text(encoding='utf8'))==data
    else:dst.write_text(json.dumps(data,indent=2),encoding='utf8')
    return spec

if __name__=='__main__':
    import sys
    spec=select()
    print(spec,flush=True)
    if '--lock' in sys.argv:freeze(spec)
