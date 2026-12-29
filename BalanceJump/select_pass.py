"""Lock choices from development simulations. Never read final-validation outcomes here."""
import csv,json
from collections import defaultdict
from pass_policy import ROOT,STUDY,RUNS,resolve
from freeze_pass import hashes,verify,freeze
from arena_benchmark import sites

def read(name,masters,tasks,start,stride,modes):
    with (STUDY/('dev_'+name+'4.csv')).open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    from recovery_eval import TASKS
    keys={(k,n,task,i) for s in masters for k,n in sites(s) for task in tasks for i in range(start,TASKS[task],stride)}
    data=defaultdict(list)
    for r in rows:
        assert r['reason']!='warning'
        data[r['controller']].append(r)
    assert len(data)==modes
    result={}
    for m,records in sorted(data.items()):
        assert len(records)==len(keys)
        assert {(x['family'],int(x['seed']),x['task'],int(x['rep'])) for x in records}==keys
        result[m]=dict(passed=sum(int(r['passed']) for r in records),n=len(records),
          falls=sum(r['reason']=='fall' for r in records),
          high=sum(int(r['passed']) for r in records if r['task']=='angle' and int(r['height_mm'])>=35),
          single=sum(int(r['passed']) for r in records if r['task']=='single'))
    return result

def top(scores):
    # First compare success, then break exact ties with falls and high-step success.
    return max(scores,key=lambda m:(scores[m]['passed'],-scores[m]['falls'],scores[m]['high'],m=='stable'))

def run():
    verify(False)
    edge=read('edge',[302502,302503,302505],['angle','single'],2,1,7)
    move=read('move',[302506,302507],['route','wind','track','square'],0,3,6)
    land=read('land',range(302514,302520),['jump'],0,1,7)
    e=top(edge)
    assert e=='old.old.old.split+net75'
    m=top(move)
    j=top({k:v for k,v in land.items() if k!='stable'})
    gate=e.split('.')[-1].split('+')
    if m!='stable':
        gate.extend(q for q in m.split('.')[-1].split('+') if q not in gate)
    gate.extend(q for q in j.split('.')[-1].split('+') if q not in gate)
    label='.'.join(['old',j.split('.')[1],m.split('.')[2] if m!='stable' else 'old','+'.join(gate)])
    resolve(label)
    metadata=hashes(ROOT/k for k in ('pass_choice.py','train_pass_choice.py','pass_bank.py','check_pass_export.py'))
    info=dict(actors=label,edge=edge,motion=move,landing=land,extra=metadata)
    dest=STUDY/'selection.json'
    if dest.exists():assert info==json.loads(dest.read_text(encoding='utf8'))
    else:dest.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(label)
    return label

if __name__=='__main__':
    import sys
    choice=run()
    if '--lock' in sys.argv:freeze(choice)