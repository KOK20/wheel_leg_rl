"""Choose only from the pre-test development sweeps. No holdout rows are read."""
from collections import defaultdict
from pathlib import Path
from trained_2000 import STUDY
from freeze_2000 import freeze
import csv, json

def best(files,expected):
    scores={}
    keys=None
    for name in files:
        groups=defaultdict(dict)
        with (STUDY/(name+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                assert r['reason']!='warning'
                group=groups[r['controller']]
                k=r['seed'],r['task'],r['rep']
                assert k not in group
                group[k]=r
        for mode,g in groups.items():
            assert len(g)==expected
            if keys is None:keys=set(g)
            assert set(g)==keys
            ok=sum(int(r['passed']) for r in g.values())
            falls=sum(r['reason']=='fall' for r in g.values())
            tilt=sum(float(r['rms_tilt_deg']) for r in g.values())
            scores[mode]=dict(passed=ok,falls=falls,n=len(g),rms_deg=round(tilt/len(g),4),
                              score=round(ok-1.5*falls-.02*tilt,5))
    return max(scores,key=lambda m:scores[m]['score']),scores

if __name__=='__main__':
    e,x=best(['impact_final'],480)
    j,y=best(['land_dev','land_final'],120)
    impact=['o']*4 if e=='v1' else e.split('.')[:4]
    land='-' if j=='v1' else j.split('.')[-1]
    choice='.'.join(impact+[land])
    report=dict(impact=x,landing=y,selected=choice)
    print(json.dumps(report,indent=2),flush=True)
    freeze(choice)
    (STUDY/'selection.json').write_text(json.dumps(report,indent=2),encoding='utf8')
