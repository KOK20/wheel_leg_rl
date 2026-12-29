"""Select on development tasks only. Ranking unit is one complete MuJoCo trial."""
import csv,json, argparse
from collections import defaultdict
from statistics import mean
from reward_policy import STUDY

def score(paths,expected):
    all_rows=defaultdict(dict)
    for name in paths:
        with (STUDY/(name+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                assert r['reason']!='warning'
                key=(r['seed'],r['task'],r['rep'])
                group=all_rows[r['controller']]
                assert key not in group
                group[key]=r
    keys=set(all_rows['ppo_2000'])
    assert len(keys)==expected
    table={}
    for spec,group in all_rows.items():
        assert set(group)==keys
        detail={}
        for task in sorted({r['task'] for r in group.values()}):
            data=[r for r in group.values() if r['task']==task]
            count=sum(int(r['passed'])for r in data)
            falls=sum(r['reason']=='fall'for r in data)
            rms=mean(float(r['rms_tilt_deg']) for r in data)
            detail[task]=dict(passed=count,n=len(data),falls=falls,tilt=round(rms,4),
                high_pass=sum(int(r['passed']) for r in data if float(r['height_mm']or 0)>=30))
        # A pass is one point. Count a fall as an additional 1.5 lost passes.
        # Prioritize angled high steps, without ignoring single-wheel regressions.
        value=sum(d['passed']-1.5*d['falls']-.02*d['tilt']*d['n'] for d in detail.values())
        if 'angle' in detail:value+=.65*detail['angle']['high_pass']
        table[spec]=dict(score=round(value,5),**detail)
    return dict(sorted(table.items(),key=lambda item:-item[1]['score']))

def screen():
    return score(['screen'+str(i) for i in (50,100,150,200,300,400,500)],160)

def shortlist():
    rank=screen()
    keep=[k for k in rank if k!='ppo_2000'][:5]
    return ['ppo_2000',*keep]

def select():
    from freeze_reward import freeze
    edge=score(['impact_dev'],320)
    landing=score(['jump1','jump2','jump3'],120)
    assert set(shortlist())==set(edge)
    e=next(iter(edge));j=next(iter(landing))
    spec=('old' if e=='ppo_2000' else e.split('.')[0])+'.'+('old' if j=='ppo_2000' else j.split('.')[1])
    data=dict(screen=screen(),impact=edge,landing=landing,selected=spec)
    freeze(spec)
    (STUDY/'selection.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in data.items() if k!='screen'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shortlist',action='store_true')
    if p.parse_args().shortlist:print(*shortlist())
    else:select()
