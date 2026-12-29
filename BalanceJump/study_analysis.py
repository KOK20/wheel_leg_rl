"""Validate frozen inputs and compute map-level paired estimates for the 10 held-out arenas."""
from pathlib import Path
from collections import Counter
import itertools, json, csv
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'arena_study'
MODES=['lqr','prior','ppo_pd']
TASKS=['route','wind','track','push','jump']
ENDPOINTS={**{t:[t] for t in TASKS},'patrol':['route','wind'],'mobile':['route','wind','track'],'all':TASKS}
ENDPOINTS['square']=['square']

def read(name):
    with (DATA/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def stats(rows):
    out=dict(n=len(rows),passed=sum(int(r['passed']) for r in rows),
             reasons=dict(Counter(r['reason'] for r in rows)))
    for key in ['elapsed_s','rms_tilt_deg','peak_tilt_deg','path_m','speed_rmse','yaw_rmse','work_j',
                'cot','goals','blocks','jump_accepted','jump_mm','flight_s','recovery_s']:
        values=[float(r[key]) for r in rows if r[key]!='']
        if not values:continue
        out[key]=dict(mean=round(float(np.mean(values)),6),median=round(float(np.median(values)),6))
    return out

def gap(delta):
    x=np.asarray(delta,dtype=float)
    rng=np.random.default_rng(13714)
    ci=np.quantile(rng.choice(x,(50000,len(x))).mean(1),[.025,.975])
    signs=np.array(list(itertools.product([-1.,1.],repeat=len(x))))
    p=np.mean(abs(signs@x)>=abs(sum(x))-1e-8)
    return dict(pp=round(x.mean(),3),lower=round(ci[0],3),upper=round(ci[1],3),
                p=float(p),wins=int(sum(x>0)),ties=int(sum(x==0)),losses=int(sum(x<0)))

def analyze():
    spec=json.loads((DATA/'split.json').read_text(encoding='utf8'))
    loc=[(s['kind'],str(s['seed'])) for s in spec['sites'] if s['split']=='test']
    assert len(loc)==10 and len(set(loc))==10
    rows=read('results.csv')+read('square.csv')
    trials={(r['kind'],r['seed'],r['task'],int(r['rep']),r['controller']):r for r in rows}
    assert len(rows)==len(trials)==960 and not any(r['reason']=='warning' for r in rows)
    trails=json.loads((DATA/'results.json').read_text(encoding='utf8'))
    trails.update(json.loads((DATA/'square.json').read_text(encoding='utf8')))
    counts={**spec['counts'],'square':6}
    assert len(trails)==len(rows)
    for k,n in loc:
        for task,count in counts.items():
            for i in range(count):
                assert all((k,n,task,i,m) in trials for m in MODES)
                goals=[trails[f'{k}_{n}_{task}_{i}_{m}']['goals'] for m in MODES]
                assert goals[0]==goals[1]==goals[2]
                if task in ('route','wind','square'):
                    assert len(goals[0])==(4 if task=='square' else 3)
    result={}
    bysite=[]
    for name,tasks in ENDPOINTS.items():
        bymode={m:[r for r in rows if r['controller']==m and r['task'] in tasks] for m in MODES}
        both=[j for j,(a,b) in enumerate(zip(bymode['lqr'],bymode['ppo_pd'])) if a['passed']==b['passed']=='1']
        same=lambda r: (r['kind'],r['seed'],r['task'],r['rep'])
        assert all(list(map(same,bymode[m]))==list(map(same,bymode['lqr'])) for m in MODES)
        entry=dict(total={m:stats(bymode[m]) for m in MODES},
                   both={m:stats([bymode[m][j] for j in both]) for m in ['lqr','ppo_pd']})
        delta={m:[] for m in MODES[:2]}
        for k,n in loc:
            hits={m:sum(int(r['passed']) for r in bymode[m] if r['seed']==n) for m in MODES}
            size=sum(counts[t] for t in tasks)
            bysite.append(dict(kind=k,seed=n,task=name,trials=size,**hits))
            for m in delta:delta[m].append((hits['ppo_pd']-hits[m])*100./size)
        entry['vs']={m:gap(d) for m,d in delta.items()}
        result[name]=entry
    result['jump_detail']={}
    for m in MODES:
        jumps=[r for r in rows if r['task']=='jump' and r['controller']==m]
        result['jump_detail'][m]=dict(accepted=sum(int(r['jump_accepted']) for r in jumps),
            qualified=sum(float(r['jump_mm'])>=60 and float(r['flight_s'])>=.055 for r in jumps),
            by_speed=[sum(int(r['passed']) for r in jumps if int(r['rep'])==j) for j in range(4)])
    dev={}
    for n in (1,2,3):
        for r in read(f'dev{n}.csv'):
            assert r['seed']=='61807'
            key=Path(r['controller']).stem
            dev.setdefault(key,[]).append(r)
    assert len(dev)==12 and all(len(v)==60 for v in dev.values())
    result['development']={k:stats(v)['passed'] for k,v in dev.items()}
    curbs=read('curbs.csv')
    assert len(curbs)==120 and len({(r['seed'],r['speed_m_s'],r['controller']) for r in curbs})==120
    result['curbs']={m:sum(r['result']=='pass' for r in curbs if r['controller']==m) for m in ('lqr','ppo_pd')}
    assert max(result['development'],key=result['development'].get)=='actor_300'
    with (DATA/'map_scores.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=bysite[0].keys())
        w.writeheader();w.writerows(bysite)
    (DATA/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result,bysite

if __name__=='__main__':
    d,m=analyze()
    for k in ENDPOINTS:
        print(k,*(d[k]['total'][c]['passed'] for c in MODES),d[k]['vs']['lqr'])
    print(d['jump_detail'])
