"""Audit frozen scores and paired map effects. No model or controller fitting."""
import csv,json,itertools
from collections import Counter
from statistics import mean,median
import numpy as np
from recovery_eval import ROOT, STORE, TASKS, MODES, sites, parameters
from freeze_recovery import validate

SEEDS=[1100700055,4486897,635664794]
GROUPS={k:[k] for k in TASKS}
GROUPS.update(mobility=['route','wind','track','square'],crossings=['angle','single'],
              focus=['jump','angle','single'],all=list(TASKS))

def load():
    assert validate()['seed']==SEEDS[0]
    rows=[];seen=set()
    for j,seed in enumerate(SEEDS):
        folder=STORE/(f'repeat{j}' if j else '')
        with (folder/'runs.csv').open(encoding='utf-8-sig') as fp:batch=list(csv.DictReader(fp))
        traces=json.loads((folder/'trails.json').read_text(encoding='utf8'))
        expected={(k,str(n),t,str(i),m) for k,n in sites(seed) for t in TASKS for i in range(TASKS[t]) for m in MODES}
        assert len(expected)==len(traces)==len(batch)==1440
        for row in batch:
            key=tuple(row[k] for k in ('family','seed','task','rep','controller'))
            expected.remove(key)
            assert int(row['seed']) not in seen
            assert row['reason']!='warning' and int(row['passed'])==int(row['reason']=='pass_ok')
            if row['task'] in ('angle','single'):
                for k,v in parameters(int(row['seed']),row['task'],int(row['rep'])).items():
                    assert float(row[k])==v
                if int(row['passed']):assert row['first_left_s'] or row['first_right_s']
            a=traces['_'.join(key)]
            assert a['goals']==traces['_'.join((*key[:-1],'lqr'))]['goals']
            row['batch']=j+1
        rows+=batch
        seen.update(n for _,n in sites(seed))
    assert len(seen)==30 and not seen.intersection(n for _,n in sites(20261218))
    return rows

def stats(rows):
    d={'n':len(rows),'ok':sum(int(r['passed']) for r in rows),'falls':sum(r['reason']=='fall' for r in rows),
       'status':dict(Counter(r['reason'] for r in rows))}
    for k in ['rms_tilt_deg','peak_tilt_deg','speed_rmse','yaw_rmse','cot','work_j','jump_mm','flight_s','recovery_s','elapsed_s']:
        x=[float(r[k]) for r in rows if r[k]!='']
        if x:
            assert np.isfinite(x).all()
            d[k]=round(mean(x),6)
            d[k+'_median']=round(median(x),6)
    return d

def effect(a):
    x=np.array(a)
    # One pair per matched seed bundle. Resample bundles rather than controller ticks.
    rng=np.random.default_rng(91181)
    low,high=np.quantile(rng.choice(x,(50000,len(x))).mean(1),[.025,.975])
    return dict(pp=float(x.mean()),ci=[float(low),float(high)],
                win=sum(i>0 for i in a),loss=sum(i<0 for i in a),ties=sum(i==0 for i in a))

def write(rows,name):
    with (STORE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def analyze():
    rows=load()
    write(rows,'all_runs.csv')
    ids=list(dict.fromkeys(r['seed'] for r in rows))
    paired=[];results={}
    for key,tasks in GROUPS.items():
        group=[r for r in rows if r['task'] in tasks]
        by={m:[r for r in group if r['controller']==m] for m in MODES}
        hit=[[] for _ in MODES]
        for a,b,c in zip(*by.values()):
            assert all(a[k]==b[k]==c[k] for k in ('seed','rep','task'))
            if a['passed']==c['passed']=='1':
                for q,r in zip(hit,(a,b,c)):q.append(r)
        data={m:stats(by[m]) for m in MODES}
        data['both']={m:stats(hit[j]) for j,m in enumerate(MODES) if j!=1}
        data['batches']=[{m:stats([r for r in by[m] if r['batch']==i]) for m in MODES} for i in [1,2,3]]
        buckets=[]
        for n in ids:
            counts={m:stats([r for r in by[m] if r['seed']==n]) for m in MODES}
            buckets.append(counts)
            meta=next(r for r in group if r['seed']==n)
            paired.append(dict(batch=meta['batch'],family=meta['family'],seed=n,task=key,n=counts['lqr']['n'],
                       **{m:counts[m]['ok'] for m in MODES},**{m+'_fall':counts[m]['falls'] for m in MODES}))
        for m in MODES[:2]:
            data['vs_'+m]={label:effect([(r['ppo_pd'][label]-r[m][label])*100./r[m]['n'] for r in buckets])
                           for label in ['ok','falls']}
        results[key]=data
    write(paired,'paired.csv')
    detail=[]
    for t in ['angle','single','jump']:
        for i in range(4):
            for m in MODES:
                q=[r for r in rows if r['task']==t and r['controller']==m and int(r['rep'])//(1 if t=='jump' else 2)==i]
                a=stats(q)
                detail.append(dict(task=t,condition=(['0','+0.55','-0.55','+0.80'] if t=='jump' else ['14-21','22-29','30-39','40-60'])[i],
                                   mode=m,n=len(q),passed=a['ok'],falls=a['falls'],tilt=a['rms_tilt_deg']))
    write(detail,'conditions.csv')
    results['conditions']=detail
    results['seeds']=SEEDS
    (STORE/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    for k in GROUPS:
        print(k,*(str(results[k][m]['ok'])+'/'+str(results[k][m]['n'])+' F'+str(results[k][m]['falls']) for m in MODES),results[k]['vs_lqr']['ok']['ci'])
    return results

if __name__=='__main__':analyze()