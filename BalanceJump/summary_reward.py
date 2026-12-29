"""Audit pairs and compute 95% paired percentile intervals, resampling complete map seeds."""
from collections import Counter
from statistics import mean
import csv,json
import numpy as np
from freeze_reward import verify
from reward_policy import STUDY
from recovery_eval import TASKS

MODES=('lqr','ppo_2000','reward')
def main():
    meta=verify()
    seeds=[str(r['seed']) for r in meta['layouts']]
    fam={str(r['seed']):r['family'] for r in meta['layouts']}
    def load(file):
        with (STUDY/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    rows=load('baselines.csv')+load('reward.csv')
    lookup={(r['seed'],r['task'],int(r['rep']),r['controller']):r for r in rows}
    assert len(lookup)==len(rows)==len(seeds)*sum(TASKS.values())*3
    matched=[]
    for seed in seeds:
        for task,count in TASKS.items():
            for i in range(count):
                group=[lookup[seed,task,i,m] for m in MODES]
                assert all(r['family']==fam[seed] and r['reason']!='warning' for r in group)
                assert all(len({r[k] for r in group})==1 for k in ['height_mm','angle_deg','side','distance','speed'])
                for r in group:
                    assert (int(r['passed'])==1)==(r['reason']=='pass_ok')
                    assert all(np.isfinite(float(r[k])) for k in ['rms_tilt_deg','speed_rmse','work_j','yaw_rmse'])
                matched.append(group)
    with (STUDY/'all_runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
        for g in matched:w.writerows(g)
    # Each cluster has the same trial count for the predeclared tests.
    draws=np.random.default_rng(83613).integers(len(seeds),size=(15000,len(seeds)))
    report={}
    def summarize(name,groups):
        stats={}
        for i,m in enumerate(MODES):
            records=[g[i] for g in groups]
            stats[m]=dict(n=len(records),passed=sum(int(r['passed']) for r in records),
                         falls=sum(r['reason']=='fall' for r in records),
                         reasons=dict(Counter(r['reason'] for r in records)),
                         **{k:round(mean(float(r[k]) for r in records),5)
                            for k in ('rms_tilt_deg','peak_tilt_deg','speed_rmse','yaw_rmse','work_j','jump_mm')})
        for i,m in enumerate(MODES[:2]):
            comp={}
            for key in ['passed','falls','rms_tilt_deg']:
                def value(r):return int(r['reason']=='fall') if key=='falls' else float(r[key])
                obs=np.array([value(g[2])-value(g[i]) for g in groups])
                mask=[g[0]['seed'] for g in groups]
                by_seed=np.array([obs[np.array(mask)==seed].mean() for seed in seeds])
                means=by_seed[draws].mean(1)
                scale=1 if key=='rms_tilt_deg' else 100
                comp[key]={'delta':round(float(obs.mean())*scale,4),
                           'interval':np.round(np.percentile(means,[2.5,97.5])*scale,4).tolist(),
                           'positive':int((obs>0).sum()),'negative':int((obs<0).sum())}
            shared=[g for g in groups if g[2]['passed']==g[i]['passed']=='1' and g[2]['cot'] and g[i]['cot']]
            comp['shared_pass_n']=len(shared)
            if shared:
                for j in [i,2]:comp['cot_'+MODES[j]]=round(mean(float(g[j]['cot']) for g in shared),5)
            stats['vs_'+m]=comp
        report[name]=stats
        print(name,*[(stats[m]['passed'],stats[m]['n'],stats[m]['falls'],round(stats[m]['rms_tilt_deg'],2))for m in MODES],
              'delta',stats['vs_ppo_2000']['passed']['delta'],stats['vs_ppo_2000']['passed']['interval'])
    summarize('all',matched)
    summarize('target',[g for g in matched if g[0]['task'] in ('single','angle','jump')])
    summarize('mobile',[g for g in matched if g[0]['task'] in ('route','square','wind','track')])
    for task in TASKS:
        g=[p for p in matched if p[0]['task']==task]
        summarize(task,g)
        if task in ('angle','single'):
            for high in [False,True]:
                summarize(task+('_high' if high else '_low'),[p for p in g if (float(p[0]['height_mm'])>=30)==high])
    (STUDY/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()

