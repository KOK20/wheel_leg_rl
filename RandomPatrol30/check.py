import pandas as pd,numpy as np, json, math
from pathlib import Path
p=Path(__file__).resolve().parent
spec=json.loads((p/'design.json').read_text(encoding='utf8'))
raw=pd.read_csv(p/'run.csv',encoding='utf-8-sig')
t=[json.loads(x) for x in (p/'run_tracks.jsonl').read_text(encoding='utf8').splitlines()]
assert len(raw)==len(t)==600 and len(raw.seed.unique())==30 and not raw.reason.eq('warning').any()
assert raw[raw.passed==1].goals.eq(4).all() and (raw.passed==raw.reason.eq('pass_ok')).all()
for mid,site in enumerate(spec['scenes'],1):
    q=raw[raw.map_id.eq(mid)]
    assert len(q)==20 and q.seed.eq(site['seed']).all() and q.terrain.eq(site['name']).all()
for i,(a,b) in enumerate(zip(t[::2],t[1::2])):
    assert a['mode']=='lqr' and b['mode']=='summit'
    assert all(a[k]==b[k] for k in ('goals','id','route','angle')) and len(a['goals'])==4
    for j,r in enumerate([a,b]):
        w=raw.iloc[2*i+j]
        assert (int(r['id']),r['route'],r['mode'])==(w.map_id,w.route,w.controller)
        assert w.controller_id==('lqr','ppo_pd')[j]
        assert w.task=='square' and w.force_n==0 and w.jump_accepted==0
        assert all(math.dist(x,y)>1.6 for x,y in zip([[0,0]]+r['goals'],r['goals']))
    assert max(abs(n) for g in a['goals'] for n in g)<=3.85
assert len(set(str(a['goals']) for a in t))==300
pairs=raw.pivot(index=['map_id','route'],columns='controller',values='passed')
assert pairs.shape==(300,2) and pairs.notna().all().all()
scores=pairs.groupby(level=0).sum()
delta=scores.summit-scores.lqr
rng=np.random.default_rng(46235819)
d=delta.values.reshape(5,6)
draws=np.take_along_axis(d[None,:,:],rng.integers(0,6,(20000,5,6)),axis=-1).mean((1,2))*10
def show():
    print(scores.T.to_string())
    print(pd.crosstab(pairs.lqr,pairs.summit))
    print('by map',sum(delta>0),sum(delta==0),sum(delta<0),'95% CI pp',np.percentile(draws,[2.5,97.5]))
    print(raw.groupby(['terrain','controller'],sort=False).agg({'passed':'sum','rms_tilt_deg':'mean'}).round(3))
    print(pd.crosstab(raw.terrain,[raw.controller,raw.reason],margins=True).to_string())
    print(pd.crosstab(raw.goals,raw.controller).to_string())
    print(raw.groupby('controller')[['goals','rms_tilt_deg','passed']].agg(['sum','mean']))
    q=raw.merge(pairs[pairs.sum(axis=1)==2].reset_index(),on=['map_id','route'])
    print(q.groupby('controller')[['elapsed_s','path_m','cot','rms_tilt_deg']].mean())
    print('paired passed count',len(q)//2)
    print('friction range',min(x['mu'] for x in spec['scenes']),max(x['mu'] for x in spec['scenes']))
    print('rpm',sorted(set(w['name'] for w in spec['scenes'])))
if __name__=='__main__':show()