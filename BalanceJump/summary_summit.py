"""Validate the paired design and export the requested five pass rates."""
import csv,json,io
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict
from pathlib import Path
import numpy as np
from freeze_summit import verify,hashes,digest
from summit_policy import STUDY,ROOT,RUNS
from recovery_eval import TASKS,parameters

MODES=['lqr','pass','summit']
labels=['Metric','Legacy LQR','Previous RL','Current RL']
groups=[('Overall Pass Rate',lambda r:True),('Angled Curb',lambda r:r['task']=='angle'),
        ('35–60 mm Angled Curb',lambda r:r['task']=='angle' and 35<=int(r['height_mm'])<=60),
        ('Single-Wheel Recovery',lambda r:r['task']=='single'),('Jump Success Rate',lambda r:r['task']=='jump')]

def checked():
    info=verify()
    selection=json.loads((STUDY/'selection.json').read_text(encoding='utf8'))
    assert selection['extra']==hashes(ROOT/k for k in selection['extra'])
    assert selection['actors']==json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    pairs={(z['family'],z['seed'],t,i):{} for z in info['layouts'] for t,n in TASKS.items() for i in range(n)}
    assert len(pairs)==3840 and len(info['layouts'])==80
    seeds={n for k,n,t,i in pairs}
    with np.load(RUNS/'motion'/'bank.npz') as bank:
        assert not set(bank['seeds'])&seeds
    with np.load(STUDY/'screen.npz') as bank:
        assert not set(bank['jobs'][:,0])&seeds
    with np.load(RUNS/'edge'/'bank.npz') as bank:
        assert not set(bank['jobs'][:,0])&seeds
    for p in STUDY.glob('dev*.csv'):
        with p.open(encoding='utf-8-sig') as f:
            assert not any(int(z['seed']) in seeds for z in csv.DictReader(f))
    for file,modes in [('baselines.csv',MODES[:2]),('current.csv',MODES[2:])]:
        with (STUDY/file).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k,n,t,i,m=r['family'],int(r['seed']),r['task'],int(r['rep']),r['controller']
                d=pairs[k,n,t,i]
                assert m in modes and m not in d and r['reason']!='warning'
                assert int(r['passed'])==int(r['reason']=='pass_ok')
                if t in ('angle','single'):
                    assert all(float(r[j])==v for j,v in parameters(n,t,i).items())
                    if int(r['passed']):assert r['first_left_s'] or r['first_right_s']
                if t=='jump' and int(r['passed']):
                    assert int(r['jump_accepted']) and float(r['flight_s'])>=.055 and float(r['jump_mm'])>=60.
                d[m]=r
    assert all(set(d)==set(MODES) for d in pairs.values())
    return pairs

def save(name,content):
    p=STUDY/name
    if p.exists():assert p.read_bytes()==content,name
    else:p.write_bytes(content)

def tabulate():
    pairs=checked()
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=next(iter(pairs.values()))['lqr'].keys())
    w.writeheader()
    for d in pairs.values():
        for m in MODES:w.writerow(d[m])
    save('all_runs.csv',out.getvalue().encode('utf-8-sig'))
    rng=np.random.default_rng(824139)
    boots=rng.integers(0,80,(15000,80))
    nums=sorted({n for k,n,t,i in pairs})
    data={}
    table=[labels]
    for label,predicate in groups:
        counts=np.zeros((80,4),dtype=int)
        for (k,n,t,i),row in pairs.items():
            if not predicate(row['lqr']):continue
            counts[nums.index(n)]+=np.array([int(row[m]['passed']) for m in MODES]+[1])
        total=counts.sum(0)
        boot=counts[boots].sum(1)
        diff=100.*(boot[:,2]-boot[:,1])/boot[:,3]
        rates=[str((Decimal(100*int(x))/int(total[3])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))+'%' for x in total[:3]]
        data[label]=dict(n=int(total[3]),passed=dict(zip(MODES,map(int,total[:3]))),
                    rates=dict(zip(MODES,rates)),difference_vs_previous_pp=float(100*(total[2]-total[1])/total[3]),
                    paired_95pct_pp=np.quantile(diff,[.025,.975]).tolist())
        table.append([label,*rates])
    assert [data[groups[i][0]]['n'] for i in (0,1,3,4)]==[3840,640,640,320]
    summary=dict(maps=80,unique_cases=len(pairs),trials=len(pairs)*3,results=data,
                 provenance=hashes(STUDY/n for n in ('schedule.json','policy.json','baselines.csv','current.csv','all_runs.csv')))
    save('summary.json',(json.dumps(summary,indent=2,ensure_ascii=False)+'\n').encode('utf8'))
    out=io.StringIO(newline='');csv.writer(out).writerows(table)
    save('PassRates.csv',out.getvalue().encode('utf-8-sig'))
    head='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SeriesLegRobot · Pass Rate Comparison</title>
<style>body{font:16px/1.4 "Microsoft YaHei",sans-serif;color:#242629;margin:2vw auto;max-width:940px}table{width:100%;border-collapse:collapse}th,td{padding:1.2em .9em;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;border-bottom:1px solid #eee}th{border-color:#ddd;padding-block:.7em}tr>*:first-child{text-align:left}td:last-child{font-weight:700}tr:hover{background:#f7f9fa}@media(max-width:640px){body{font-size:3vw}th,td{padding-inline:.4em}}</style>
<table aria-label="80 random terrains, 3 controllers tested on 3840 paired tasks each">'''
    trs=[]
    for j,row in enumerate(table):
        tag='th' if not j else 'td'
        cells=[]
        for col,value in enumerate(row):
            title='' if not (j and col) else str(data[row[0]]['passed'][MODES[col-1]])+' / '+str(data[row[0]]['n'])
            cells.append(f'<{tag} title="{title}">{value}</{tag}>')
        trs.append('<tr>'+''.join(cells)+'</tr>')
    save('Comparison.html',(head+'<thead>'+trs[0]+'</thead><tbody>'+''.join(trs[1:])+'</tbody></table></html>').encode())
    for row in table:print(' | '.join(row))
    return data

if __name__=='__main__':tabulate()
