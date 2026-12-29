"""Selection from matched development seeds. Do not read any validation outcomes."""
from collections import defaultdict
from statistics import mean
import argparse,csv,json
from freeze_stable import freeze,hashes,verify
from stable_policy import STUDY,ROOT

def score(files,count,landing):
    groups=defaultdict(dict)
    for fname in files:
        with (STUDY/(fname+'.csv')).open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                assert row['reason']!='warning'
                g=groups[row['controller']]
                key=row['seed'],row['task'],row['rep']
                assert key not in g
                g[key]=row
    keys=set(next(iter(groups.values())))
    assert len(keys)==count
    output={}
    for mode,g in groups.items():
        assert set(g)==keys
        def avg(key,missing=0.):
            return mean(float(r[key]) if r[key] else missing for r in g.values())
        passed=sum(int(r['passed']) for r in g.values())
        falls=sum(r['reason']=='fall' for r in g.values())
        tilt=avg('rms_tilt_deg')
        total=passed-1.8*falls-count*.06*tilt
        detail=dict(n=count,passed=passed,falls=falls,tilt=round(tilt,5))
        if landing:
            # Missed flights and never settling are penalized in selection.
            rms=avg('land_rms',60.)
            peak=avg('land_peak',60.)
            recovery=avg('land_stable_s',2.5)
            bounce=avg('rebound_ms',100.)
            total-=count*(.075*rms+.019*peak+.1*recovery+.002*bounce)
            detail.update(impact_rms=rms,peak=peak,seconds=recovery,bounce_ms=bounce)
        output[mode]=dict(score=round(total,5),**detail)
    return dict(sorted(output.items(),key=lambda kv:-kv[1]['score']))

def late():
    d=score(['jump'+str(k) for k in (300,350,400,450,500)],80,True)
    return list(d)[:4]

def choose(q,landing):
    ref=q['reward']
    # A lower roll angle alone cannot compensate for more falls.
    ok=[m for m,x in q.items() if x['falls']<=ref['falls'] and x['tilt']<=ref['tilt']+.01
        and x['passed']>=ref['passed']-(0 if landing else 2)]
    return ok[0]

def select():
    table=score(['land_dev1','land_dev2'],240,True)
    assert set(late())<=set(table)
    move=score(['motion_dev'],160,False)
    land=choose(table,True)
    turn=choose(move,False)
    name=land.split('.')[0] if land!='reward' else 'old'
    arc,gate=turn.split('.')[1:] if turn!='reward' else ('old','base')
    runtime='.'.join([name,arc,gate])
    data=dict(jump=table,motion=move,runtime=runtime)
    freeze('.'.join([name,arc,'base' if gate in ('gentle','mild') else gate]))
    lock=STUDY/'policy.json'
    manifest=json.loads(lock.read_text(encoding='utf8'))
    manifest.update(runtime=runtime,extras=hashes(ROOT/n for n in [
        'stable_corner.py','select_stable.py','check_stable_export.py','audit_stable.py',
        'continuation_runs/hook/actor_100.npz']))
    lock.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (STUDY/'selection.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    verify()
    print(json.dumps(data,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--late',action='store_true')
    if parser.parse_args().late:print(*late())
    else:select()
