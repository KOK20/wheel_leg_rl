from pathlib import Path
import sys, json, csv, math
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'RandomPatrol30'))
from run30 import *
from PIL import Image
sites=json.loads((HERE/'design.json').read_text(encoding='utf8'))['scenes']
rows=list(csv.DictReader((HERE/'run.csv').open(encoding='utf-8-sig')))

cases=[(23,9),(25,8),(6,6),(16,8),(26,4),(7,8)]
modes=("lqr","summit")
def getpath(mid,rid,mode):
    return out/f'{mid:02}_{rid:02}_{mode}.npz'
def run_one(job):
    mid,rid,mode=job
    w=next(a for a in rows if int(a['map_id'])==mid and int(a['route'])==rid and a['controller']==mode)
    assert int(w['passed'])==int(mode=='summit')
    s=sites[mid-1]
    a=Arena(s['kind'],s['seed'])
    source=(HERE/'maps'/f'{mid:02}.xml').read_bytes()
    a.xml=source.decode()
    r=DualRobot(course=a);t=Mission(r,mode,'square',rid-1)
    if mode=='lqr':r.policy.recovery=None
    else:install(r,'summit')
    log=[];hits={};pose=r.d.qpos.copy();phys=r.physics_step;trace=[]
    def track():
        pose[:]=r.d.qpos
        phys()
    if mode=='summit':r.physics_step=track
    fields='time_s tilt_deg goals obstacle_count yaw_deg pitch_deg roll_deg left_N right_N trunk_N speed_mps yaw_radps v_cmd yaw_cmd target_index x_m y_m z_m phase contacts left_leg_mm right_leg_mm L_hip_Nm L_knee_Nm L_wheel_Nm R_hip_Nm R_knee_Nm R_wheel_Nm'.split()
    while True:
        status=t.tick()
        sec=t.steps*t.dt
        tilt=math.degrees(math.acos(np.clip(r.d.xmat[t.body,8],-1,1)))
        co=list(t.hit_blocks)
        for g in co:hits.setdefault(str(g),sec)
        a=[sec,tilt,t.reached,len(co),math.degrees(r.yaw),math.degrees(r.pitch),math.degrees(r.roll),*r.loads,r.support,r.speed,r.yaw_rate,r.target_v,r.target_turn,t.pilot.index]
        snapshot=r.d.qpos if mode=='lqr' else pose
        assert np.allclose(snapshot[:3],r.d.xpos[t.body],rtol=0,atol=1e-8)
        log.append([*a,*snapshot])
        pairs=set()
        for u,v in r.d.contact.geom:
            if v in t.blocks:u,v=v,u
            if u in t.blocks:pairs.add(str(u)+'-'+('LR'[r.wheel_ids.index(v)] if v in r.wheel_ids else r.m.geom(v).name))
        trace.append([*a,*snapshot[:3], r.climb.phase if mode=='lqr' else r.policy.mode, '|'.join(sorted(pairs)),*(1000*leg[0] for leg in r.legs),*r.d.actuator_force])
        if status:break
    actual=t.row()
    for k in ('reason','elapsed_s','goals','work_j','peak_tilt_deg','rms_tilt_deg','path_m','blocks'):
        assert str(actual[k])==w[k], (k,actual[k],w[k])
    with getpath(mid,rid,mode).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f);c.writerow(fields);c.writerows(trace)
    assert np.array_equal(log,np.load(getpath(mid,rid,mode))["log"])
    return (mid,rid,mode,status,round(sec,3))
if __name__=='__main__':
    with ProcessPoolExecutor(9) as pool:
        for z in pool.map(run_one,[(i,j,m) for i,j in cases for m in ('lqr','summit')]):print(z,flush=True)
