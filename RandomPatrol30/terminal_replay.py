from run30 import *
import collections
# Replay the unmodified task. Only the observer reads the terminal trace.
def replay(w):
    num=int(w['map_id']);rid=int(w['route']);m=w['controller']
    a=Arena(w['kind'],int(w['seed']))
    a.xml=(HERE/'maps'/f'{num:02}.xml').read_text(encoding='utf-8')
    r=DualRobot(course=a)
    trial=Mission(r,m,'square',rid-1,speed=.85)
    if m=='lqr':r.policy.recovery=None
    else: install(r,'summit')
    sample=(num,rid) in [(7,8),(20,5)]
    log=collections.deque(maxlen=round(.3/trial.dt))
    arrivals=[];contacts={};history=[]
    while True:
        end=trial.tick()
        sec=trial.steps*trial.dt
        if trial.reached>len(arrivals):arrivals.append(round(sec,6))
        for k in trial.hit_blocks:
            contacts.setdefault(str(k),round(sec,6))
        angle=math.degrees(math.acos(max(-1.,min(1.,r.d.xmat[trial.body,8]))))
        val=[angle,abs(r.speed),abs(r.yaw_rate),min(r.loads)]
        log.append(val)
        if sample:history.append([sec,*val,*r.d.qpos[:2],trial.reached,len(contacts)])
        if end:break
    z=trial.row()
    for k in ('reason','elapsed_s','goals','work_j','peak_tilt_deg','path_m','rms_tilt_deg'):
        assert str(z[k])==w[k],(num,rid,m,k,z[k],w[k])
    ang,v,yaw,load=zip(*log)
    cap=max(ang); other=max(v)<.2 and max(yaw)<.35 and min(load)>1
    eligible=trial.status in ('pass_ok','unstable')
    checks={f'angle_{h}': int(eligible and cap<h and other) for h in (5,10,15,20,25,180)}
    assert checks['angle_10']==int(w['passed'])
    if sample:
        with (HERE/'analysis'/f'trace_{num}_{rid}_{m}.csv').open('w',newline='') as f:
            c=csv.writer(f);c.writerow(['t_s','tilt_deg','abs_v','abs_yaw_rate','min_support_N','x','y','targets','blocks']);c.writerows(history)
    return dict(map_id=num,route=rid,mode=m,terrain=w['terrain'],end_reason=end,**{f't{i+1}':v for i,v in enumerate((arrivals+['']*4)[:4])},first_block=min(contacts.values(),default=''),blocks=len(contacts),terminal_max_angle=cap,terminal_max_v=max(v),terminal_max_yaw=max(yaw),terminal_min_load=min(load),other_quiet=int(other),**checks)
if __name__=='__main__':
    (HERE/'analysis').mkdir(exist_ok=True)
    plan=json.loads((HERE/'design.json').read_text(encoding='utf8'))
    rows=list(csv.DictReader((HERE/'run.csv').open(encoding='utf-8-sig')))
    rows.sort(key=lambda w:(int(w['map_id']),int(w['route'])) not in [(7,8),(20,5)])
    start=time.monotonic()
    with ProcessPoolExecutor(11) as pool,(HERE/'analysis'/'terminal.csv').open('w',encoding='utf-8-sig',newline='') as f:
        for i,y in enumerate(pool.map(replay,rows),1):
            if i==1:writer=csv.DictWriter(f,fieldnames=y);writer.writeheader()
            writer.writerow(y)
            if i%50==0 or i==4:
                f.flush();print(i,'verified;',int(time.monotonic()-start),'s',flush=True)