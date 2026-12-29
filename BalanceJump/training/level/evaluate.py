"""Deterministic policy evaluation at the scene's original 1/1800 s timestep."""
import argparse,csv
from pathlib import Path
import numpy as np
from sim import Simulation, ROOT
from policy import DT

def trial(sim,kind,v,mm,rng,trial_id,idle=0):
    edge=rng.uniform(.20,.98)
    pitch=rng.uniform(-.013,.013)
    omega=rng.uniform(-.10,.10)
    sim.reset(mm,edge,pitch,omega)
    if kind=='step':
        for _ in range(idle):
            sim.tick(0,0,False)
    jump_at=int(rng.integers(145,213))
    start=0.;rise=clear=0.
    held=best=air=flight=0
    speeds=[];rates=[];last_z=[];angles=[];rolls=[];spins=[]
    yaw=v if kind=='turn' else 0.
    if kind=='turn':v=0.
    switch=kind=='switch'
    N=900 if switch else (540 if mm==0 else 815)
    end=N
    for i in range(N):
        if switch:v=[.8,0.,-.6,0.][min(3,i//225)]
        jumping=kind=='jump' and jump_at<=i<jump_at+18
        d=sim.d
        if i==jump_at:start=d.qpos[2]
        sim.tick(v,yaw,jumping)
        if d.warning.number.any() or not np.isfinite(d.sensordata).all():
            raise FloatingPointError('MuJoCo warning or invalid sensor data during validation')
        angles.append(abs(np.degrees(np.arcsin(np.clip(-d.xmat[sim.trunk,6],-1,1)))))
        rolls.append(abs(np.degrees(np.arctan2(d.xmat[sim.trunk,7],d.xmat[sim.trunk,8]))))
        spins.append(max(abs(d.qvel[8]),abs(d.qvel[11]))*.03555)
        if sim.fell():break
        a=d.xmat[sim.trunk]
        forward=d.qvel[0]*a[0]+d.qvel[1]*a[3]
        speeds.append(forward-v)
        rates.append(d.qvel[5]-yaw)
        last_z.append(a[8])
        wheels=d.xpos[sim.wheels]
        if kind=='jump' and 0<=i-jump_at<=112:
            h=min(wheels[:,2])-.03555
            rise=max(rise,d.qpos[2]-start)
            clear=max(clear,h)
            air=air+1 if h>.005 else 0
            flight=max(flight,air)
        if mm:
            recovered=(min(wheels[:,0])>edge+.065 and d.qpos[2]>mm*.001+.082 and
                       getattr(sim.actor,'mode','DRIVE')=='DRIVE' and a[8]>.965 and sim.contacts(sim.deck))
            held=held+1 if recovered else 0
            best=max(best,held)
            if held>=99 and np.mean(np.abs(speeds[-90:]))<max(.26,v*.30):
                end=i+1
                break
    survived=len(speeds)==end
    err=np.mean(np.abs(speeds[-90:])) if speeds else 99.
    werr=np.mean(np.abs(rates[-90:])) if rates else 99.
    upright=survived and min(last_z[-72:])>.91
    supported=sim.contacts(sim.floor) if mm==0 else sim.contacts(sim.deck)
    ok=upright and supported and err<(.09 if v==0 else max(.16,abs(v)*.18)) and werr<.45
    if switch:
        err=max([np.mean(np.abs(speeds[j-72:j])) for j in (225,450,675,900) if len(speeds)>=j] or [99.])
        ok=ok and err<.16
    if kind=='jump':ok=ok and rise>=.025 and clear>=.015 and flight>=6
    if mm:ok=upright and held>=99 and err<max(.26,v*.30)
    return dict(task=kind,v=v,yaw=yaw,mm=mm,trial=trial_id,edge_m=round(edge,5),
                pitch=round(pitch,6),omega=round(omega,6),jump_tick=jump_at,
                ok=int(ok),fell=int(not survived),t_s=round(len(speeds)*DT,3),
                triggers=getattr(sim.actor,'triggers',0),impacts=getattr(sim.actor,'impacts',0),
                peak_deg=round(max(angles),2),mean_deg=round(np.mean(angles),2),
                end_deg=round(np.mean(angles[-90:]),2),roll_deg=round(max(rolls),2),rim_ms=round(max(spins),2),
                v_mae=round(err,4),yaw_mae=round(werr,4),rise_mm=round(rise*1000,2),
                clear_mm=round(clear*1000,2),flight_ms=round(flight*DT*1000,1),
                supported_ms=round(best*DT*1000,1),x_m=round(d.qpos[0],3))

def suite(args):
    sim=Simulation(args.weights)
    rng=np.random.default_rng(args.seed)
    cases=[('flat',v,0) for v in (0.,.6,-.6,1.,1.5,-1.5)]+[('switch',0.,0)]
    cases += [('turn',v,0) for v in (-1.,1.)]
    cases += [('jump',v,0) for v in (0.,.8,-.6)]
    cases += [('step',v,h) for h in args.heights for v in args.speeds]
    rows=[]
    for task,v,h in cases:
        if task not in args.tasks:continue
        batch=[trial(sim,task,v,h,rng,j) for j in range(args.n)]
        rows.extend(batch)
        def mean(k):return np.mean([r[k] for r in batch])
        print(f'{task:6s} {v:+.2f} {h:02d}mm {sum(r["ok"] for r in batch)}/{args.n} '
              f'falls={sum(r["fell"] for r in batch)} vMAE={mean("v_mae"):.3f} '
              f'yawMAE={mean("yaw_mae"):.2f} rise={mean("rise_mm"):.1f}mm '
              f'clear={mean("clear_mm"):.1f}mm x={mean("x_m"):.2f}',flush=True)
    if args.csv and rows:
        with open(args.csv,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=None)
    p.add_argument('--seed',type=int,default=81293)
    p.add_argument('--n',type=int,default=5)
    p.add_argument('--heights',nargs='+',type=int,default=[25,35,45,50,60])
    p.add_argument('--speeds',nargs='+',type=float,default=[.7,1.1,1.5])
    p.add_argument('--tasks',nargs='+',default=['flat','switch','turn','jump','step'])
    p.add_argument('--csv',default='')
    suite(p.parse_args())
