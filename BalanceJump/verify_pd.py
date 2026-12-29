"""Replay actual PPO + PD control. Only evaluation reads scene state."""
import argparse
import csv
from pathlib import Path
from multiprocessing import Pool
from unittest.mock import patch

import numpy as np

from controllers import DualRobot
from ppo.pd import LEG, WHEEL


def check_servo():
    r = DualRobot(controller="ppo_pd")
    r.target_v = r.drive_command(0)
    assert not callable(r.policy)
    for _ in range(210):
        r.step()
    with patch.object(r.servo,"torque",wraps=r.servo.torque) as inner, \
         patch.object(r.policy,"action",wraps=r.policy.action) as outer:
        r.step()
        assert outer.call_count == 1 and inner.call_count == 10
    s = r.d.sensordata.copy()
    torque = r.servo.torque(s,0)
    for j in range(6):
        obs = s.copy()
        obs[10+j] += .002
        expected = torque.copy()
        expected[j] -= .002*r.servo.kp[j]
        np.testing.assert_allclose(r.servo.torque(obs,0),expected,atol=1e-12)
        obs = s.copy()
        obs[16+j] -= .20
        expected = torque.copy()
        expected[j] += .20*r.servo.kd[j]
        np.testing.assert_allclose(r.servo.torque(obs,0),expected,atol=1e-12)
    assert np.allclose(r.servo.q[LEG], r.servo.target.angles)
    assert np.allclose(r.servo.dq[WHEEL], r.servo.target.spin)
    assert abs(r.speed)<.005
    assert r.jump()
    for _ in range(305):
        r.step()
    assert r.peak>.12 and abs(r.pitch)<.045
    r.reset()
    assert r.servo.target is None
    print("Encoder perturbations, 1:10 rate, no direct torque call, jump, reset OK")


def trial(args):
    task,v,w,h,gap = args
    r = DualRobot(controller='ppo_pd')
    if h:r.set_step(h,gap=gap)
    r.fast = True
    r.target_v = r.drive_command(0) if h or not v else v
    for _ in range(180 if h else 270):
        r.step()
    if h:r.target_v=v
    if task=='jump':
        assert r.jump()
    pitch=roll=0.
    rates=[]
    ok=True
    approach=None
    end=1800 if task=='turn' else 0
    for i in range(980 if h else end+360):
        r.target_turn=w if i<end else 0.
        r.step()
        assert np.isfinite(r.d.qpos).all() and not r.d.warning.number.any()
        assert (abs(r.d.ctrl)<=r.m.actuator_ctrlrange[:,1]+1.e-9).all()
        roll=max(roll,abs(r.roll))
        pitch=max(pitch,abs(r.pitch))
        if r.d.xmat[1,8]<.50:
            ok=False
            break
        if end-90<=i<end:
            rates.append(r.yaw_rate)
        if h:
            if approach is None and r.impact is not None:
                approach=i
            if approach is not None and i>=approach+340:
                break
    rate=float(np.mean(rates)) if rates else 0.
    ok=bool(ok and abs(r.pitch)<.09 and abs(r.roll)<.07 and abs(r.speed-v)<.21
            and abs(r.yaw_rate)<.1 and abs(rate-w)<.2)
    if h:
        ok=bool(ok and all(r.top) and r.d.qpos[0]>r.edge+.08)
    else:
        ok=ok and not r.policy.impacts
    if task=='jump':ok=bool(ok and r.peak>.115)
    return dict(mode=r.controller,task=task,command=v,yaw=w,height=h,gap=gap,
                final_speed=round(float(r.speed),4),yaw_steady=round(rate,4),
                jump_mm=round(1000*r.peak,2) if task=='jump' else '',
                pitch_deg=round(float(np.degrees(pitch)),3),roll_deg=round(float(np.degrees(roll)),3),
                impacts=r.policy.impacts,high=int(r.policy.high),passed=int(ok))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--random',type=int,default=0,help='Additional step trials with randomized commands and starts')
    parser.add_argument('--seed',type=int,default=45199)
    parser.add_argument('--stress',action='store_true',help='Extra high-speed low steps at varied gaps')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    check_servo()
    cases=[(t,v,0,0,None) for t in ('flat','jump') for v in (0,1,-1,1.5,-1.5)]
    cases+=[('turn',v,w,0,None) for v,w in [(0,3),(0,-3),(0,9),(0,-9),(1,1.5),(-1,-1.5)]]
    heights=range(25,61) if args.full else (25,30,35,50,60)
    cases+=[('step',v,0,h,None) for v in ((.7,1.,1.5) if args.full else (1.,)) for h in heights]
    rng=np.random.default_rng(args.seed)
    for _ in range(args.random):
        cases.append(('step',round(rng.uniform(.7,1.5),3),0,int(rng.integers(25,61)),round(rng.uniform(.3,1.2),4)))
    if args.stress:
        cases += [('stress',1.5,0,h,g) for h in range(25,35) for g in (.35,.52,.77,.81,.83,1.)]
        stress = np.random.default_rng(67392)
        for _ in range(200):
            cases.append(('stress',round(stress.uniform(1.,1.5),3),0,
                          int(stress.integers(25,35)),round(stress.uniform(.3,1.2),4)))
    with Pool(args.jobs) as pool:
        rows=pool.map(trial,cases,chunksize=1)
    if args.csv:
        with args.csv.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for task in ('flat','turn','jump','step','random','stress'):
        group=[r for r in rows if
               ('random' if r['gap'] is not None and r['task']=='step' else r['task'])==task]
        if not group:continue
        failed=[(r['command'],r['yaw'],r['height']) for r in group if not r['passed']]
        print('ppo_pd',task,len(group)-len(failed),'/',len(group),'failed:',failed[:20])
    if any(not r['passed'] for r in rows):
        raise SystemExit(1)


if __name__=='__main__':
    main()
