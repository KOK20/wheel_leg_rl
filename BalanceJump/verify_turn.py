"""Run from BalanceJump. The world state is read only for offline scoring."""
import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from controllers import DualRobot


def benchmark(args):
    speed, yaw, duration = args
    r = DualRobot(controller='ppo_pd')
    r.fast = True
    r.target_v = speed or r.drive_command(0)
    hz = r.hz
    for _ in range(3*hz//2):
        r.step()
    origin = r.d.qpos[:2].copy()
    rows = []
    end = duration * hz
    for i in range(end + hz):
        r.target_turn = yaw if i < end else 0.
        r.step()
        assert not r.d.warning.number.any() and not r.policy.impacts
        assert np.isfinite(r.d.qpos).all() and abs(r.pitch) < .45
        rows.append([r.yaw_rate, r.roll, r.pitch, np.linalg.norm(r.d.qpos[:2]-origin)])
    data = np.array(rows)
    coast = data[end:, 0]
    tail = np.flatnonzero(abs(coast) > .12)
    result = dict(version=r.controller, speed_cmd=speed,
                  yaw_cmd=yaw, hold_s=duration, steady_rad_s=data[end-hz//2:end,0].mean(),
                  max_roll_deg=np.degrees(abs(data[:,1]).max()),
                  max_pitch_deg=np.degrees(abs(data[:,2]).max()),
                  coast_deg=np.degrees(coast.sum()/hz),
                  settle_ms=1000*(int(tail[-1])+1)/hz if len(tail) else 0.,
                  drift_mm=data[:,3].max()*1000 if not speed else '')
    assert abs(result['steady_rad_s'] - yaw) < .15, result
    assert result['max_roll_deg'] < 4. and result['settle_ms'] < 450., result
    assert not velocity_violation(r)
    return {k:round(float(v),4) if isinstance(v, (float,np.floating)) else v for k,v in result.items()}


def velocity_violation(r):
    return abs(r.yaw_rate) > .05 or abs(r.roll) > .035


def random_drive(seed):
    rng = random.Random(seed)
    sequence = [(rng.choice([.6,-.6,1,-1,1.5,-1.5,0,0,0]),
                 rng.choice([0,0,3,-3,-9,9]),rng.uniform(.065,1.1))
                for _ in range(20)] + [(0,0,1.6)]
    r = DualRobot(controller='ppo_pd')
    r.fast = True
    d = r.d
    peak = 0.
    for speed,turn,seconds in sequence:
        r.target_v = speed or r.drive_command(0)
        r.target_turn = turn
        for _ in range(round(seconds*r.hz)):
            r.step()
            x = d.xmat[1]
            peak = max(peak, abs(x[7]))
            if (x[8] < .8 or peak > .38 or abs(x[6]) > .42 or r.policy.impacts
                    or not np.isfinite(x).all() or d.warning.number.any()):
                return seed, False, round(peak*57.3,2)
    return seed, abs(d.sensordata[5]) < .05 and abs(d.xmat[1,7]) < .035, round(peak*57.3,2)


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--random',type=int,default=0)
    p.add_argument('--seed',type=int,default=932)
    p.add_argument('--csv',type=Path)
    args = p.parse_args()
    cases = [(v, sign*1.5, 2) for v in (0,1,-1)
             for sign in (1,-1)]
    cases += [(v,w*sign,t) for v,w,t in
              ((0,3,5),(0,9,10),(1,1.8,4),(-1,1.8,4),(.6,2.4,4),
               (-.6,2.4,4),(1.5,1.2,4),(-1.5,1.2,4)) for sign in (1,-1)]
    with Pool(args.jobs) as pool:
        rows = pool.map(benchmark,cases)
        for row in rows:
            print(*row.values())
        if args.csv:
            with args.csv.open('w',encoding='utf-8',newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        if args.random:
            mixed = pool.map(random_drive, range(args.seed, args.seed+args.random), chunksize=1)
            failed = [seed for seed,ok,_ in mixed if not ok]
            print('Random sequences',len(mixed),'peak roll ~',max(x[2] for x in mixed),
                  'deg. Failed seeds',failed)
            assert not failed


if __name__ == '__main__':
    run()
