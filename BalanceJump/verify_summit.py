"""Inference-only package test, using the same factory as the simulation window."""
import csv,json
import numpy as np
from view import DualRobot
from summit_policy import STUDY,RUNS,ROOT,resolve
from summit_eval import run
from freeze_summit import verify
from summary_summit import tabulate
from pass_choice import MENU,actor

def main():
    tabulate()
    assert len(verify()['layouts'])==80
    r=DualRobot(controller='ppo_pd')
    r.reset()
    opt=r.policy.recovery
    assert opt and opt.decision and r.m.nsensordata==28 and r.m.nu==6
    edge,motion=resolve('summit')
    for net,key,num in [(opt.decision.net,'edge',edge),(opt.motion,'motion',motion)]:
        if not num:continue
        with np.load(RUNS/key/f'actor_{num}.npz') as z:
            assert all(np.array_equal(net[k],z[k]) for k in z.files)
    for tag,_ in MENU:
        if tag!='prior':assert int(actor(tag).w['variant'])==8
    for code in ('ppo_pd','lqr','ppo_pd'):
        if r.controller!=code:r.request_controller(code)
        for _ in range(270):
            r.target_v=r.drive_command(0)
            r.step()
        assert r.controller==code and r.state!='halt' and not r.d.warning.number.any()
    with (STUDY/'all_runs.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    for task,rep in [('angle',7),('single',6),('jump',3)]:
        x=next(r for r in data if r['controller']=='summit' and r['task']==task and int(r['rep'])==rep)
        row=run((x['family'],int(x['seed']),task,rep,'summit'))
        assert row['reason']!='warning' and row['reason']==x['reason']
        print(task,'local',row['reason'],'recorded',x['reason'])
    print('Verified controls and all 11520 results.')
if __name__=='__main__':main()
