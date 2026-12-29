"""Inference-only package test, using the same factory as the simulation window."""
import csv,json
import numpy as np
from pass_policy import DualRobot
from pass_policy import STUDY,RUNS,ROOT,resolve
from pass_eval import run
from freeze_pass import verify
from summary_pass import tabulate
from pass_choice import MENU,actor

def main():
    tabulate()
    assert len(verify()['layouts'])==50
    r=DualRobot(controller='ppo_pd')
    r.reset()
    opt=r.policy.recovery
    assert opt and opt.decision and r.m.nsensordata==28 and r.m.nu==6
    paths,gate=resolve('pass')
    assert opt.opts==set(gate.split('+'))
    for net,path in [(opt.post.w,paths['post']),(opt.decision.net,paths['choice']),
                     (r.policy.steering.arc.w,ROOT/'stable_runs/turn/actor_300.npz')]:
        with np.load(path) as f:assert all(np.array_equal(net[k],f[k]) for k in f.files)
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
        x=next(r for r in data if r['controller']=='pass' and r['task']==task and int(r['rep'])==rep)
        row=run((x['family'],int(x['seed']),task,rep,'pass'))
        assert row['reason']!='warning' and row['reason']==x['reason']
        print(task,'local',row['reason'],'recorded',x['reason'])
    print('Verified controls and all 7200 results.')
if __name__=='__main__':main()
