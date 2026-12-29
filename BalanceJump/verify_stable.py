"""Small inference-only cross-check, including the GUI's factory and controller switches."""
import csv, json
import numpy as np
from stable_corner import DualRobot
from stable_policy import STUDY,RUNS,parse,ROOT
from freeze_stable import verify,hashes
import stable_eval,stable_corner
stable_eval.install=stable_corner.configure
from stable_eval import run

def main():
    schedule=verify()
    assert len(schedule['layouts'])==100
    lock=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))
    assert lock['extras']==hashes(ROOT/k for k in lock['extras'])
    r=DualRobot(controller='ppo_pd')
    r.reset()
    assert r.policy.recovery is not None
    for key,path in parse('stable')[0].items():
        net=r.policy.recovery.post if key=='jump' else r.policy.steering.arc
        with np.load(path) as p:
            assert all(np.array_equal(net.w[k],p[k]) for k in p.files)
    assert r.m.nsensordata==28 and r.m.nu==6
    for code in ('ppo_pd','lqr','ppo_pd'):
        if r.controller!=code:r.request_controller(code)
        for i in range(300):
            r.target_v=r.drive_command(0)
            r.step()
        assert r.controller==code and r.state!='halt' and not r.d.warning.number.any()
    print('PPO + PD / LQR switch OK')
    with (STUDY/'all_runs.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    assert len(data)==5760 and len({(x['task'],x['seed'],x['rep'],x['controller'])for x in data})==5760
    for task in ('angle','single','jump'):
        x=next(x for x in data if x['controller']=='stable' and x['task']==task and int(x['rep'])==(2 if task=='jump' else 5))
        row=run((x['family'],int(x['seed']),task,int(x['rep']),'stable'))
        assert row['reason']!='warning'
        print(task,'local',row['reason'],'reference',x['reason'])
    print('All artifacts verified',json.loads((RUNS/'audit.json').read_text())['rounds'])
if __name__=='__main__':main()


