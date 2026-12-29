"""Small inference-only cross-check, including the GUI's factory and controller switches."""
import csv, json
import numpy as np
from reward_policy import DualRobot
from reward_policy import STUDY,RUNS,actors
from freeze_reward import verify
from reward_eval import run

def main():
    schedule=verify()
    assert len(schedule['layouts'])==30
    r=DualRobot(controller='ppo_pd')
    r.reset()
    assert r.policy.recovery is not None
    for key,path in actors('reward'):
        net=r.policy.recovery.land if key=='landing' else r.policy.recovery.pool[1]
        if key=='edge':assert r.policy.recovery.pool[2] is net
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
    assert len(data)==4320 and len({(x['task'],x['seed'],x['rep'],x['controller'])for x in data})==4320
    for task in ('angle','single','jump'):
        x=next(x for x in data if x['controller']=='reward' and x['task']==task and int(x['rep'])==(2 if task=='jump' else 5))
        row=run((x['family'],int(x['seed']),task,int(x['rep']),'reward'))
        assert row['reason']!='warning'
        print(task,'local',row['reason'],'reference',x['reason'])
    print('All artifacts verified',json.loads((RUNS/'audit.json').read_text())['rounds'])
if __name__=='__main__':main()

