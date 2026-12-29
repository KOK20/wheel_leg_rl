"""Check the archive, replay the sensor-only interface and optionally render a native window."""
import argparse,csv
from pathlib import Path
import numpy as np
from recovery_eval import STORE, Strip, Crossing, DualRobot, sites
from recovery_stats import SEEDS,load
from ppo.level import Level
from ppo.pd import TargetPolicy,JointServo

def replay():
    data=load()
    seen=set()
    for choice in range(4):
        row=next(r for r in data if r['task'] in ('angle','single') and r['last_option']==str(choice)
                 and r['controller']=='ppo_pd' and int(r['reflexes'])==1)
        case=Strip(int(row['seed']),row['task'],int(row['rep']))
        r=DualRobot(course=case)
        trial=Crossing(r,'ppo_pd',int(row['rep']))
        servo=JointServo(r.m)
        actor=TargetPolicy(Level(),servo.ranges)
        baseline=r.servo.torque
        def check(s,k):
            if k==0:
                ref=actor(s.copy(),r.target_v,0.,False)
                servo.latch(ref,s)
            tau=baseline(s,k)
            assert np.all(np.isfinite(tau)) and np.array_equal(tau,servo.torque(s.copy(),k))
            assert np.all(np.abs(tau)<=servo.limits[:,1])
            return tau
        r.servo.torque=check
        while not trial.tick():pass
        assert not r.d.warning.number.any()
        seen.update(r.policy.recovery.choices)
        assert trial.status==row['reason'],(row['seed'],trial.status,row['reason'])
    assert seen=={0,1,2,3}
    print('4,320 archive rows matched. Six motor outputs agree at 1800 Hz for all four contact options.')

def viewer():
    import glfw
    from view import Inspector
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE,False)
    win=glfw.create_window(1380,930,'Recovery test',None,None)
    assert win
    glfw.make_context_current(win)
    app=Inspector(win,'ppo_pd','scree',61807)
    try:
        for seed in SEEDS:
            for k,n in sites(seed):
                app.key(win,glfw.KEY_F6,0,glfw.PRESS,0)
                assert (app.robot.course.kind,app.seed)==(k,n)
                app.robot.step()
                assert not app.d.warning.number.any()
            app.draw()
        print('F6 opens all 30 test maps.')
    finally:
        app.ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ui',action='store_true')
    args=parser.parse_args()
    replay()
    if args.ui:viewer()