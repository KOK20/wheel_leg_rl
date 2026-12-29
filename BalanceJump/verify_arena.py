"""Local integration and consistency checks. Pass --ui for native window tests."""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from arena import Arena, ARENAS, TRAIN_SEED
from arena_benchmark import get_map, held_out, run
from study_analysis import analyze,read
from controllers import DualRobot

def check():
    analyze()
    for kind,seed in [(k,TRAIN_SEED) for k in ARENAS]+held_out():
        a=get_map(kind,seed)
        m=a.model()
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        assert m.nu==6 and m.nsensordata==28 and m.nhfield==1
        for i,j in [(90,90),(12,149),(158,43),(55,119)]:
            x,y=(i-90)*.05,(j-90)*.05
            h=a.surface_z(m,d,x,y)
            assert abs(h-a.grid[j,i])<2e-6 or any(abs(h-b[-2]-b[-1])<2e-6 for b in a.blocks)
        assert not d.warning.number.any()
    for mode in ('lqr','ppo_pd'):
        r=DualRobot(controller=mode,course=get_map('ridge',TRAIN_SEED))
        poses=[]
        for work in (False,True):
            r.reset()
            r.measure_work=work
            r.target_v=.75
            r.target_turn=-.82
            for j in range(r.hz*2):r.step()
            poses.append(r.d.qpos.copy())
            assert (r.work_j>0)==work and not r.d.warning.number.any()
        assert np.allclose(*poses,atol=1e-10,rtol=0)
    print('Verified split, policy hash, paired trials, 15 models, ground heights and motor-work integration.')

def ui(out):
    from view import Inspector
    import glfw
    from PIL import Image
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE,False)
    win=glfw.create_window(1380,930,'Map verification',None,None)
    assert win
    glfw.make_context_current(win)
    a=Inspector(win,'ppo_pd')
    def key(code):a.key(win,code,0,glfw.PRESS,0)
    def snap(name):
        a.draw()
        if out:
            out.mkdir(exist_ok=True,parents=True)
            rgb=np.empty((a.h,a.w,3),dtype=np.uint8)
            mj.mjr_readPixels(rgb,None,mj.MjrRect(0,0,a.w,a.h),a.ctx)
            Image.fromarray(rgb[::-1]).save(out/(name+'.png'))
    try:
        key(glfw.KEY_Z)
        assert isinstance(a.robot.course,Arena)
        for keycode,k in zip([54,55,56,57,48],ARENAS):
            key(keycode)
            assert a.robot.course.kind==k
            a.draw()
        for k,n in held_out():
            key(glfw.KEY_Y)
            assert a.seed==n and a.robot.course.kind==k
        key(glfw.KEY_Y)
        key(glfw.KEY_U)
        assert len(a.trial.pilot.goals)==500
        for _ in range(450):a.compare_step()
        snap('patrol')
        key(glfw.KEY_U)
        assert not a.trial and not a.robot.measure_work
        for task,file in [('route','results.csv'),('square','square.csv')]:
            if task=='square':key(glfw.KEY_O)
            key(glfw.KEY_ENTER)
            assert a.trial.task==task
            while a.trial:a.compare_step()
            snap(task)
            for mode in ('lqr','ppo_pd'):
                sample=next(r for r in read(file) if int(r['seed'])==a.seed and r['task']==task
                            and r['controller']==mode and int(r['rep'])==0)
                assert a.scores[mode]['reason']==sample['reason'],(a.scores[mode],sample)
            assert not a.robot.d.warning.number.any()
        key(glfw.KEY_I)
        assert a.rep==1
        key(glfw.KEY_G)
        assert a.robot.course.seed==a.seed
        key(glfw.KEY_TAB)
        key(glfw.KEY_Z)
        assert a.robot.course.kind=='rough'
        key(glfw.KEY_B)
        assert not a.robot.course
        print('Map, validation, patrol, route pair, square pair, controller and scene switching OK.')
    finally:
        a.ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ui',action='store_true')
    p.add_argument('--screens',type=Path)
    args=p.parse_args()
    check()
    if args.ui:ui(args.screens)