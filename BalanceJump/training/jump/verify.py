"""Local deterministic check of the exported actors and sensor-only boundary."""
import numpy as np
import mujoco
from sim import Simulation
from level import Level
from policy import DT

def main():
    sim=Simulation()
    m,d=sim.m,sim.d
    assert m.nu==6 and m.nsensordata==28 and sim.skip==10
    print('MuJoCo',mujoco.__version__,'mass',m.body_mass.sum(),'nq',m.nq,'nv',m.nv,'dt',m.opt.timestep)
    assert np.isclose(m.body_mass.sum(),3.442)
    # The second actor sees a replay of just the sensor bus and commands.
    for h,v,trigger in [(0,1.1,0),(30,1.1,0),(35,1.1,1),(60,1.1,1),(60,1.5,1)]:
        sim.reset(h,.68)
        replica=Level()
        peaks=[]
        for k in range(522):
            commands=(v,0.,False)
            u=replica(d.sensordata.copy(),*commands)
            sim.tick(*commands)
            assert np.array_equal(u,d.ctrl)
            assert not d.warning.number.any() and not sim.fell()
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
            assert (u>=m.actuator_ctrlrange[:,0]).all() and (u<=m.actuator_ctrlrange[:,1]).all()
            peaks.append(np.degrees(abs(np.arcsin(-d.xmat[sim.trunk,6]))))
        assert sim.actor.triggers==trigger and sim.actor.mode=='DRIVE'
        assert sim.contacts(sim.deck if h else sim.floor)
        assert not h or min(d.xpos[sim.wheels,0])>.75
        assert np.isclose(d.time,522*DT) and np.mean(peaks[-90:])<1.
        print(f'{h}mm {v} m/s high={trigger} max={max(peaks):.2f} steady={np.mean(peaks[-90:]):.2f} warnings=0')
    for v,after in [(0.,0.),(.8,.8),(1.5,1.5),(-1.5,-1.5),(-1.5,0.),(1.5,0.),(0.,1.5)]:
        sim.reset()
        replica=Level()
        heights=[]
        angles=[]
        count=0
        for k in range(-270,350):
            # Keep the trigger held through recovery, including a midair speed change.
            cmd=(v if k<64 else after,0.,k>=0)
            u=replica(d.sensordata.copy(),*cmd)
            sim.tick(*cmd)
            assert np.array_equal(u,d.ctrl)
            assert (u>=m.actuator_ctrlrange[:,0]).all() and (u<=m.actuator_ctrlrange[:,1]).all()
            assert not sim.fell() and not d.warning.number.any()
            if k>=0:
                count+=int(sim.actor.mode=='JUMP')
                heights.append(1000*(min(d.xpos[sim.wheels,2])-.03555))
                angles.append(abs(np.degrees(np.arcsin(-d.xmat[sim.trunk,6]))))
        assert count==121 and sim.actor.mode=='DRIVE' and sim.contacts(sim.floor)
        assert max(heights)>120 and max(angles[:121])<4 and max(angles)<10
        assert abs(d.qvel[0]-after)<.16
        print(f'jump {v} -> {after}: {max(heights):.1f} mm, option peak {max(angles[:121]):.2f} deg')
if __name__=='__main__':
    main()
