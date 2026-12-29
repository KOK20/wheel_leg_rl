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
if __name__=='__main__':
    main()