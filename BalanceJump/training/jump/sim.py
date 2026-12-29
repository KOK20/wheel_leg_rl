"""The simulation harness owns all scene state. Policy never receives MjData."""
import numpy as np
import mujoco as mj
from policy import DT, ROOT, Policy
from level import Level

class Simulation:
    def __init__(self, policy_file=None, *, jumper=ROOT/'landing.npz'):
        self.actor=Level(jumper=jumper) if policy_file is None else Policy(policy_file)
        self.m=mj.MjModel.from_xml_path(str(ROOT/'scene.xml'))
        self.d=mj.MjData(self.m)
        self.skip=round(DT/self.m.opt.timestep)
        assert abs(self.skip*self.m.opt.timestep-DT)<1e-10
        self.trunk=self.m.body('trunk').id
        self.wheels=[self.m.body(s+'_wheel').id for s in ('left','right')]
        self.tires=[self.m.geom(s+'_tire_collision').id for s in ('left','right')]
        self.deck=self.m.geom('step').id
        self.floor=self.m.geom('floor').id
        self.reset()

    def reset(self,mm=0,edge=.55,pitch=0.,omega=0.):
        self.actor.reset()
        d=self.d
        mj.mj_resetData(self.m,d)
        if mm:
            d.mocap_pos[0]=[edge+2,0,mm/1000-.04]
        d.qpos[3:7]=[np.cos(pitch/2),0,np.sin(pitch/2),0]
        d.qvel[4]=omega
        mj.mj_forward(self.m,d)

    def tick(self, v, yaw, jump):
        self.d.ctrl[:]=self.actor(self.d.sensordata,v,yaw,jump)
        mj.mj_step(self.m,self.d,nstep=self.skip)

    def contacts(self,surface):
        seen=set()
        for c in self.d.contact:
            if c.dist<=0 and surface in c.geom:
                seen.update(c.geom)
        return all(i in seen for i in self.tires)

    def fell(self):
        return self.d.xmat[self.trunk,8]<.56 or self.d.qpos[2]<.069 or not np.isfinite(self.d.qpos).all()
