"""Headless sanity checks, including C++ / Python observation and actor parity."""
import argparse
import numpy as np
from policy import ROOT, Policy, encode, GEAR
from sim import Simulation

def check(path, training):
    sim=Simulation(path)
    assert sim.m.nu==6 and sim.m.nsensordata==28
    assert abs(sim.m.body_mass.sum()-3.442)<1e-5
    assert np.allclose(sim.m.actuator_ctrlrange[:,1],np.abs(GEAR))
    original=sim.d.sensordata.copy()
    # Changing the scene outside the robot leaves the actor's sensor input unchanged.
    sim.reset(60,.73)
    np.testing.assert_allclose(sim.d.sensordata,original,rtol=0,atol=1e-10)
    p=Policy(path)
    assert np.array_equal(p(original,1.),sim.actor(sim.d.sensordata,1.))
    if training:
        import ctypes as C
        from train import simulator,PPO,torch
        lib=simulator()
        lib.encode_one.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_double,C.c_void_p]
        lib.encode_one.restype=None
        net=PPO()
        if 'mix.0.weight' in p.w:net.add_mix(p.w['mix.0.weight'].shape[1]==14)
        net.use_jump='jump.0.weight' in p.w
        net.use_adapt='adapt.0.weight' in p.w
        net.load_state_dict({k:torch.from_numpy(v) for k,v in p.w.items()},strict=False)
    rng=np.random.default_rng(137)
    p.reset()
    last=None
    for i in range(100):
        s=rng.normal(0,5,28)
        s[6:10]/=np.linalg.norm(s[6:10])
        v,yaw=rng.uniform(-1.5,1.5,2)
        j=bool(i%2)
        tau=p(s,v,yaw,j)
        assert np.isfinite(tau).all() and (abs(tau)<=abs(GEAR)).all()
        if training:
            x=np.empty(27,np.float32)
            lib.encode_one(s.ctypes.data,v,yaw,j,x.ctypes.data)
            np.testing.assert_allclose(encode(s,v,yaw,j),x,rtol=1e-6,atol=1e-6)
            hist=np.r_[x,x if last is None else last]
            with torch.no_grad():
                common,diff=net.actor(torch.from_numpy(hist[None,:]))[0].numpy().reshape(2,3)
            expected=GEAR*np.tanh(np.r_[common+diff,common-diff])
            np.testing.assert_allclose(tau,expected,atol=3e-6)
            last=x
    print('OK: scene, limits, unchanged feedback at reset, 100 actor samples',
          '+ C++ / PyTorch parity' if training else '')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',default=ROOT/'policy.npz')
    parser.add_argument('--training',action='store_true')
    a=parser.parse_args()
    check(a.weights,a.training)
