"""Portable actor. Inputs: 28 IMU / actuator signals and user commands only."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DT = 1 / 180
GEAR = np.array([2., 2., -.6, -2., -2., .6])
IDX = np.array([10,11,16,17,18,22,23,24])
SCALE = np.array([3,2,.1,.1,-.03555,.5,.5,-1/.6])

def encode(sensors, speed, yaw_rate, jump):
    s = np.asarray(sensors)
    if s.shape != (28,) or not np.isfinite(s).all():
        raise ValueError('Expected 28 finite IMU and motor channels')
    w,x,y,z = s[6:10]
    a = np.empty(27, np.float32)
    a[:6] = [speed,float(jump),6*(w*y-x*z),s[4]/6,
             np.clip(s[0]/65,-4,4),np.clip((s[2]-9.80665)/65,-4,4)]
    a[14:19] = [yaw_rate*.5,6*(w*x+y*z),s[3]/6,s[5]/3,np.clip(s[1]/65,-4,4)]
    left,right = s[IDX]*SCALE, -s[IDX+3]*SCALE
    a[6:14] = np.clip((left+right)*.5,-4,4)
    a[19:] = np.clip((left-right)*.5,-4,4)
    return a

class Policy:
    def __init__(self, weights=ROOT/'direct.npz'):
        with np.load(weights,allow_pickle=False) as f:
            self.w = dict(f)
        self.reset()

    def reset(self):
        self.prev = None

    def net(self,name,x):
        for i in [0,2,4]:
            key = f'{name}.{i}.'
            x = self.w[key+'weight'] @ x + self.w.get(key+'bias',0.)
            if i!=4:
                x = np.tanh(x)
        return x

    def __call__(self, sensors, speed=0., yaw_rate=0., jump=False):
        a = encode(sensors,speed,yaw_rate,jump)
        b = self.prev if self.prev is not None else a
        self.prev = a
        main = np.concatenate([a[:14],b[:14]])
        common = self.net('drive',main)
        if 'mix.0.weight' in self.w:
            if self.w['mix.0.weight'].shape[1]==14:
                blend = np.tanh(self.net('mix',main[:14]-main[14:]))**2
            else:
                blend = 1 / (1 + np.exp(-self.net('mix',main)))
            low = self.net('adapt',main)
            common += low + blend*(self.net('parallel',main)-low)
        elif 'adapt.0.weight' in self.w:
            common += self.net('adapt',main)
        if jump and 'jump.0.weight' in self.w:
            common += self.net('jump',main)
        diff = self.net('turn',np.concatenate([a[14:],b[14:]]))
        raw = np.concatenate([common+diff,common-diff])
        return np.tanh(raw.astype(np.float64))*GEAR
