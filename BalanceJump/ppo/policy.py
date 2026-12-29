"""PPO feature networks and sensor encoding. Inputs: 28 IMU / actuator signals and user commands only."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DT = 1 / 180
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
    def __init__(self, weights):
        with np.load(weights,allow_pickle=False) as f:
            self.w = dict(f)

    def net(self,name,x):
        for i in [0,2,4]:
            key = f'{name}.{i}.'
            x = self.w[key+'weight'] @ x + self.w.get(key+'bias',0.)
            if i!=4:
                x = np.tanh(x)
        return x
