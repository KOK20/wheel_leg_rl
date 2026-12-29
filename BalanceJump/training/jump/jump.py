"""PPO jump option. Observations are the same IMU/motor bus as in Level."""
import numpy as np
from policy import Policy, ROOT

class JumpActor:
    def __init__(self, weights, length=118, rim=6., prep=None, ticks=24, resume=16):
        self.net=Policy(weights)
        self.landing=None
        self.reverse=None
        self.backward=False
        self.prep=Policy(prep) if prep else None
        self.ticks=ticks if prep else 0
        self.resume=resume if prep else 0
        self.length=length+self.ticks-self.resume
        self.rim=rim
        t=np.arange(length)[:,None]
        self.clock=(2*np.exp(-((t-6*np.arange(16))/5.)**2)).astype(np.float32)

    @classmethod
    def release(cls,landing=ROOT/'landing.npz',duration=48):
        actor=cls(ROOT/'launch.npz',122,6.,ROOT/'crouch.npz',24,14)
        actor.landing=Policy(landing)
        actor.reverse=(Policy(ROOT/'reverse_push.npz'),Policy(ROOT/'reverse_land.npz'))
        actor.length=73+duration
        return actor

    def predict(self,k,a,last):
        # Both jump bits are zero in the option. Time since request is internal.
        if not 0<=k<self.length:
            raise ValueError('Invalid jump tick')
        if k==0:
            self.backward=self.reverse is not None and a[0]<-.9
        if k<self.ticks:
            net=self.prep
        elif self.landing is not None and k>=73:
            net=self.reverse[1] if self.backward else self.landing
            k-=73
        else:
            k=k-self.ticks+self.resume
            net=self.reverse[0] if self.backward else self.net
        x=np.concatenate((a[:14],last[:14],self.clock[k]))
        x[1]=x[15]=0
        return net.net('drive',x)+net.net('adapt',x)

    def limit(self,u,sensors):
        for j in (2,5):
            speed=sensors[16+j]*.03555
            if speed*u[j]>0:
                u[j]*=min(1.,max(0.,(self.rim-abs(speed))*.5))
