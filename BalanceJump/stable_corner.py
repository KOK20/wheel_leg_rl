"""Load the selected steering response, and keep existing head-on responses unchanged."""
import json
from stable_policy import STUDY, OriginalRobot, install as normal
from stable_policy import StableRecovery,parse,ROOT,Steering

class Corner(StableRecovery):
    def __init__(self,weights,gate):
        super().__init__(weights,'base')
        self.corner=gate
        self.gentle=Steering(ROOT/'continuation_runs/hook/actor_100.npz')
        self.turning=0

    def reset(self):
        super().reset()
        self.turning=0

    def activate(self,p,s,a,b):
        if p.steering.active:self.turning=132
        else:self.turning=max(0,self.turning-1)
        start=self.age<0 and self.turning and not self.landing
        result=super().activate(p,s,a,b)
        if start and result and self.task==6:
            # A one-frame impact during a steering command may already contain
            # lateral motion. Do not shorten the original sequence for a strong strike.
            severe=b[10]-a[10]>.30 or abs(a[23]-b[23])>.4 or a[4]<-.45
            if self.corner=='gentle' or not severe:
                self.edge=self.gentle
        return result

def configure(r,spec):
    if spec=='stable':spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['runtime']
    jump,turn,gate=spec.split('.')
    if gate not in ('gentle','mild'):return normal(r,spec)
    paths,_=parse(jump+'.'+turn+'.base')
    r.policy.recovery=Corner(paths.get('jump'),gate)
    if 'turn' in paths:r.policy.steering.arc=Steering(paths['turn'])

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        configure(self,'stable')

if __name__=='__main__':
    import stable_eval
    stable_eval.install=configure
    stable_eval.main()

