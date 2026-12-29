"""Sensor-only PPO+PD. The evaluation terrain is never an input to this module."""
import json,re
from stable_corner import Corner,configure as previous
from stable_policy import OriginalRobot,ROOT,Steering

RUNS=ROOT/'pass_runs'
STUDY=ROOT/'pass_study'

def resolve(spec):
    if spec=='pass':
        spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    hit,land,arc,gate=spec.split('.')
    options=gate.split('+')
    decision=[g[3:] for g in options if re.fullmatch(r'net[0-9]+',g)]
    if len(decision)>1 or set(options)-{'base','split','filter','soft','full','wide','short','mid','fast','hard','low','rise','merge','guard','hold','coast','release',*('net'+v for v in decision)}:
        raise ValueError(gate)
    files={}
    if decision:files['choice']=RUNS/'choice'/('actor_'+decision[0]+'.npz')
    for branch,key,names in [(hit,'edge',('line','yaw')),(land,'post',('stop',)),(arc,'turn',('arc',))]:
        if branch=='old':continue
        match=re.fullmatch('([a-z]+)([0-9]+)',branch)
        if not match or match[1] not in names:raise ValueError(branch)
        files[key]=RUNS/match[1]/('actor_'+match[2]+'.npz')
    return files,gate

class Response(Corner):
    def __init__(self,files,gate):
        super().__init__(files.get('post',ROOT/'stable_runs/settle/actor_450.npz'),'gentle')
        if 'edge' in files:
            self.pool[1]=self.pool[2]=Steering(files['edge'])
        self.opts=set(gate.split('+'))
        self.after_jump=False
        self.free_ticks=0
        self.decision=None
        if 'choice' in files:
            from pass_choice import Decision
            self.decision=Decision(files['choice'].stem.split('_')[1])

    def reset(self):
        super().reset()
        self.after_jump=False
        self.free_ticks=0
        if getattr(self,'decision',None):self.decision.reset()

    def activate(self,p,s,a,b):
        # An asymmetric impact during an arc can be ambiguous. Small bumps are
        # handled by the tracking actor if the speed difference is transient.
        turn=p.steering.active or self.turning>1
        start=self.age<0 and p.phase<0 and p.jump_tick<0 and not self.landing
        if start and turn and self.opts.intersection(('filter','soft','full','hard')):
            f=1. if 'filter' in self.opts else 2.6 if 'hard' in self.opts else 1.65
            if abs(a[23]-b[23])<.22*f and b[10]-a[10]<.17*f and a[4]>-.25*f:
                p.cooldown=max(p.cooldown,1)
        if p.jump_tick==0:self.after_jump=True
        result=super().activate(p,s,a,b)
        if self.decision:
            # Re-arm after a settled interval so consecutive obstacles in a
            # long drive can each receive a fresh, independent decision.
            if result and self.age==0:
                if self.contacts==1 or self.free_ticks>=270:
                    self.decision.reset()
                else:
                    self.decision.index=-1
            self.free_ticks=0 if result else self.free_ticks+1
        if result or p.steering.active:self.after_jump=False
        if start and result:
            if not turn and self.opts.intersection(('split','wide','full')) and self.choices[-1]==0:
                self.edge=self.pool[1]
                self.task=int(self.edge.w['task'])
            if turn and self.opts.intersection(('wide','full')) and self.choices[-1] in (1,2):
                self.edge=self.pool[1]
                self.task=int(self.edge.w['task'])
            if not turn and 'merge' in self.opts and self.choices[-1]==3 and b[10]-a[10]>.24:
                self.edge=self.pool[1]
                self.task=int(self.edge.w['task'])
        return result

    def action(self,p,s,a,b,f,prev,common,contact):
        if contact and self.edge is self.pool[1]:
            if self.decision:self.decision.update(self,s,a,b)
            # Set a fixed transition once per response. The shift uses no map data.
            if 'mid' in self.opts and self.age==37:self.age=39
            if 'fast' in self.opts and self.age==30:self.age=39
            if 'low' in self.opts and self.age==34 and self.speed>.79:self.age=39
            if 'short' in self.opts and self.age==34:self.age=39
            if 'rise' in self.opts and self.age==57:self.age=64
            if 'guard' in self.opts and self.age==75 and abs(a[10])>1.15:self.age=95
        if self.after_jump and self.landing==1 and 'hold' in self.opts and abs(a[0])<.08:
            self.landing=2
        if self.after_jump and self.landing and p.mode=='DRIVE':
            if 'release' in self.opts and self.landing<93 and abs(a[0])<.08:
                self.landing=0
            if 'coast' in self.opts and self.landing<120 and abs(a[0])>.1:
                self.landing=0
        return super().action(p,s,a,b,f,prev,common,contact)

def install(r,spec):
    if spec=='stable':return previous(r,'stable')
    files,gate=resolve(spec)
    r.policy.recovery=Response(files,gate)
    r.policy.steering.arc=Steering(files.get('turn',ROOT/'stable_runs/turn/actor_300.npz'))

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        install(self,'pass')
