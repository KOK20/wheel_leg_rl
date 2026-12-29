"""Select trained actors at initialization. Inference still only sees the onboard signals."""
import json
import re
from pathlib import Path
from controllers import DualRobot as OriginalRobot
from ppo.turn import Steering

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'continuation_runs'
STUDY=ROOT/'continuation_study'
SLOTS=('split','brace','hook','skew','touchdown')

def actors(spec):
    if spec=='trained':
        spec=json.loads((STUDY/'policy.json').read_text(encoding='utf8'))['actors']
    elif isinstance(spec,str):
        spec=dict(zip(SLOTS,spec.split('.'),strict=True))
    for slot,label in spec.items():
        if slot not in SLOTS:raise ValueError(slot)
        if label in ('-','o'):continue
        match=re.fullmatch(r'(split|brace|hook|touchdown)([0-9]+)',label)
        if not match:raise ValueError(label)
        branch,it=match.groups()
        if (slot=='touchdown')!=(branch=='touchdown'):raise ValueError(label)
        yield slot,RUNS/branch/('actor_'+it+'.npz')

def configure(recovery,spec='trained'):
    for slot,path in actors(spec):
        model=Steering(path)
        if slot=='touchdown':
            recovery.land=model
        else:
            recovery.pool[SLOTS.index(slot)]=model
    recovery.edge=recovery.pool[0]
    recovery.task=int(recovery.edge.w.get('task',1))
    recovery.reset()

class DualRobot(OriginalRobot):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        configure(self.policy.recovery)

