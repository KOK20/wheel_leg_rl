"""Resume one of our saved PPO checkpoints into a fresh training directory."""
import argparse, time, subprocess, sys
from pathlib import Path
import torch

parser=argparse.ArgumentParser()
parser.add_argument('checkpoint',type=Path)
parser.add_argument('--iters',type=int,required=True)
a=parser.parse_args()
data=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
if a.iters<=data['iteration']:
    parser.error('iters must exceed the checkpoint iteration')
cfg=data['config'].copy()
cfg.update(resume=str(a.checkpoint),finetune=False,iters=a.iters,
           out='runs/resumed_'+time.strftime('%Y%m%d_%H%M%S'))
cmd=[sys.executable,'-u','train.py']
for k,v in cfg.items():
    if isinstance(v,bool):
        if v:cmd.append('--'+k)
    else:cmd.extend(['--'+k,str(v)])
print('Saving to',cfg['out'],flush=True)
subprocess.run(cmd,check=True)
