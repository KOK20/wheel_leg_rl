"""Assemble independent PPO-trained actor heads for offline validation."""
from pathlib import Path
import argparse
import numpy as np

def assemble(drive, turn, jump, dest):
    weights={}
    for role,path in [('drive',drive), ('turn',turn or drive), ('jump',jump or drive)]:
        with np.load(path,allow_pickle=False) as src:
            if role+'.0.weight' not in src:
                raise ValueError(f'{path} has no {role} parameters')
            weights.update((k,src[k]) for k in src.files if k.startswith(role+'.'))
            if role=='drive':
                weights.update((k,src[k]) for k in src.files if k.startswith(('adapt.','parallel.','mix.')))
    with open(dest,'wb') as f:
        np.savez(f,**weights)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('drive', type=Path)
    p.add_argument('--turn',type=Path)
    p.add_argument('--jump',type=Path)
    p.add_argument('--out',type=Path,default=Path('candidate.npz'))
    a=p.parse_args()
    assemble(a.drive,a.turn,a.jump,a.out)
