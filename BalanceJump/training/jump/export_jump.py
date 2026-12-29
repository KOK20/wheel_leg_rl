"""Interpolate two related PPO checkpoints offline, with no extra runtime actions."""
import numpy as np
from pathlib import Path
def blend(root,output):
    root=Path(root)
    with np.load(root/'j6/actor_60.npz') as a,np.load(root/'j9/actor_330.npz') as b:
        assert set(a.files)==set(b.files)
        np.savez(output,**{k:a[k]*.62+b[k]*.38 for k in a.files})
if __name__=='__main__':
    blend('runs','launch.npz')