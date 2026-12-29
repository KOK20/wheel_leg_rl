from run30 import *
from datetime import datetime
import subprocess
if __name__=='__main__':
    prefix=datetime.now().strftime('retest_%Y%m%d_%H%M%S_%f')
    print('Saving to',HERE/prefix,flush=True)
    raise SystemExit(subprocess.call([sys.executable,'-B','-X','utf8',str(HERE/'run30.py'),'--prefix',prefix,'--jobs',str(min(8,os.cpu_count() or 1))]))
