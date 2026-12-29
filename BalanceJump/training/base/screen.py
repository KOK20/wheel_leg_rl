"""Compare validation trials at original integration rate (not the test seeds)."""
import sys,os
from multiprocessing import Pool
os.environ['OPENBLAS_NUM_THREADS']='1'
from evaluate import trial,Simulation,np

def score(file):
    sim=Simulation(file)
    rng=np.random.default_rng(405)
    def test(task,vs,h=0):
        rows=[trial(sim,task,v,h,rng,i) for i,v in enumerate(vs)]
        return str(sum(int(r['ok']) for r in rows))+'/'+str(len(rows))
    result=[test('flat',[0.,.6,1.,1.5,-.6,-1.5]),test('turn',[1.,-1.]),test('jump',[0.,.8,-.6])]
    for h in [25,35,45,50,60]:
        result.append(test('step',[.7,1.1,1.5],h))
    return ' '.join([file]+result)

if __name__=='__main__':
    print('weights flat turn jump step25 step35 step45 step50 step60')
    with Pool(min(len(sys.argv)-1,10)) as pool:
        for row in pool.map(score,sys.argv[1:]):print(row,flush=True)
