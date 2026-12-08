import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
import multiprocessing as mp
JOBS={
 'fistR_headF':('fistR','armR',[46.1,0],'head',[('FISTR','in',2.0)],[('HEAD','in',2.0),('FISTC','in',2.0)],[('FISTC','in',1.5)]),
 'fistL_headF':('fistL','armL',[40.8,0],'head',[('FISTL','in',2.0)],[('HEAD','in',2.0),('FISTC','in',2.0)],[('FISTC','in',1.5)]),
}
def job(a):
    k,seed=a;b,par,pp,mem,Qc,Gc,Lc=JOBS[k];rng=np.random.default_rng(seed);Pb=pin_body(b,par,pp)
    starts=[[*rng.uniform(-12,10,2),*rng.uniform(-40,40,2),rng.uniform(8,30)] for _ in range(40)]
    x,rms,mx,pen=fit_link(b,par,pp,mem,Qc,Gc,Lc,x0s=starts)
    np.save('cf3_%s_%d.npy'%(k,seed),x);return '%-12s s%d rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(k,seed,rms,mx,pen,*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[('fistR_headF',1),('fistL_headF',1),('fistR_headF',2),('fistL_headF',2)]): print(r,flush=True)
