import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
import multiprocessing as mp
JOBS={
 'fistR_head':('fistR','armR',[46.1,0],'head',[('HEAD','out',2.0),('FISTR','in',2.0)],[('HEAD','in',2.0)],[('FRONT','in',1.0)]),
 'fistL_head':('fistL','armL',[40.8,0],'head',[('HEAD','out',2.0),('FISTL','in',2.0)],[('HEAD','in',2.0)],[('FRONT','in',1.0)]),
}
def job(a):
    k,seed=a;b,par,pp,mem,Qc,Gc,Lc=JOBS[k];R=np.load('qreg_%s.npy'%b);rng=np.random.default_rng(seed)
    starts=[[*R[rng.integers(len(R))],*rng.uniform(-40,40,2),rng.uniform(10,60)] for _ in range(30)]
    x,rms,mx,pen=fit_link(b,par,pp,mem,Qc,Gc,Lc,x0s=starts)
    np.save('cf2_%s_%d.npy'%(k,seed),x);return '%-12s s%d rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(k,seed,rms,mx,pen,*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[('fistR_head',1),('fistL_head',1),('fistR_head',2),('fistL_head',2)]): print(r,flush=True)
