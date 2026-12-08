import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
from qregion import region
import multiprocessing as mp
WIN={'fistL':[('FISTL','in',2.0),('DRESS','out',2.0),('LENS','out',2.0),('HEAD','out',2.0)],
     'fistR':[('FISTR','in',2.0),('DRESS','out',2.0),('LENS','out',2.0),('HEAD','out',2.0),('FISTL','out',2.0)]}
PAR={'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0])}
GC={'head':[('HEAD','in',2.0)],'torso':[('TFRONT','in',2.0)]}
def job(a):
    b,mem,seed=a;R=np.load('win_%s.npy'%b);rng=np.random.default_rng(seed);par,pp=PAR[b]
    starts=[[*R[rng.integers(len(R))],*rng.uniform(-40,40,2),rng.uniform(10,60)] for _ in range(30)]
    x,rms,mx,pen=fit_link(b,par,pp,mem,WIN[b],GC[mem],[('MID','in',1.0)],x0s=starts)
    np.save('cf4_%s_%s_%d.npy'%(b,mem,seed),x);return '%s->%s s%d rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(b,mem,seed,rms,mx,pen,*x)
if __name__=='__main__':
    for b in ('fistL','fistR'):
        X,Y=region(b,WIN[b],(-40,-40,30,30));np.save('win_%s.npy'%b,np.c_[X,Y]);print(b,'window pts',len(X),(X.min(),X.max(),Y.min(),Y.max()) if len(X) else '',flush=True)
    with mp.Pool(2) as p:
        for r in p.imap(job,[('fistL','head',1),('fistR','head',1),('fistL','torso',1),('fistR','torso',1)]): print(r,flush=True)
