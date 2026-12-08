import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
from artsil import SIL
from shapely import contains_xy
import multiprocessing as mp
from fitfists4 import WIN,PAR
MEMART={'head':'g_голова','torso':'p_платье_wb'}
def job(a):
    b,mem,seed=a;R=np.load('win_%s.npy'%b);rng=np.random.default_rng(seed);par,pp=PAR[b]
    poly=SIL[MEMART[mem]][1].buffer(15);x0,y0,x1,y1=poly.bounds
    cand=np.c_[rng.uniform(x0,x1,4000),rng.uniform(y0,y1,4000)];cand=cand[contains_xy(poly,cand[:,0],cand[:,1])]
    starts=[]
    for k in range(40):
        Q=R[rng.integers(len(R))];G=cand[rng.integers(len(cand))]
        Qw=wpt(D[b],Q);Gw=wpt(D[mem],G);L=np.median(np.linalg.norm(Qw-Gw,axis=1));starts.append([*Q,*G,L])
    GC={'head':[('MID','in',2.0)],'torso':[('TFRONT','in',2.0)]}
    x,rms,mx,pen=fit_link(b,par,pp,mem,WIN[b],GC[mem],[('MID','in',1.0)],x0s=starts)
    np.save('cf6_%s_%s_%d.npy'%(b,mem,seed),x);return '%s->%s s%d rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(b,mem,seed,rms,mx,pen,*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[('fistL','head',1),('fistR','head',1),('fistL','head',2),('fistR','head',2)]): print(r,flush=True)
