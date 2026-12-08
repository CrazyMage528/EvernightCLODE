import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
import multiprocessing as mp
D['braidR']=D['braidRm']
JOBS={
 'fistR_head':('fistR','armR',[46.1,0],'head',[('HEAD','out',2.0),('FISTR','in',2.0)],[('HEAD','in',2.0)],[('FRONT','in',1.0)]),
 'fistL_head':('fistL','armL',[40.8,0],'head',[('HEAD','out',2.0),('FISTL','in',2.0)],[('HEAD','in',2.0)],[('FRONT','in',1.0)]),
 'fistL_torso':('fistL','armL',[40.8,0],'torso',[('HEAD','out',2.0),('LENS','out',2.0),('FISTL','in',2.0)],[('TFRONT','in',2.0),('LENS','out',2.0)],[('FRONT','in',1.0)]),
 'fistR_torso':('fistR','armR',[46.1,0],'torso',[('HEAD','out',2.0),('LENS','out',2.0),('FISTR','in',2.0)],[('TFRONT','in',2.0),('LENS','out',2.0)],[('FRONT','in',1.0)]),
}
def job(k):
    b,par,pp,mem,Qc,Gc,Lc=JOBS[k];x,rms,mx,pen=fit_link(b,par,pp,mem,Qc,Gc,Lc,n=40)
    np.save('cf2_%s.npy'%k,x);return '%-12s rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(k,rms,mx,pen,*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,sys.argv[1:]): print(r,flush=True)
