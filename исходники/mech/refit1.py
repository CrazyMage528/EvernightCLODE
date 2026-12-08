import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
import multiprocessing as mp
k2=np.load('k2_15.npy');x0,A1,f1,y0,A2,f2=k2[2:8];D['CAR']=np.c_[x0+A1*np.cos(t+f1),y0+A2*np.cos(2*t+f2),np.zeros(N)]
JOB={'head':('torso',[-12.9,24.5],'CAR'),'legR':('world',[12,-34.5],'torso'),'legL':('world',[-12,-34.5],'torso')}
def job(b):
    par,pp,mem=JOB[b];x,rms,mx,pen=cfit(b,par,pp,mem,n=40,qmax=45,lmin=8);np.save('rf_%s.npy'%b,x)
    return '%s->%s rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(b,mem,rms,mx,*x[:5],np.round(pen,2))
with mp.Pool(2) as p:
    for r in p.imap(job,['head','legR','legL']): print(r,flush=True)
