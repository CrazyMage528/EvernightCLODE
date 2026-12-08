import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
q=np.load('k1b_20.npy');Pw=world('torso',q[:2]);D['SHOE']=np.c_[Pw,np.zeros(N)]
for body,pp in (('head',[-12.9,24.5]),('armL',[-2.4,17.3]),('armR',[-9.3,15.6])):
    x,rms,mx,pen=cfit(body,'torso',pp,'SHOE',n=40,qmax=40,lmin=8)
    print('%s link to SHOE: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,rms,mx,*x[:5],np.round(pen,2)),flush=True)
