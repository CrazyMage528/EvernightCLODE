import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from slotfit import fitslot
q=np.load('k1b_20.npy');Pw=world('torso',q[:2]);D['SHOE']=np.c_[Pw,np.zeros(N)];D['braidR']=D['braidRm']
from joints import pin
jobs=[('torso','SHOE',[0,0],'world'),('torso','SHOE',[0,0],'HS'),('braidL','head',list(pin('head','braidL')[0]),'SHOE'),('braidR','head',list(pin('head','braidRm')[0]),'SHOE'),
      ('armL','torso',[-2.4,17.3],'fistR'),('armR','torso',[-9.3,15.6],'fistL'),('armL','torso',[-2.4,17.3],'braidL')]
for body,parent,pp,mem in jobs:
    x,rms,mx,pen=cfit(body,parent,pp,mem,n=40,qmax=45,lmin=8,ymax=0 if mem=='world' else 28)
    print('%s on %s, link to %s: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,parent,mem,rms,mx,*x[:5],np.round(pen,2)),flush=True)
