import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from slotfit import fitslot
from joints import pin
p,c,err,_=pin('head','braidRm');print('braidRm-head pin err %.2f head %s braid %s'%(err,p.round(1),c.round(1)))
D['braidR']=D['braidRm']
res=[]
x,rms,mx,pen=cfit('legL','world',[-12,-34.5],'HS',n=40,qmax=35,xmax=45,ymax=10);print('legL link HS: rms %.2f max %.2f Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2)),flush=True);np.save('legL_HS.npy',x)
x,rms,mx,pen=fitslot('legL','world',[-12,-34.5],'HS',0,n=30);print('legL pin in HS vertical slot: rms %.2f max %.2f Q(%.1f,%.1f) c %.1f pen %s'%(rms,mx,*x[:3],np.round(pen,2)),flush=True);np.save('legL_HSslot.npy',x)
x,rms,mx,pen=cfit('braidL','head',list(pin('head','braidL')[0]),'armL',n=40,qmax=35);print('braidL link armL: rms %.2f max %.2f Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2)),flush=True);np.save('braidL_armL.npy',x)
x,rms,mx,pen=cfit('braidR','head',list(p),'armR',n=40,qmax=35);print('braidR link armR: rms %.2f max %.2f Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2)),flush=True);np.save('braidR_armR.npy',x)
x,rms,mx,pen=cfit('braidR','head',list(p),'torso',n=40,qmax=35);print('braidR link torso: rms %.2f max %.2f Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2)),flush=True)
x,rms,mx,pen=cfit('braidL','head',list(pin('head','braidL')[0]),'torso',n=40,qmax=35);print('braidL link torso: rms %.2f max %.2f Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2)),flush=True)
