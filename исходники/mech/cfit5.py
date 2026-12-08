import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from slotfit import fitslot
jobs={'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'head':('torso',[-12.9,24.5])}
for spec in sys.argv[1:]:
    body,mem,kind=spec.split(':');parent,pp=jobs[body]
    if kind=='link':
        x,rms,mx,pen=cfit(body,parent,pp,mem,n=40,qmax=40,xmax=40,ymax=75,lmin=6);s='Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%tuple(x[:5])
    else:
        x,rms,mx,pen=fitslot(body,parent,pp,mem,1 if kind=='hslot' else 0,n=30);s='Q(%.1f,%.1f) c %.1f'%tuple(x[:3])
    print('%s %s %s: rms %.2f max %.2f | %s pen %s'%(body,kind,mem,rms,mx,s,np.round(pen,2)),flush=True)
