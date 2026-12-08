import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
for mem in sys.argv[1:]:
    x,rms,mx,pen=cfit('head','torso',[-12.9,24.5],mem,n=50,qmax=75,xmax=55,ymax=30)
    print('head link to %s: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(mem,rms,mx,x[0],x[1],x[2],x[3],x[4],np.round(pen,2)),flush=True)
    np.save('head_%s.npy'%mem,x)
