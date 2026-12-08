import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
for spec in sys.argv[1:]:
    body,mem,ymax=spec.split(':');ymax=float(ymax)
    jobs={'head':('torso',[-12.9,24.5]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6])}
    parent,pp=jobs[body]
    x,rms,mx,pen=cfit(body,parent,pp,mem,n=50,qmax=45,xmax=40,ymax=ymax,lmin=8)
    print('%s link to %s (ymax %.0f): rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,mem,ymax,rms,mx,x[0],x[1],x[2],x[3],x[4],np.round(pen,2)),flush=True)
    np.save('c4_%s_%s.npy'%(body,mem),x)
