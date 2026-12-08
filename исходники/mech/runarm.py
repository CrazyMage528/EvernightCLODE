import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
jobs=[('armL','torso',[-2.4,17.3]),('armR','torso',[-9.3,15.6])]
for body,parent,pp in jobs:
    for mem in sys.argv[1:]:
        x,rms,mx,pen=fit(body,parent,pp,mem,n=30)
        print('%s pinned on %s, link to %s: angle rms %.2f max %.2f | Qbody(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,parent,mem,rms,mx,x[0],x[1],x[2],x[3],x[4],np.round(pen,2)),flush=True)
