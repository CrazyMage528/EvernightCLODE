import sys;sys.path.insert(0,'/home/claude/mech');from eccfit import *
O={1:(0.,-20.),2:(0.,7.)}
for spec in sys.argv[1:]:
    body,k=spec.split(':');k=int(k);parent,pp=JOBS[body]
    x,rms,mx,pen=cfit_ecc(body,parent,pp,k,n=25,fixO=O[k],qmax=50)
    print('%s rod from %dx ecc at %s: rms %.2f max %.2f | Q(%.1f,%.1f) e %.1f ph %.0f L %.1f pen %s'%(body,k,O[k],rms,mx,x[0],x[1],x[2],np.degrees(x[3])%360,x[4],np.round(pen,2)),flush=True)
    np.save('eccfix_%s_%d.npy'%(body,k),x)
