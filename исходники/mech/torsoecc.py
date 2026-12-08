import sys;sys.path.insert(0,'/home/claude/mech');from eccfit import *
q=np.load('k1b_20.npy');Pw=world('torso',q[:2]);D['SHOE']=np.c_[Pw,np.zeros(N)]
for k,fixO in ((1,None),(1,(0.,-20.)),(2,None)):
    x,rms,mx,pen=cfit_ecc('torso','SHOE',[0,0],k,n=60,qmax=50,O_box=((-40,40),(-44,10)),fixO=fixO)
    if fixO is not None: x=np.r_[x[:2],fixO,x[2:]]
    print('torso rod from %dx ecc %s: rms %.2f° max %.2f° | B(%.1f,%.1f) O(%.1f,%.1f) e %.1f ph %.0f L %.1f pen %s'%(k,fixO,rms,mx,x[0],x[1],x[2],x[3],x[4],np.degrees(x[5])%360,x[6],np.round(pen,2)),flush=True)
    np.save('torsoecc_%d_%s.npy'%(k,'fix' if fixO else 'free'),x)
