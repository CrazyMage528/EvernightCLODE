import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from fitgeom import circ
import eccfit
Pb2=np.array([-3.95,-34.27]);P=world('torso',Pb2);C,r,rms=circ(P);psi=np.degrees(np.unwrap(np.arctan2(P[:,1]-C[1],P[:,0]-C[0])))
D['RK']=np.c_[P,psi];D['RKc']=np.c_[np.tile(C,(N,1)),psi]
np.save('rk_geom.npy',np.r_[Pb2,C,r])
import multiprocessing as mp
def job(j):
    if j=='w':
        x,rms,mx,pen=cfit('torso','RK',[0,0],'world',n=40,qmax=60,lmin=8,ymax=60);return 'torso link world: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2))
    if j=='e':
        x,rms,mx,pen=eccfit.cfit_ecc('torso','RK',[0,0],1,n=40,qmax=60,O_box=((-45,45),(-44,15)),emax=14);return 'torso ecc 1x: rms %.2f max %.2f | Q(%.1f,%.1f) O(%.1f,%.1f) e %.1f ph %.0f L %.1f pen %s'%(rms,mx,x[0],x[1],x[2],x[3],x[4],np.degrees(x[5])%360,x[6],np.round(pen,2))
    if j=='h':
        x,rms,mx,pen=cfit('head','torso',[-12.9,24.5],'RKc',n=40,qmax=50,lmin=8);return 'head link to rocker: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2))
    if j=='h2':
        x,rms,mx,pen=cfit('head','torso',[-12.9,24.5],'world',n=40,qmax=50,lmin=8,ymax=80);return 'head link to world: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(rms,mx,*x[:5],np.round(pen,2))
eccfit.D['RK']=D['RK']
print('rocker C',C.round(2),'r',round(r,2),'psi',psi.min().round(1),psi.max().round(1))
with mp.Pool(2) as p:
    for s in p.imap(job,['w','e','h','h2']): print(s,flush=True)
