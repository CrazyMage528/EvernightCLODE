import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from fitgeom import circ
import eccfit, gearfit
import multiprocessing as mp
Pb2=np.array([-3.95,-34.27]);P=world('torso',Pb2);C,r,rms=circ(P);psi=np.degrees(np.unwrap(np.arctan2(P[:,1]-C[1],P[:,0]-C[0])))
D['R1']=np.c_[np.tile(C,(N,1)),psi];D['braidR']=D['braidRm']
for m in (eccfit,gearfit): m.D['R1']=D['R1']
gearfit.PAR['head']=('torso',[-12.9,24.5]);gearfit.PAR['braidR']=('head',[13.9,-18.1])
def job(a):
    kind,body,mem=a
    if kind=='link':
        par={'head':('torso',[-12.9,24.5]),'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1])}[body]
        x,rms,mx,pen=cfit(body,par[0],par[1],mem,n=40,qmax=50,lmin=8,ymax=40)
        return '%s->%s rms %.2f max %.2f pen %s | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(body,mem,rms,mx,np.round(pen,2),*x)
    if kind=='ecc':
        O=(15.,-57.) if mem=='GR' else (-15.,-57.);dr=-1 if mem=='GR' else 1
        x,rms,mx,pen=gearfit.fitfix(body,O,1,dr,n=30,emax=11.5,qmax=60)
        return '%s ecc %s rms %.2f max %.2f pen %s | Q(%.1f,%.1f) e %.1f ph %.2f L %.1f'%(body,mem,rms,mx,np.round(pen,2),*x)
if __name__=='__main__':
    print('R1 center',C.round(2),'r',round(r,2),'circle rms',round(rms,2),'psi',psi.min().round(1),psi.max().round(1))
    jobs=[('link','head','R1'),('link','head','world'),('link','braidL','R1'),('link','braidL','torso'),('link','braidL','armL'),('link','braidL','armR'),('link','braidR','R1'),('link','braidR','torso'),('link','braidR','armL'),('link','braidR','armR'),('ecc','head','GL'),('ecc','head','GR')]
    with mp.Pool(2) as p:
        for s in p.imap(job,jobs): print(s,flush=True)
