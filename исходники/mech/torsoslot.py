import sys;sys.path.insert(0,'/home/claude/mech');from load import *
from scipy.optimize import least_squares
q=np.load('k1b_20.npy');Pb=q[:2];Pw=world('torso',Pb);A=D['torso'][:,2]
print('Pb',Pb,'P world range x %.1f..%.1f y %.1f..%.1f'%(Pw[:,0].min(),Pw[:,0].max(),Pw[:,1].min(),Pw[:,1].max()))
def ang(p,f):
    Ox,Oy,e,ph,beta,d,s=p
    C=np.c_[Ox+e*np.cos(f*t+ph),Oy+e*np.sin(f*t+ph)];v=C-Pw;nv=np.linalg.norm(v,axis=1);psi=np.degrees(np.arctan2(v[:,1],v[:,0]))
    r=np.clip(d/nv,-0.999,0.999);return psi-beta+s*np.degrees(np.arccos(r)),nv,np.abs(d/nv)
rng=np.random.default_rng(1)
for f in (0,1,2):
  for s in (1,-1):
    best=None
    for k in range(300):
        p0=[rng.uniform(-45,45),rng.uniform(-44,40),rng.uniform(1,12),rng.uniform(0,6.3),rng.uniform(-180,180),rng.uniform(-20,20)]
        def res(p):
            pp=list(p)+[s]
            if f==0: pp[2]=0
            a,nv,rr=ang(pp,f);e=(a-A+180)%360-180
            return np.r_[e,5*np.maximum(0,rr-0.9),2*np.maximum(0,12-nv),max(0,-44-(p[1]-abs(p[2]))),max(0,abs(p[0])-45)]
        r=least_squares(res,p0,max_nfev=400,bounds=([-45,-44,0.5,-20,-400,-60],[45,40,14,20,400,60]))
        if best is None or r.cost<best.cost: best=r
    pp=list(best.x)+[s];a,nv,rr=ang(pp,f);e=(a-A+180)%360-180
    print('f%d s%+d: rms %.2f° max %.2f° | O(%.1f,%.1f) e %.1f ph %.0f beta %.0f d %.1f  |v| %.1f..%.1f maxratio %.2f'%(f,s,np.sqrt((e**2).mean()),np.abs(e).max(),best.x[0],best.x[1],best.x[2],np.degrees(best.x[3])%360,best.x[4],best.x[5],nv.min(),nv.max(),rr.max()),flush=True)
    np.save('tslot_f%d_s%d.npy'%(f,s),np.array(pp))
