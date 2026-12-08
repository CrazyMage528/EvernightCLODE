import sys;sys.path.insert(0,'/home/claude/mech');from load import *
from scipy.optimize import least_squares
q=np.load('k1b_20.npy');Pb=q[:2];Pw=world('torso',Pb);A=D['torso'][:,2]
print('torso angle harm',[(round(a,2),round(p)) for a,p in harm(A)])
print('P x harm',[(round(a,2),round(p)) for a,p in harm(Pw[:,0])],' y',[(round(a,2),round(p)) for a,p in harm(Pw[:,1])])
# model: torso point B (body frame, rel to Pb) constrained to world line moving with 1x slider: n(gam)·(P+R(a)B) = c + amp*cos(t+ph)
def ang(p,s):
    bx,by,gam,c,amp,ph=p;n=np.array([np.cos(gam),np.sin(gam)])
    rhs=c+amp*np.cos(t+ph)-Pw@n;rb=np.hypot(bx,by);thB=np.arctan2(by,bx)
    r=rhs/rb;out=np.degrees(gam-thB+s*np.arccos(np.clip(r,-.999,.999)));return out,np.abs(r)
rng=np.random.default_rng(2)
for mode in ('world','slider'):
  for s in (1,-1):
    best=None
    for k in range(400):
        p0=[rng.uniform(-40,40),rng.uniform(-40,40),rng.uniform(-np.pi,np.pi),rng.uniform(-30,30),rng.uniform(1,12) if mode=='slider' else 0,rng.uniform(-3,3)]
        def res(p):
            if mode=='world': p=np.r_[p[:4],0,0]
            a,r=ang(p,s);e=(a-A+180)%360-180;B=world('torso',Pb+p[:2])
            return np.r_[e,5*np.maximum(0,r-0.85),2*max(0,12-np.hypot(p[0],p[1])),np.maximum(0,-44-B[:,1]).max()]
        lo=[-45,-45,-7,-80,0,-7];hi=[45,45,7,80,15,7]
        if mode=='world': p0=p0[:4];lo=lo[:4];hi=hi[:4]
        r=least_squares(res,p0,max_nfev=300,bounds=(lo,hi))
        if best is None or r.cost<best.cost: best=r
    p=best.x if mode=='slider' else np.r_[best.x,0,0];a,rr=ang(p,s);e=(a-A+180)%360-180;B=world('torso',Pb+p[:2])
    print('%s s%+d: rms %.2f° max %.2f° | B(%.1f,%.1f) gam %.0f c %.1f amp %.1f ph %.0f | ratio max %.2f, |B| %.1f, B world y %.1f..%.1f x %.1f..%.1f'%(mode,s,np.sqrt((e**2).mean()),np.abs(e).max(),p[0],p[1],np.degrees(p[2]),p[3],p[4],np.degrees(p[5])%360,rr.max(),np.hypot(p[0],p[1]),B[:,1].min(),B[:,1].max(),B[:,0].min(),B[:,0].max()),flush=True)
    np.save('tB_%s_%d.npy'%(mode,s),np.r_[p,s])
