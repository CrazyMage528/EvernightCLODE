import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
from scipy.optimize import brentq
def solve_lineslot(PIV,Pb,Lb,beta,G,tgt):
    # body pinned at PIV (body point Pb); line in body frame through Lb dir beta must pass through G(t)
    out=[];tmin=1
    for i in range(N):
        def f(th):
            Rm=rot(np.radians(th));p=PIV[i]+Rm@(Lb-Pb);d=Rm@[np.cos(beta),np.sin(beta)];v=G[i]-p;return v[0]*d[1]-v[1]*d[0]
        th0=tgt[i];grid=np.arange(th0-40,th0+40.1,2);vals=[f(z) for z in grid];sol=None
        for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
            if fa*fb<=0:
                z=brentq(f,a,b)
                if sol is None or abs(z-th0)<abs(sol-th0): sol=z
        if sol is None: return None,0
        out.append(sol)
    return np.array(out),1
def fitls(body,parent,pp,member,n=30,seed=0,ymax=30,xmax=50):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp);Mm=D[member]
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Lb=q[:2];beta=q[2];Gm=q[3:5];G=wpt(Mm,Gm);th,_=solve_lineslot(PIV,Pb,Lb,beta,G,T)
        if th is None: return np.full(N+1,20.)
        e=(th-T+180)%360-180;pen=max(0,G[:,1].max()-ymax)+max(0,np.abs(G[:,0]).max()-xmax) if member in('world','HS','VS') else 0
        # lever: distance from pivot to G should be >= 10 for good transmission
        dmin=np.linalg.norm(G-PIV,axis=1).min();pen+=max(0,12-dmin)
        return np.r_[e,pen]
    for k in range(n):
        q0=[*(Pb+rng.uniform(-30,30,2)),rng.uniform(0,np.pi),rng.uniform(-40,40),rng.uniform(-50,ymax)]
        r=least_squares(res,q0,max_nfev=300)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
if __name__=='__main__':
    for mem in sys.argv[1:]:
        x,rms,mx,pen=fitls('head','torso',[-12.9,24.5],mem)
        print('head slot over %s pin: rms %.2f max %.2f | line pt(%.1f,%.1f) dir %.0f  G(%.1f,%.1f) pen %s'%(mem,rms,mx,x[0],x[1],np.degrees(x[2]),x[3],x[4],np.round(pen,2)),flush=True)
