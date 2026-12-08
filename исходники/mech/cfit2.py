import sys,json;sys.path.insert(0,'/home/claude/mech');from onedof import *
from cover import lookup
Z=np.load('sdf.npz');SD={k:Z[k] for k in Z.files}
def pen_traj(Pw,cons):
    out=[]
    for fld,mode,m in cons:
        F=SD[fld];sd=np.array([lookup(F,i,Pw[i])[0] for i in range(N)])
        out.append(np.maximum(0,sd+m) if mode=='in' else np.maximum(0,m-sd))
    return np.concatenate(out) if out else np.zeros(0)
def fit_link(body,parent,pp,member,Qc,Gc,Lc,n=30,seed=0,qbox=50,gbox=60,lmin=8,tmin=0.45,W=3.0,Gfix=None,x0s=None):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp);Mm=D[member]
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qb=q[:2]-Pb;Gm=q[2:4];L=q[4];G=wpt(Mm,Gm);th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+4+N*(len(Qc)+len(Gc)+3*len(Lc)),20.)
        e=(th-T+180)%360-180
        Qw=np.array([PIV[i]+rot(np.radians(th[i]))@Qb for i in range(N)])
        pl=[pen_traj(Qw,Qc),pen_traj(G,Gc)]
        for s in (0.25,0.5,0.75): pl.append(pen_traj(Qw+(G-Qw)*s,Lc))
        return np.r_[e,W*np.concatenate(pl),5*max(0,tmin-tm),max(0,lmin-L),max(0,np.linalg.norm(Qb)-qbox),max(0,7-np.linalg.norm(Qb))]
    starts=x0s if x0s is not None else [[*(Pb+rng.uniform(-qbox,qbox,2)*0.7),*rng.uniform(-gbox,gbox,2)*0.7,rng.uniform(10,60)] for _ in range(n)]
    for q0 in starts:
        try: r=least_squares(res,q0,max_nfev=300)
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    f=best.fun;e=f[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),np.abs(f[N:]).sum()
