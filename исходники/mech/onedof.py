import sys;sys.path.insert(0,'/home/claude/mech');from bodies import *
from scipy.optimize import least_squares
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def wpt(Dm,p):  # Dm: (N,3) motion (x,y,deg)
    return np.array([Dm[i,:2]+rot(np.radians(Dm[i,2]))@p for i in range(N)])
def solve_angle(PIV,Qb,G,L,tgt_deg):
    # PIV (N,2) pivot world; body angle th: Q = PIV + R(th) Qb ; |Q - G| = L
    r=np.linalg.norm(Qb);out=[];ok=True;tmin=1
    for i in range(N):
        d=np.linalg.norm(G[i]-PIV[i])
        if d>r+L-1e-9 or d<abs(r-L)+1e-9: return None,0
        a=(r**2-L**2+d**2)/(2*d);h=np.sqrt(max(r*r-a*a,0));e=(G[i]-PIV[i])/d;n=np.array([-e[1],e[0]])
        c=[PIV[i]+a*e+h*n,PIV[i]+a*e-h*n]
        ths=[np.degrees(np.arctan2(*(cc-PIV[i])[::-1])-np.arctan2(Qb[1],Qb[0])) for cc in c]
        th=min(ths,key=lambda z:abs((z-tgt_deg[i]+180)%360-180));out.append(th)
        # transmission: sin of angle between radius and link
        Q=PIV[i]+rot(np.radians(th))@Qb;u=(Q-PIV[i])/r;v=(G[i]-Q)/L;tmin=min(tmin,abs(u[0]*v[1]-u[1]*v[0]))
    return np.array(out),tmin
def fit(body,parent,pivot_parent,member,n=40,seed=0,lowy=28,box=60):
    PIV=wpt(D[parent],np.asarray(pivot_parent,float));T=D[body][:,2]
    # body frame: pivot at body-frame point Pb (pin found earlier); body pose origin = PIV - R(th) Pb
    Pb=pin_body(body,parent,pivot_parent)
    Mm=D[member];rng=np.random.default_rng(seed);best=None
    def res(q):
        Qb=q[:2]-Pb;Gm=q[2:4];L=q[4]
        G=wpt(Mm,Gm);th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+3,20.)
        e=(th-T+180)%360-180
        pen=[3*max(0,0.35-tm),0.3*max(0,np.linalg.norm(Qb)-box)+0.3*max(0,6-np.linalg.norm(Qb)),(0.3*max(0,G[:,1].max()-lowy) if member in('world','HS','VS') else 0)+0.3*max(0,np.abs(Gm).max()-90)]
        return np.r_[e,pen]
    for k in range(n):
        q0=[*(Pb+rng.uniform(-30,30,2)),*rng.uniform(-50,30,2),rng.uniform(10,60)]
        r=least_squares(res,q0,max_nfev=600)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
_PB={}
def pin_body(body,parent,pp):
    from joints import pin
    p,c,err,_=pin(parent,body);return c  # point in body frame
