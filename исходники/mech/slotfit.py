import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
def solve_slot(PIV,Qb,targ,axis,tgt_deg):
    # Q = PIV + R(th) Qb ; Q[axis] = targ(t) -> r*cos/sin(th+beta) = targ - PIV[axis]
    r=np.linalg.norm(Qb);beta=np.arctan2(Qb[1],Qb[0]);out=[];tmin=1
    for i in range(N):
        v=(targ[i]-PIV[i,axis])/r
        if abs(v)>0.999: return None,0
        if axis==1: base=np.arcsin(v);c=[base,np.pi-base]   # sin(th+beta)=v
        else: base=np.arccos(v);c=[base,-base]               # cos(th+beta)=v
        ths=[np.degrees(cc-beta) for cc in c];th=min(ths,key=lambda z:abs((z-tgt_deg[i]+180)%360-180));out.append(th)
        tmin=min(tmin,np.sqrt(1-v*v))
    return np.array(out),tmin
def fitslot(body,parent,pp,member,axis,n=30,seed=0):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp);Mm=D[member][:,axis]
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qb=q[:2]-Pb;c=q[2];th,tm=solve_slot(PIV,Qb,Mm+c,axis,T)
        if th is None: return np.full(N+2,20.)
        e=(th-T+180)%360-180;return np.r_[e,3*max(0,0.3-tm),0.3*max(0,np.linalg.norm(Qb)-50)+0.3*max(0,6-np.linalg.norm(Qb))]
    for k in range(n):
        q0=[*(Pb+rng.uniform(-30,30,2)),rng.uniform(-40,40)]
        r=least_squares(res,q0,max_nfev=500)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
if __name__=='__main__':
    for body,parent,pp in [('armL','torso',[-2.4,17.3]),('armR','torso',[-9.3,15.6])]:
        for mem in ('world','HS','VS'):
            for axis in (0,1):
                x,rms,mx,pen=fitslot(body,parent,pp,mem,axis)
                print('%s: %s-slot on %s: rms %.2f max %.2f Qbody(%.1f,%.1f) c %.1f pen %s'%(body,'vert' if axis==0 else 'horiz',mem,rms,mx,x[0],x[1],x[2],np.round(pen,2)),flush=True)
