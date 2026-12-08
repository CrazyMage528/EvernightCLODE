import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
def fit_free(body,parent,pp,k,axis,n=40,seed=0,qmax=45,ymax=75):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp)
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qx,Qy,a,ph,c,yg,L=q;Qb=np.array([Qx,Qy])-Pb;s=a*np.cos(k*t+ph)+c
        G=np.c_[s,np.full(N,yg)] if axis==0 else np.c_[np.full(N,yg),s]
        th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+3,20.)
        e=(th-T+180)%360-180;nq=np.linalg.norm(Qb)
        return np.r_[e,5*max(0,0.4-tm),max(0,nq-qmax)+max(0,8-nq),max(0,abs(a)-14)+max(0,(G[:,1].max()-ymax))+max(0,6-L)]
    for j in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2)),rng.uniform(2,12),rng.uniform(0,6.28),rng.uniform(-30,30),rng.uniform(-40,60),rng.uniform(10,50)]
        r=least_squares(res,q0,max_nfev=500)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
JOBS={'head':('torso',[-12.9,24.5]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6])}
if __name__=='__main__':
    for spec in sys.argv[1:]:
        body,k,axis=spec.split(':');parent,pp=JOBS[body]
        x,rms,mx,pen=fit_free(body,parent,pp,int(k),int(axis))
        print('%s link to free %s-slider %sx: rms %.2f max %.2f | Q(%.1f,%.1f) amp %.1f ph %.0f c %.1f at %.1f L %.1f pen %s'%(body,'horiz' if axis=='0' else 'vert',k,rms,mx,x[0],x[1],x[2],np.degrees(x[3])%360,x[4],x[5],x[6],np.round(pen,2)),flush=True)
        np.save('free_%s_%s_%s.npy'%(body,k,axis),x)
