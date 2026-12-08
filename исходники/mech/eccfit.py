import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
def cfit_ecc(body,parent,pp,k,n=40,seed=0,qmax=45,O_box=((-30,30),(-70,10)),emax=15,fixO=None):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp)
    rng=np.random.default_rng(seed);best=None
    def res(q):
        if fixO is None: Qx,Qy,ox,oy,e,ph,L=q
        else: Qx,Qy,e,ph,L=q;ox,oy=fixO
        Qb=np.array([Qx,Qy])-Pb;G=np.c_[ox+e*np.cos(k*t+ph),oy+e*np.sin(k*t+ph)]
        th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+4,20.)
        err=(th-T+180)%360-180;nq=np.linalg.norm(Qb)
        pen=[5*max(0,0.35-tm),max(0,nq-qmax)+max(0,7-nq),max(0,e-emax)+max(0,1.5-e),0]
        if fixO is None: pen[3]=max(0,O_box[0][0]-ox)+max(0,ox-O_box[0][1])+max(0,O_box[1][0]-oy)+max(0,oy-O_box[1][1])
        return np.r_[err,pen]
    for j in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2))]
        if fixO is None: q0+=[rng.uniform(*O_box[0]),rng.uniform(*O_box[1])]
        q0+=[rng.uniform(2,emax),rng.uniform(0,6.28),rng.uniform(15,90)]
        r=least_squares(res,q0,max_nfev=500)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
JOBS={'head':('torso',[-12.9,24.5]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0]),'braidL':('head',[-13.9,-11.5]),'legL':('world',[-12,-34.5])}
if __name__=='__main__':
    for spec in sys.argv[1:]:
        body,k=spec.split(':');k=int(k);parent,pp=JOBS[body]
        x,rms,mx,pen=cfit_ecc(body,parent,pp,k)
        print('%s rod from %dx eccentric: rms %.2f max %.2f | Q(%.1f,%.1f) O(%.1f,%.1f) e %.1f ph %.0f L %.1f pen %s'%(body,k,rms,mx,x[0],x[1],x[2],x[3],x[4],np.degrees(x[5])%360,x[6],np.round(pen,2)),flush=True)
        np.save('ecc_%s_%d.npy'%(body,k),x)
