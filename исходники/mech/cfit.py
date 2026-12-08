import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
def cfit(body,parent,pp,member,n=40,seed=0,qmax=30,ymax=28,xmax=45,lmin=8):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp);Mm=D[member]
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qb=q[:2]-Pb;Gm=q[2:4];L=q[4];G=wpt(Mm,Gm);th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+5,20.)
        e=(th-T+180)%360-180;nq=np.linalg.norm(Qb)
        pen=[5*max(0,0.4-tm),max(0,nq-qmax),max(0,7-nq),max(0,lmin-L)]
        if member in('world','HS','VS'): pen.append(max(0,G[:,1].max()-ymax)+max(0,np.abs(G[:,0]).max()-xmax))
        else: pen.append(0)
        return np.r_[e,pen]
    for k in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2)),rng.uniform(-40,40),rng.uniform(-50,ymax),rng.uniform(10,60)]
        r=least_squares(res,q0,max_nfev=600)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
if __name__=='__main__':
    jobs={'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0])}
    for spec in sys.argv[1:]:
        body,mem=spec.split(':');parent,pp=jobs[body]
        x,rms,mx,pen=cfit(body,parent,pp,mem)
        print('%s on %s, link to %s: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,parent,mem,rms,mx,x[0],x[1],x[2],x[3],x[4],np.round(pen,2)),flush=True)
