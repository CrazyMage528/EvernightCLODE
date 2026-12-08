import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
import multiprocessing as mp
D['braidR']=D['braidRm']
PAR={'legL':('world',[-12,-34.5]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0]),
     'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1])}
def fitecc(body,k,dr,n=40,seed=0,qmax=45,box=((-45,45),(-40,15)),emax=12,tmin=0.45):
    parent,pp=PAR[body];PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp)
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qx,Qy,ox,oy,e,ph,L=q;Qb=np.array([Qx,Qy])-Pb;G=np.c_[ox+e*np.cos(k*t+ph),oy+dr*e*np.sin(k*t+ph)]
        th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+1,20.)
        return np.r_[(th-T+180)%360-180,8*max(0,tmin-tm)]
    lo=[Pb[0]-qmax,Pb[1]-qmax,box[0][0],box[1][0],1.5,-10,8];hi=[Pb[0]+qmax,Pb[1]+qmax,box[0][1],box[1][1],emax,10,150]
    for j in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2)*0.9),rng.uniform(*box[0]),rng.uniform(*box[1]),rng.uniform(2,emax),rng.uniform(-3,3),rng.uniform(20,110)]
        try: r=least_squares(res,q0,max_nfev=400,bounds=(lo,hi))
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    x=best.x;Qb=x[:2]-Pb;G=np.c_[x[2]+x[4]*np.cos(k*t+x[5]),x[3]+dr*x[4]*np.sin(k*t+x[5])];th,tm=solve_angle(PIV,Qb,G,x[6],T)
    e=(th-T+180)%360-180 if th is not None else np.full(N,99.)
    return x,np.sqrt((e**2).mean()),np.abs(e).max(),tm
def job(a):
    body,k,dr=a;x,rms,mx,tm=fitecc(body,k,dr)
    np.save('ed_%s_%d_%d.npy'%(body,k,dr),x)
    return '%-7s %dx dir%+d: rms %5.2f max %5.2f tm %.2f | Q(%.1f,%.1f) O(%.1f,%.1f) e %.1f ph %.0f L %.1f'%(body,k,dr,rms,mx,tm,x[0],x[1],x[2],x[3],x[4],np.degrees(x[5])%360,x[6])
if __name__=='__main__':
    jobs=[(b,1,d) for b in sys.argv[1:] for d in (1,-1)]
    with mp.Pool(2) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
