import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
import multiprocessing as mp
q=np.load('k1b_20.npy');Pw=world('torso',q[:2]);D['SHOE']=np.c_[Pw,np.zeros(N)];D['braidR']=D['braidRm']
PAR={'torso':('SHOE',[0,0]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0]),
     'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1]),'legL':('world',[-12,-34.5]),'head':('torso',[-12.9,24.5])}
def fitfix(body,O,k,dr,n=30,seed=0,qmax=50,emax=13,tmin=0.45):
    parent,pp=PAR[body];PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp)
    rng=np.random.default_rng(seed);best=None
    def res(q):
        Qx,Qy,e,ph,L=q;Qb=np.array([Qx,Qy])-Pb;G=np.c_[O[0]+e*np.cos(k*t+ph),O[1]+dr*e*np.sin(k*t+ph)]
        th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+2,20.)
        Qw=PIV+np.array([rot(np.radians(a))@Qb for a in th])
        return np.r_[(th-T+180)%360-180,8*max(0,tmin-tm),max(0,-40-Qw[:,1].min())]
    lo=[Pb[0]-qmax,Pb[1]-qmax,1.5,-10,8];hi=[Pb[0]+qmax,Pb[1]+qmax,emax,10,150]
    for j in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2)*0.9),rng.uniform(2,emax),rng.uniform(-3,3),rng.uniform(15,100)]
        try: r=least_squares(res,q0,max_nfev=300,bounds=(lo,hi))
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
def job(a):
    body,side,yg=a;O=(27.*side,yg);x,rms,mx,pen=fitfix(body,O,1,1)
    np.save('gf_%s_%d_%d.npy'%(body,side,yg),x)
    return '%-7s O(%3.0f,%3.0f): rms %5.2f max %5.2f pen %s | Q(%.1f,%.1f) e %.1f ph %.0f L %.1f'%(body,O[0],O[1],rms,mx,np.round(pen,2),x[0],x[1],x[2],np.degrees(x[3])%360,x[4])
if __name__=='__main__':
    yg=float(sys.argv[1]);bodies=sys.argv[2:]
    jobs=[(b,s,yg) for b in bodies for s in (-1,1)]
    with mp.Pool(2) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
