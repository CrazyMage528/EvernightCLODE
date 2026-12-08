import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
import multiprocessing as mp
D['braidR']=D['braidRm']
def cfitT(body,parent,pp,member,n=40,seed=0,qmax=50,tmin=0.45):
    PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp);Mm=D[member];rng=np.random.default_rng(seed);best=None
    def res(q):
        Qb=q[:2]-Pb;G=wpt(Mm,q[2:4]);th,tm=solve_angle(PIV,Qb,G,q[4],T)
        if th is None: return np.full(N+3,20.)
        return np.r_[(th-T+180)%360-180,30*max(0,tmin-tm),max(0,np.linalg.norm(Qb)-qmax),max(0,8-q[4])]
    for k in range(n):
        q0=[*(Pb+rng.uniform(-qmax,qmax,2)*0.7),*rng.uniform(-50,50,2),rng.uniform(10,60)]
        r=least_squares(res,q0,max_nfev=400)
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),best.fun[N:]
def job(a):
    b,mem=a;pp={'braidL':[-13.9,-11.5],'braidR':[13.9,-18.1]}[b];x,rms,mx,pen=cfitT(b,'head',pp,mem);np.save('s3_%s_%s.npy'%(b,mem),x)
    return '%s->%s rms %.2f max %.2f pen %s | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(b,mem,rms,mx,np.round(pen,2),*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for s in p.imap(job,[('braidL','torso'),('braidR','torso'),('braidL','armL'),('braidR','armR')]): print(s,flush=True)
