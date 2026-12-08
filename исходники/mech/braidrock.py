import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
import multiprocessing as mp
D['braidR']=D['braidRm']
PAR={'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1])}
PRE={b:(wpt(D[par],np.asarray(pp,float)),D[b][:,2],pin_body(b,par,pp)) for b,(par,pp) in PAR.items()}
def sim(q):
    wx,wy,A,ph=q[:4];psi=A*np.cos(t+ph);out={};tms=[]
    for j,b in enumerate(('braidL','braidR')):
        Qx,Qy,gx,gy,L=q[4+5*j:9+5*j];PIV,T,Pb=PRE[b];Qb=np.array([Qx,Qy])-Pb
        G=np.array([[wx,wy]+R(np.degrees(p))@np.array([gx,gy]) for p in psi])
        th,tm=solve_angle(PIV,Qb,G,L,T);out[b]=th;tms.append(tm)
    return out,tms,psi
def run(seed,n=25,tmin=0.45,wyb=(10,45)):
    rng=np.random.default_rng(seed);best=None
    def res(q):
        out,tms,psi=sim(q);r=[]
        for b in ('braidL','braidR'): r.append(np.full(N,20.) if out[b] is None else (out[b]-PRE[b][1]+180)%360-180)
        return np.r_[np.concatenate(r),[8*max(0,tmin-x) for x in tms]]
    lo=[-5,wyb[0],0.05,-10];hi=[5,wyb[1],0.6,10]
    for b in ('braidL','braidR'):
        Pb=PRE[b][2];lo+=[Pb[0]-50,Pb[1]-50,-60,-60,8];hi+=[Pb[0]+50,Pb[1]+50,60,60,120]
    for j in range(n):
        q0=[0,rng.uniform(*wyb),rng.uniform(0.1,0.4),rng.uniform(-3,3)]
        for b in ('braidL','braidR'):
            Pb=PRE[b][2];q0+=[*(Pb+rng.uniform(-40,40,2)),rng.uniform(-50,50),rng.uniform(-50,50),rng.uniform(15,80)]
        try: r=least_squares(res,q0,max_nfev=400,bounds=(lo,hi))
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    return best
def job(seed):
    b=run(seed);out,tms,psi=sim(b.x);s=''
    for k in ('braidL','braidR'):
        e=(out[k]-PRE[k][1]+180)%360-180 if out[k] is not None else np.full(N,99.);s+=' %s %.2f/%.2f'%(k,np.sqrt((e**2).mean()),np.abs(e).max())
    np.save('br_%d.npy'%seed,b.x);return 'seed %d:%s tm %s | rocker W(%.1f,%.1f) A %.1f° ph %.0f | %s'%(seed,s,np.round(tms,2),b.x[0],b.x[1],np.degrees(b.x[2]),np.degrees(b.x[3])%360,np.round(b.x[4:],1))
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[1,2]): print(r,flush=True)
