import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
import multiprocessing as mp
D['braidR']=D['braidRm']
AMAX=float(sys.argv[1]);YMAX=float(sys.argv[2])
PAR={'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1])}
PRE={}
for b,(par,pp) in PAR.items(): PRE[b]=(wpt(D[par],np.asarray(pp,float)),D[b][:,2],pin_body(b,par,pp))
def sim(q,axis):
    a,ph=q[:2];s=a*np.cos(t+ph);out={};tms=[]
    for j,b in enumerate(('braidL','braidR')):
        Qx,Qy,c,yg,L=q[2+5*j:7+5*j];PIV,T,Pb=PRE[b];Qb=np.array([Qx,Qy])-Pb
        G=np.c_[s+c,np.full(N,yg)] if axis==0 else np.c_[np.full(N,c),s+yg]
        th,tm=solve_angle(PIV,Qb,G,L,T);out[b]=th;tms.append(tm)
    return out,tms
def run(axis,seed,n=30,tmin=0.45):
    rng=np.random.default_rng(seed);best=None
    def res(q):
        out,tms=sim(q,axis);r=[]
        for b in ('braidL','braidR'):
            if out[b] is None: r.append(np.full(N,20.))
            else: r.append((out[b]-PRE[b][1]+180)%360-180)
        return np.r_[np.concatenate(r),[8*max(0,tmin-x) for x in tms]]
    lo=[1.5,-10];hi=[AMAX,10]
    for b in ('braidL','braidR'):
        Pb=PRE[b][2];lo+=[Pb[0]-45,Pb[1]-45,-60,-40 if axis==0 else -60,8];hi+=[Pb[0]+45,Pb[1]+45,60,YMAX if axis==0 else 60,120]
    for j in range(n):
        q0=[rng.uniform(3,12),rng.uniform(-3,3)]
        for b in ('braidL','braidR'):
            Pb=PRE[b][2];q0+=[*(Pb+rng.uniform(-40,40,2)),rng.uniform(-50,50),rng.uniform(-30,25),rng.uniform(15,80)]
        try: r=least_squares(res,q0,max_nfev=500,bounds=(lo,hi))
        except Exception as ex: continue
        if best is None or r.cost<best.cost: best=r
    return best
def job(a):
    axis,seed=a;b=run(axis,seed);out,tms=sim(b.x,axis);s=''
    for k in ('braidL','braidR'):
        e=(out[k]-PRE[k][1]+180)%360-180 if out[k] is not None else np.full(N,99.);s+=' %s %.2f/%.2f'%(k,np.sqrt((e**2).mean()),np.abs(e).max())
    np.save('bs_%d_%d.npy'%(axis,seed),b.x)
    return 'axis %d seed %d:%s tm %s | %s'%(axis,seed,s,np.round(tms,2),np.round(b.x,1))
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[(0,1),(0,3)]): print(r,flush=True)
