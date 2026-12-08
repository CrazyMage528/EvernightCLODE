import sys,json;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
import os;os.environ['VARIANT']='E'
import v3sim
Qj=json.load(open('v3q_c9.json'));q=np.array([Qj.get(k,v3sim.P0[k]) for k in v3sim.KEYS]);out,ex=v3sim.simulate(q);PP=ex['P']
D['torsoM']=out['torso']
import multiprocessing as mp
def dseg(Pq,A,B):
    ab=B-A;tt=np.clip(((Pq-A)*ab).sum(1)/np.maximum((ab*ab).sum(1),1e-9),0,1);return np.linalg.norm(Pq-(A+ab*tt[:,None]),axis=1)
def fit(b,seed):
    pv=np.array([-12.,-34.5]) if b=='legL' else np.array([12.,-34.5]);PIV=np.tile(pv,(N,1));T=D[b][:,2];Pb=pin_body(b,'world',list(pv))
    rng=np.random.default_rng(seed);best=None
    def res(x):
        Qb=x[:2]-Pb;G=wpt(D['torsoM'],x[2:4]);th,tm=solve_angle(PIV,Qb,G,x[4],T)
        if th is None: return np.full(N+4*N+3,20.)
        Qw=np.array([PIV[i]+rot(np.radians(th[i]))@Qb for i in range(N)])
        cl=np.r_[np.maximum(0,9-dseg(PP,Qw,G)),np.maximum(0,9-dseg(PP,PIV,Qw))]
        cov=np.r_[pen_traj(Qw,[('ALL','in',3.0)]),pen_traj(G,[('TFRONT','in',3.0)])]
        return np.r_[(th-T+180)%360-180,3*cl,3*cov,8*max(0,0.45-tm),max(0,8-x[4]),0]
    for k in range(40):
        x0=[*(Pb+rng.uniform(-40,40,2)),*rng.uniform(-40,40,2),rng.uniform(10,60)]
        try: r=least_squares(res,x0,max_nfev=300)
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];return best.x,np.sqrt((e**2).mean()),np.abs(e).max(),np.abs(best.fun[N:]).sum()
def job(a):
    b,s=a;x,rms,mx,pen=fit(b,s);np.save('leg_%s_%d.npy'%(b,s),x);return '%s s%d rms %.2f max %.2f pen %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f'%(b,s,rms,mx,pen,*x)
if __name__=='__main__':
    with mp.Pool(2) as p:
        for r in p.imap(job,[('legL',1),('legR',1),('legL',2),('legR',2)]): print(r,flush=True)
