import sys,json;sys.path.insert(0,'/home/claude/mech');from onedof import *
import gearfit
Qj=json.load(open('v3q.json'));GLp=np.array([Qj['gx']-15,Qj['gy']]);GRp=np.array([Qj['gx']+15,Qj['gy']])
body,parent,pp='armL','torso',[-2.4,17.3]
PIV=wpt(D[parent],np.asarray(pp,float));T=D[body][:,2];Pb=pin_body(body,parent,pp)
for gname,O,dr in (('GL',GLp,1),('GR',GRp,-1)):
    rng=np.random.default_rng(0);best=None
    def res(q):
        Qx,Qy,e,ph,L=q;Qb=np.array([Qx,Qy])-Pb;G=np.c_[O[0]+e*np.cos(t+ph),O[1]+dr*e*np.sin(t+ph)];th,tm=solve_angle(PIV,Qb,G,L,T)
        if th is None: return np.full(N+3,20.)
        Qw=PIV+np.array([rot(np.radians(a))@Qb for a in th])
        return np.r_[(th-T+180)%360-180,8*max(0,0.45-tm),2*np.maximum(0,Qw[:,0]+12).max(),2*max(0,np.linalg.norm(Qb)-45)]
    for j in range(60):
        q0=[*(Pb+rng.uniform(-45,45,2)),rng.uniform(2,11),rng.uniform(-3,3),rng.uniform(30,110)]
        try: r=least_squares(res,q0,max_nfev=300,bounds=([-100,-100,1.5,-7,8],[100,100,11.5,7,150]))
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    e=best.fun[:N];print(gname,'rms %.2f max %.2f pen %s'%(np.sqrt((e**2).mean()),np.abs(e).max(),np.round(best.fun[N:],2)),'Q(%.1f,%.1f) e %.1f ph %.2f L %.1f'%tuple(best.x));np.save('rfAL_%s.npy'%gname,best.x)
